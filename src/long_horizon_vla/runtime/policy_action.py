"""Optional 11D delta-EEF controller for the native G1 model.

The wire format follows momanip_delta_eef_v1. The arm uses bounded, damped
Jacobian steps on the compiled MuJoCo model. It omits the Pyroki planner's
self-collision costs and can reach different joint solutions and verdicts.
Use this for approximate rollouts only.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .commands import AgentCommand, JointState, RigidBodyState
from .cylinder import CHASSIS_BODY
from .policy_client import ACTION_NAMES

_LEGS = [f"leg_joint{i}" for i in range(1, 6)]
_ARM = [f"right_arm_joint{i}" for i in range(1, 8)]
# Absolute lift in metres followed by leg joints 1..3 in radians.
_LIFT_TABLE = np.array([
    [0.00, 0.0000, 0.0000, 0.0000],
    [0.05, 0.0157, 0.1276, 0.1119],
    [0.10, 0.0502, 0.2553, 0.2051],
    [0.15, 0.0909, 0.3846, 0.2937],
    [0.20, 0.1348, 0.5171, 0.3823],
    [0.25, 0.1912, 0.6528, 0.4615],
    [0.30, 0.2539, 0.7947, 0.5408],
])


class PolicyAction:
    """One controller per episode. Pass replan=True at the start of each chunk."""

    def __init__(self, model, data, robot_prim_path: str):
        import mujoco

        self._mj = mujoco
        self.model, self.data = model, data
        self.robot = robot_prim_path
        self._scratch = mujoco.MjData(model)
        self._jac = np.empty((6, model.nv))
        self._base = model.body(f"{self.robot}/{CHASSIS_BODY}").id
        self._torso = model.body(f"{self.robot}/torso_base_link").id
        self._tcp = model.body(f"{self.robot}/right_gripper_tcp_link").id
        legs = [model.joint(f"{self.robot}/{name}").id for name in _LEGS]
        arm = [model.joint(f"{self.robot}/{name}").id for name in _ARM]
        self._leg_q = model.jnt_qposadr[legs]
        self._arm_q = model.jnt_qposadr[arm]
        self._arm_dof = model.jnt_dofadr[arm]
        limited = model.jnt_limited[arm]
        self._lower = np.where(limited, model.jnt_range[arm, 0], -np.inf)
        self._upper = np.where(limited, model.jnt_range[arm, 1], np.inf)
        self._reference = None

    def _chassis_target(self, delta):
        # Body translation uses measured yaw before applying the yaw increment.
        w, x, y, z = self.data.xquat[self._base]
        yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        c, s = math.cos(yaw), math.sin(yaw)
        pos = self.data.xpos[self._base].copy()
        pos[:2] += [c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]]
        target = (yaw + delta[2] + math.pi) % (2 * math.pi) - math.pi
        quat = [0., 0., math.sin(target / 2), math.cos(target / 2)]
        return RigidBodyState(self.robot, pos, quat, CHASSIS_BODY)

    def _measured_reference(self):
        d = self._scratch
        self._mj.mj_kinematics(self.model, d)
        local = d.xmat[self._torso].reshape(3, 3).T
        return (local @ (d.xpos[self._tcp] - d.xpos[self._torso]),
                local @ d.xmat[self._tcp].reshape(3, 3))

    def _solve(self, target, legs):
        d = self._scratch
        d.qpos[self._leg_q] = legs
        self._mj.mj_kinematics(self.model, d)
        torso = d.xmat[self._torso].reshape(3, 3)
        goal_pos = d.xpos[self._torso] + torso @ target[0]
        goal_rot = torso @ target[1]
        q = np.clip(d.qpos[self._arm_q], self._lower, self._upper)
        # Scale angular residuals into metres with a nominal 20 cm lever arm.
        weight = 0.20
        best_cost = math.inf
        best = None
        for _ in range(40):
            d.qpos[self._arm_q] = q
            self._mj.mj_kinematics(self.model, d)
            dp = goal_pos - d.xpos[self._tcp]
            dr = Rotation.from_matrix(goal_rot @ d.xmat[self._tcp].reshape(3, 3).T).as_rotvec()
            error = np.concatenate((dp, weight * dr))
            cost = error @ error
            if cost < best_cost:
                best_cost = cost
                best = q, float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            if cost < 1e-10:
                break

            # Only position kinematics are needed for the world-frame Jacobian.
            self._mj.mj_comPos(self.model, d)
            self._mj.mj_jacBody(self.model, d, self._jac[:3], self._jac[3:], self._tcp)
            jac = self._jac[:, self._arm_dof]
            jac[3:] *= weight
            delta = np.linalg.solve(jac.T @ jac + 1e-3 * np.eye(7), jac.T @ error)
            delta /= max(1., float(np.max(np.abs(delta))) / 0.15)
            candidate = np.clip(q + delta, self._lower, self._upper)
            if np.max(np.abs(candidate - q)) < 1e-8:
                break
            q = candidate
        return best

    def convert(self, action, *, replan: bool) -> AgentCommand:
        """Convert without advancing or modifying live data. The caller handles navigation."""
        a = np.array(action, dtype=float, copy=True)
        if a.shape != (len(ACTION_NAMES),) or not np.isfinite(a).all():
            raise ValueError("Expected a finite 11D delta-EEF action")
        self._scratch.qpos[:] = self.data.qpos
        if replan or self._reference is None:
            self._reference = self._measured_reference()
        pos, rot = self._reference
        target = pos + a[4:7], Rotation.from_rotvec(a[7:10]).as_matrix() @ rot
        legs = [np.interp(a[3], _LIFT_TABLE[:, 0], col) for col in _LIFT_TABLE.T[1:]]
        legs.extend([0., 0.])
        result = self._solve(target, legs)
        position_error = orientation_error = None
        reason = "non_finite_solution"
        if result is not None:
            arm, position_error, orientation_error = result
            # The legacy validator records orientation error but gates on position.
            reason = "position_residual" if position_error > 0.05 else None
        if reason is None:
            self._reference = target
        else:
            arm = self.data.qpos[self._arm_q]

        return AgentCommand(
            metadata={
                "phase": "policy_rollout", "action_schema": "momanip_delta_eef_v1",
                "ik_backend": "mujoco_damped_approximate", "ik_ok": reason is None,
                "ik_failure_reason": reason, "ik_position_error": position_error,
                "ik_orientation_error": orientation_error, "kinematic_chassis_pose": False,
            },
            command={
                "joint_states": [JointState(_LEGS + _ARM, np.concatenate((legs, arm)), self.robot)],
                "rigid_body_states": [self._chassis_target(a[:3])],
                "gripper_widths": {"right_gripper": 0.0 if a[10] >= 0.5 else 0.125},
            },
        )
