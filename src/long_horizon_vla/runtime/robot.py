"""G1 robot state and control for benchmark worlds compiled from the planar MJCF."""
from __future__ import annotations

import math

import numpy as np

from long_horizon_vla.common.quaternion import wxyz_to_xyzw

from .commands import JointState, RigidBodyState
from .cylinder import CHASSIS_BODY, CHASSIS_JOINTS
from .drive import BaseServo, G1Drive
from .gripper import desc_gripper_angle_to_width, desc_gripper_width_to_angle_depth


def _world_yaw(orientation):
    """Z component of the axis-angle rotation used by the snapshot restore.

    Keep the recorded quaternion sign. A negative w can describe a yaw
    outside [-pi, pi]. Normalizing or wrapping it also changes the low bits
    of the sealed integration state.
    """
    x, y, z, w = map(float, orientation)
    if not math.isclose(x * x + y * y + z * z + w * w, 1., abs_tol=1e-6):
        raise ValueError("Invalid robot quaternion")
    if abs(w) >= 1.:
        return 0.
    return 2 * math.acos(w) * z / math.sqrt(1 - w * w)


def _pose(pose):
    result = np.asarray(pose, dtype=np.float64)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite robot pose with xyz and xyzw components")
    return result


def _initial_joints(config):
    """The planar MJCF stores the initial root transform in three joints."""
    state = config.initial_joint_state
    if config.position is None or config.orientation is None:
        return state
    if state is not None and set(state.names).intersection(CHASSIS_JOINTS):
        return state
    xy_yaw = [*config.position[:2], _world_yaw(config.orientation)]
    if state is None:
        return JointState(list(CHASSIS_JOINTS), positions=xy_yaw)
    return JointState(
        [*CHASSIS_JOINTS, *state.names],
        positions=[*xy_yaw, *(state.positions if state.positions is not None else [None] * len(state.names))],
        velocities=None if state.velocities is None else [0., 0., 0., *state.velocities],
        efforts=None if state.efforts is None else [0., 0., 0., *state.efforts],
        prim_path=state.prim_path, timestamp=state.timestamp,
    )


class G1Robot(G1Drive):
    """Expose named targets while keeping measured MuJoCo values independent."""

    CHASSIS_BODY_NAME = CHASSIS_BODY
    _chassis_joint_names = CHASSIS_JOINTS

    def __init__(self, model, data, config):
        self.initial_joint_state = _initial_joints(config)
        self.root_body_name = config.prim_path
        super().__init__(model, data, self.root_body_name)
        self._base_link_body_id = model.body(self.root_body_name + "/base_link").id
        self._joint_qpos_address = {
            name: int(model.jnt_qposadr[j]) for name, j in self.joints.items()
        }
        self._qpos = list(self._joint_qpos_address.values())
        self._dofs = [int(model.jnt_dofadr[j]) for j in self.joints.values()]
        self._target_positions = dict(zip(self.joints, data.qpos[self._qpos], strict=True))
        self._target_velocities = dict.fromkeys(self.joints, 0.)
        # The G1 MJCF couples each finger's passive links to one drive joint.
        self._gripper_module_joint_coupling = {}
        for module in ("left_gripper", "right_gripper"):
            passive = [f"{module}_{suffix}_joint" for suffix in
                       ("l_knuckle", "l_inner_knuckle", "l_finger", "r_inner_knuckle", "r_finger")]
            self._gripper_module_joint_coupling[module] = (
                module + "_joint", passive, [1., 1., -1., -1., 1.],
            )

    def get_world_pose(self):
        body = self._base_link_body_id
        return self.data.xpos[body].copy(), wxyz_to_xyzw(self.data.xquat[body])

    def set_world_pose(self, pose):
        pose = _pose(pose)
        yaw = _world_yaw(pose[3:])
        self.stop_chassis_pose_tracking()
        body = self._base_link_body_id
        # The planar base has no vertical joint. Its height is a model offset.
        self.model.body_pos[body, 2] += pose[2] - self.data.xpos[body, 2]
        self.set_joint_positions([pose[0], pose[1], yaw], self._chassis_joint_names, immediate=True)

    def set_chassis_pose(self, pose):
        pose = _pose(pose)
        self.servo = BaseServo(RigidBodyState(
            prim_path=self.root_body_name, name=CHASSIS_BODY,
            position=pose[:3], orientation=pose[3:],
        ))

    def stop_chassis_pose_tracking(self):
        self.servo = None
        self.data.ctrl[self.drive] = 0.

    def get_joint_names(self):
        return list(self.joints)

    def get_joint_indexes(self, joint_names):
        return [self._joint_qpos_address[name] for name in joint_names]

    def get_joint_dof_index(self, name):
        return int(self.model.jnt_dofadr[self.joints[name]])

    def _targets(self, joint_names, values, targets):
        names = self.get_joint_names() if joint_names is None else list(joint_names)
        ids = [self.joints[name] for name in names]
        values = np.asarray(values, dtype=float)
        if values.shape != (len(names),) or np.isinf(values).any():
            raise ValueError("Invalid joint targets")
        for name, value in zip(names, values, strict=True):
            if not np.isnan(value):
                targets[name] = value
        return ids, values

    def set_joint_positions(self, positions, joint_names=None, *, immediate=False, interpolation="none"):
        if interpolation != "none":
            raise ValueError("G1 evaluation uses direct joint targets")
        ids, values = self._targets(joint_names, positions, self._target_positions)
        self._positions(ids, values, immediate)

    def set_joint_velocities(self, velocities, joint_names=None, *, immediate=False):
        ids, values = self._targets(joint_names, velocities, self._target_velocities)
        self.set_velocities(ids, values, immediate)

    def set_joint_state(self, state, *, immediate=False):
        if state.positions is not None:
            self.set_joint_positions(state.positions, state.names, immediate=immediate)
        if state.velocities is not None:
            self.set_joint_velocities(state.velocities, state.names, immediate=immediate)

    def _resolve_gripper_module_joints(self, module):
        return self._gripper_module_joint_coupling[module]

    def get_gripper_width(self, module):
        active, _, _ = self._resolve_gripper_module_joints(module)
        return float(desc_gripper_angle_to_width(self.data.qpos[self._joint_qpos_address[active]]))

    def set_gripper_width(self, module, width):
        if not math.isfinite(width):
            raise ValueError("Non-finite gripper width")
        active, _, _ = self._resolve_gripper_module_joints(module)
        angle, _ = desc_gripper_width_to_angle_depth(max(0., width))
        self.set_joint_positions([angle], [active])

    def current_state(self):
        return JointState(
            names=self.get_joint_names(), prim_path=self.root_body_name,
            positions=self.data.qpos[self._qpos], velocities=self.data.qvel[self._dofs],
            efforts=self.data.qfrc_actuator[self._dofs],
        )

    def target_state(self):
        return JointState(
            names=self.get_joint_names(), prim_path=self.root_body_name,
            positions=list(self._target_positions.values()),
            velocities=list(self._target_velocities.values()),
        )

    def restore_joints(self, current: JointState | None, target: JointState | None):
        """Restore measured non-base coordinates, leaving the rigid pose intact.

        The recorded targets describe the producer's controller, not the
        measured reset. Reapplying them would change actuator inputs at S0.
        """
        if current is None:
            return
        take = [i for i, key in enumerate(current.names) if key not in self._chassis_joint_names]
        names = [current.names[i] for i in take]
        if current.positions is not None:
            self.set_joint_positions(np.asarray(current.positions)[take], names, immediate=True)
        if current.velocities is not None:
            self.set_joint_velocities(np.asarray(current.velocities)[take], names, immediate=True)
            # The rigid pose write stops the chassis, but target-state records
            # retain the last measured velocity for all named joints.
            for key, velocity in zip(current.names, current.velocities, strict=True):
                if key in self._chassis_joint_names and not np.isnan(velocity):
                    self._target_velocities[key] = velocity
