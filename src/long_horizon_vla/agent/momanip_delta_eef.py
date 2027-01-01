from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from long_horizon_vla.common.quaternion import xyzw_to_wxyz
from long_horizon_vla.runtime.commands import AgentCommand
from long_horizon_vla.runtime.commands import JointState, RigidBodyState

from long_horizon_vla.solver import (
    PlanningRequest,
    PyrokiPlanner,
    matrix_to_quat,
    quat_to_matrix,
)
from long_horizon_vla.task.momanip.robot_joints import (
    LEG_JOINTS,
    RIGHT_ARM_JOINT_LOWER_LIMITS,
    RIGHT_ARM_JOINT_UPPER_LIMITS,
    RIGHT_ARM_JOINTS,
    WHOLE_JOINTS,
)
from long_horizon_vla.utils.snapshot_accessors import (
    find_joint_state,
    joint_position_map,
)

MOMANIP_DELTA_EEF_ACTION_SCHEMA = "momanip_delta_eef_v1"
MOMANIP_COMPACT_OBSERVATION_SCHEMA = "momanip_compact_v1"
MOMANIP_OPENPI_OBSERVATION_SCHEMA = "momanip_openpi_state22_v1"

ACTION_NAMES: tuple[str, ...] = (
    "base_delta_x_body",
    "base_delta_y_body",
    "base_delta_yaw",
    "torso_lift_target",
    "right_eef_delta_x_torso",
    "right_eef_delta_y_torso",
    "right_eef_delta_z_torso",
    "right_eef_delta_rx_torso",
    "right_eef_delta_ry_torso",
    "right_eef_delta_rz_torso",
    "right_gripper_closed",
)

STATE_NAMES: tuple[str, ...] = (
    "base_vx_body",
    "base_vy_body",
    "base_vyaw",
    "torso_lift",
    *tuple(f"right_arm_joint{i}" for i in range(1, 8)),
    "head_joint1",
    "head_joint2",
    "right_gripper_closed",
)

OPENPI_STATE_NAMES: tuple[str, ...] = (
    "base_vx_body",
    "base_vy_body",
    "base_vyaw",
    "torso_lift",
    *tuple(f"left_arm_joint{i}" for i in range(1, 8)),
    "left_gripper_width",
    *tuple(f"right_arm_joint{i}" for i in range(1, 8)),
    "right_gripper_width",
    "head_joint1",
    "head_joint2",
)

_TORSO_LIFT_TABLE = np.asarray(
    [
        (0.00, 0.0000, 0.0000, 0.0000),
        (0.05, 0.0157, 0.1276, 0.1119),
        (0.10, 0.0502, 0.2553, 0.2051),
        (0.15, 0.0909, 0.3846, 0.2937),
        (0.20, 0.1348, 0.5171, 0.3823),
        (0.25, 0.1912, 0.6528, 0.4615),
        (0.30, 0.2539, 0.7947, 0.5408),
    ],
    dtype=float,
)


def _wrap_angle(value: float) -> float:
    return float((value + math.pi) % (2.0 * math.pi) - math.pi)


def _yaw_from_xyzw(quaternion: Sequence[float]) -> float:
    x, y, z, w = np.asarray(quaternion, dtype=float)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _xyzw_from_yaw(yaw: float) -> np.ndarray:
    return np.asarray([0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)])


def _rotation_vector_to_matrix(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-10:
        return np.eye(3, dtype=float)
    x, y, z = vector / angle
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _rotation_matrix_to_vector(rotation: np.ndarray) -> np.ndarray:
    quaternion_xyzw = np.asarray(matrix_to_quat(rotation), dtype=float)
    quaternion_wxyz = quaternion_xyzw[[3, 0, 1, 2]]
    if quaternion_wxyz[0] < 0.0:
        quaternion_wxyz = -quaternion_wxyz
    vector_norm = float(np.linalg.norm(quaternion_wxyz[1:]))
    if vector_norm < 1e-10:
        return 2.0 * quaternion_wxyz[1:]
    return (
        quaternion_wxyz[1:]
        / vector_norm
        * (2.0 * math.atan2(vector_norm, float(quaternion_wxyz[0])))
    )


def _pose7_to_matrix(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=float)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quat_to_matrix(
        np.asarray([pose[1], pose[2], pose[3], pose[0]], dtype=float)
    )
    transform[:3, 3] = pose[4:]
    return transform


def _matrix_to_wxyz_position(transform: np.ndarray) -> np.ndarray:
    quaternion_xyzw = np.asarray(matrix_to_quat(transform[:3, :3]), dtype=float)
    wxyz = xyzw_to_wxyz(quaternion_xyzw)
    return np.concatenate([wxyz, np.asarray(transform[:3, 3], dtype=float)])


def _whole_joint_vector(joint_positions: dict[str, float]) -> np.ndarray:
    missing = [name for name in WHOLE_JOINTS if name not in joint_positions]
    if missing:
        raise KeyError(f"Snapshot is missing planning joints: {missing}")
    return np.asarray([joint_positions[name] for name in WHOLE_JOINTS], dtype=float)


@dataclass(slots=True)
class MomanipDeltaEefControllerConfig:
    max_base_translation: float = 0.08
    max_base_yaw: float = 0.20
    max_eef_translation: float = 0.08
    max_eef_rotation: float = 0.30
    max_torso_lift: float = 0.30
    ik_validation_profile: str = "strict"
    ik_position_tolerance: float = 0.02
    ik_orientation_tolerance: float = 0.10
    ik_right_arm_joint_limit_margin: float = 0.12
    ik_max_right_arm_joint_delta: float = 0.35
    gripper_open_width: float = 0.125
    gripper_closed_width: float = 0.0
    clip_action: bool = True
    integrate_eef_reference: bool = True
    integrate_base_reference: bool = True
    kinematic_chassis_pose: bool = False
    eef_reanchor_position_threshold: float | None = None
    eef_reanchor_rotation_threshold: float | None = None


class MomanipCompactObservationBuilder:
    """Build the versioned robot state contract consumed by remote policies."""

    def __init__(
        self,
        *,
        gripper_closed_width_threshold: float = 0.0625,
        gripper_state_mode: str = "binary",
        observation_schema: str = MOMANIP_COMPACT_OBSERVATION_SCHEMA,
    ) -> None:
        self._threshold = float(gripper_closed_width_threshold)
        if observation_schema not in (
            MOMANIP_COMPACT_OBSERVATION_SCHEMA,
            MOMANIP_OPENPI_OBSERVATION_SCHEMA,
        ):
            raise ValueError(
                f"Unsupported Momanip observation schema: {observation_schema}"
            )
        if observation_schema == MOMANIP_OPENPI_OBSERVATION_SCHEMA:
            if gripper_state_mode != "width":
                raise ValueError("OpenPI state22 requires gripper_state_mode='width'")
        elif gripper_state_mode not in ("binary", "zero"):
            raise ValueError(f"Unsupported gripper_state_mode: {gripper_state_mode}")
        self._gripper_state_mode = gripper_state_mode
        self._observation_schema = observation_schema
        self._previous_pose: tuple[float, float, float, float] | None = None
        self._torso_zero_z: float | None = None

    @property
    def state_names(self) -> tuple[str, ...]:
        return (
            OPENPI_STATE_NAMES
            if self._observation_schema == MOMANIP_OPENPI_OBSERVATION_SCHEMA
            else STATE_NAMES
        )

    def reset(self) -> None:
        self._previous_pose = None

    def build(self, observation: dict[str, Any], info: dict[str, Any]) -> np.ndarray:
        snapshot = observation.get("snapshot")
        joint_state = find_joint_state(snapshot, info["robot_prim_path"])
        joint_positions = joint_position_map(joint_state)
        q = _whole_joint_vector(joint_positions)
        planning_robot = info["planning"]
        torso_index = list(planning_robot.links.names).index("torso_base_link")
        torso_pose = np.asarray(planning_robot.forward_kinematics(jnp.asarray(q)))[
            torso_index
        ]
        if self._torso_zero_z is None:
            zero_pose = np.asarray(
                planning_robot.forward_kinematics(jnp.zeros_like(jnp.asarray(q)))
            )[torso_index]
            self._torso_zero_z = float(zero_pose[6])

        base_position, base_quat = info["robot_world_pose"]
        x, y = float(base_position[0]), float(base_position[1])
        yaw = _yaw_from_xyzw(base_quat)
        now = float(info.get("simulation_time", 0.0))
        velocity = np.zeros(3, dtype=np.float32)
        if self._previous_pose is not None:
            last_x, last_y, last_yaw, last_time = self._previous_pose
            dt = max(now - last_time, 1e-6)
            world_vx, world_vy = (x - last_x) / dt, (y - last_y) / dt
            velocity[:] = (
                math.cos(yaw) * world_vx + math.sin(yaw) * world_vy,
                -math.sin(yaw) * world_vx + math.cos(yaw) * world_vy,
                _wrap_angle(yaw - last_yaw) / dt,
            )
        self._previous_pose = (x, y, yaw, now)

        robot = info["env"]._require_simulator().get_robot(info["robot_prim_path"])
        right_gripper_width = float(robot.get_gripper_width("right_gripper"))
        if self._observation_schema == MOMANIP_OPENPI_OBSERVATION_SCHEMA:
            left_gripper_width = float(robot.get_gripper_width("left_gripper"))
            values = [
                *velocity,
                float(torso_pose[6]) - float(self._torso_zero_z),
                *(joint_positions[f"left_arm_joint{i}"] for i in range(1, 8)),
                left_gripper_width,
                *(joint_positions[f"right_arm_joint{i}"] for i in range(1, 8)),
                right_gripper_width,
                joint_positions["head_joint1"],
                joint_positions["head_joint2"],
            ]
        else:
            values = [
                *velocity,
                float(torso_pose[6]) - float(self._torso_zero_z),
                *(joint_positions[f"right_arm_joint{i}"] for i in range(1, 8)),
                joint_positions["head_joint1"],
                joint_positions["head_joint2"],
                (
                    float(right_gripper_width <= self._threshold)
                    if self._gripper_state_mode == "binary"
                    else 0.0
                ),
            ]
        state = np.asarray(values, dtype=np.float32)
        if state.shape != (len(self.state_names),) or not np.isfinite(state).all():
            raise ValueError(f"Invalid compact state: shape={state.shape}")
        return state


def _planning_fk(planner: PyrokiPlanner, q: np.ndarray) -> np.ndarray:
    """Link poses of a WHOLE_JOINTS-order vector. The planning robot takes its URDF's
    actuated order, which swaps the two arms on the G1 robot: given the public order,
    the right TCP was computed from the left arm (0.58 m off at the tucked start pose)."""
    return np.asarray(planner.robot.forward_kinematics(planner._to_internal_joint_order(q)))


class MomanipDeltaEefController:
    """Convert the model-independent delta-EEF wire schema to AgentCommand."""

    def __init__(self, config: MomanipDeltaEefControllerConfig | None = None) -> None:
        self.config = config or MomanipDeltaEefControllerConfig()
        if self.config.ik_validation_profile not in {"legacy", "strict"}:
            raise ValueError(
                "ik_validation_profile must be 'legacy' or 'strict', got "
                f"{self.config.ik_validation_profile!r}"
            )
        self._planner: PyrokiPlanner | None = None
        self._target_tcp_in_torso: np.ndarray | None = None
        self._target_base_se2: np.ndarray | None = None

    def reset(self) -> None:
        self.reset_action_references()

    def reset_action_references(self) -> None:
        """Re-anchor the next action to the simulator's measured robot state."""
        self.reset_eef_action_reference()
        self.reset_base_action_reference()

    def reset_eef_action_reference(self) -> None:
        self._target_tcp_in_torso = None

    def reset_base_action_reference(self) -> None:
        self._target_base_se2 = None

    def _ensure_planner(self, info: dict[str, Any]) -> PyrokiPlanner:
        if self._planner is None:
            self._planner = PyrokiPlanner(
                planning_robot=info["planning"],
                robot_coll=info["self_collision"],
                world_coll=[],
            )
        return self._planner

    def convert(
        self,
        action: np.ndarray,
        observation: dict[str, Any],
        info: dict[str, Any],
    ) -> AgentCommand:
        raw = np.asarray(action, dtype=float)
        if raw.shape != (len(ACTION_NAMES),) or not np.isfinite(raw).all():
            raise ValueError(
                f"Expected finite {len(ACTION_NAMES)}D action, got {raw.shape}"
            )
        value = raw.copy()
        if self.config.clip_action:
            value[:2] = np.clip(
                value[:2],
                -self.config.max_base_translation,
                self.config.max_base_translation,
            )
            value[2] = np.clip(
                value[2], -self.config.max_base_yaw, self.config.max_base_yaw
            )
            value[3] = np.clip(value[3], 0.0, self.config.max_torso_lift)
            value[4:7] = np.clip(
                value[4:7],
                -self.config.max_eef_translation,
                self.config.max_eef_translation,
            )
            rotation_norm = float(np.linalg.norm(value[7:10]))
            if rotation_norm > self.config.max_eef_rotation:
                value[7:10] *= self.config.max_eef_rotation / rotation_norm

        snapshot = observation["snapshot"]
        robot_prim_path = info["robot_prim_path"]
        joint_positions = joint_position_map(
            find_joint_state(snapshot, robot_prim_path)
        )
        current_q = _whole_joint_vector(joint_positions)
        target_q = current_q.copy()
        lift = float(value[3])
        for column, name in enumerate(LEG_JOINTS[:3], start=1):
            target_q[list(WHOLE_JOINTS).index(name)] = float(
                np.interp(lift, _TORSO_LIFT_TABLE[:, 0], _TORSO_LIFT_TABLE[:, column])
            )
        for name in LEG_JOINTS[3:]:
            target_q[list(WHOLE_JOINTS).index(name)] = 0.0

        planner = self._ensure_planner(info)
        link_names = list(planner.robot.links.names)
        torso_index = link_names.index("torso_base_link")
        tcp_index = link_names.index("right_gripper_tcp_link")
        current_fk = _planning_fk(planner, current_q)
        target_torso_fk = _planning_fk(planner, target_q)
        torso_current = _pose7_to_matrix(current_fk[torso_index])
        tcp_current = _pose7_to_matrix(current_fk[tcp_index])
        measured_tcp_in_torso = np.linalg.inv(torso_current) @ tcp_current
        reference_initialized = self._target_tcp_in_torso is not None
        if self.config.integrate_eef_reference:
            if self._target_tcp_in_torso is None:
                self._target_tcp_in_torso = measured_tcp_in_torso.copy()
            target_tcp_in_torso = self._target_tcp_in_torso.copy()
        else:
            target_tcp_in_torso = measured_tcp_in_torso.copy()
        eef_reference_position_error = float(
            np.linalg.norm(
                target_tcp_in_torso[:3, 3] - measured_tcp_in_torso[:3, 3]
            )
        )
        eef_reference_relative_rotation = (
            target_tcp_in_torso[:3, :3] @ measured_tcp_in_torso[:3, :3].T
        )
        eef_reference_rotation_error = float(
            math.acos(
                np.clip(
                    (float(np.trace(eef_reference_relative_rotation)) - 1.0) * 0.5,
                    -1.0,
                    1.0,
                )
            )
        )
        eef_reference_reanchored = bool(
            self.config.integrate_eef_reference
            and reference_initialized
            and (
                (
                    self.config.eef_reanchor_position_threshold is not None
                    and eef_reference_position_error
                    > self.config.eef_reanchor_position_threshold
                )
                or (
                    self.config.eef_reanchor_rotation_threshold is not None
                    and eef_reference_rotation_error
                    > self.config.eef_reanchor_rotation_threshold
                )
            )
        )
        if eef_reference_reanchored:
            target_tcp_in_torso = measured_tcp_in_torso.copy()
        target_tcp_in_torso[:3, 3] += value[4:7]
        target_tcp_in_torso[:3, :3] = (
            _rotation_vector_to_matrix(value[7:10])
            @ target_tcp_in_torso[:3, :3]
        )
        target_tcp_in_base = (
            _pose7_to_matrix(target_torso_fk[torso_index]) @ target_tcp_in_torso
        )
        target_pose = _matrix_to_wxyz_position(target_tcp_in_base)

        base_position, base_quat_xyzw = info["robot_world_pose"]
        planning_bounds: dict[str, dict[str, float]] = {}
        if self.config.ik_validation_profile == "strict":
            planning_bounds = {
                "joint_lower_bounds": {
                    name: float(
                        lower + self.config.ik_right_arm_joint_limit_margin
                    )
                    for name, lower in zip(
                        RIGHT_ARM_JOINTS,
                        RIGHT_ARM_JOINT_LOWER_LIMITS,
                        strict=True,
                    )
                },
                "joint_upper_bounds": {
                    name: float(
                        upper - self.config.ik_right_arm_joint_limit_margin
                    )
                    for name, upper in zip(
                        RIGHT_ARM_JOINTS,
                        RIGHT_ARM_JOINT_UPPER_LIMITS,
                        strict=True,
                    )
                },
            }
        request = PlanningRequest(
            start_base_pos=np.asarray(base_position, dtype=float),
            start_base_wxyz=xyzw_to_wxyz(np.asarray(base_quat_xyzw, dtype=float)),
            start_q=target_q,
            target_r_arm_pose_in_base=target_pose,
            lock_legs=True,
            lock_l_arm=True,
            lock_head=True,
            **planning_bounds,
        )
        solved_q = np.asarray(planner.plan_sta_base(request), dtype=float)
        solved_fk = _planning_fk(planner, solved_q)
        position_error = float(
            np.linalg.norm(solved_fk[tcp_index][4:] - target_tcp_in_base[:3, 3])
        )
        solved_tcp_rotation = _pose7_to_matrix(solved_fk[tcp_index])[:3, :3]
        rotation_residual = solved_tcp_rotation @ target_tcp_in_base[:3, :3].T
        orientation_error = float(
            math.acos(
                np.clip(
                    (float(np.trace(rotation_residual)) - 1.0) * 0.5,
                    -1.0,
                    1.0,
                )
            )
        )
        right_indices = [list(WHOLE_JOINTS).index(name) for name in RIGHT_ARM_JOINTS]
        solved_right = solved_q[right_indices]
        current_right = current_q[right_indices]
        lower = np.asarray(RIGHT_ARM_JOINT_LOWER_LIMITS, dtype=float)
        upper = np.asarray(RIGHT_ARM_JOINT_UPPER_LIMITS, dtype=float)
        joint_limit_margin = float(
            np.min(np.minimum(solved_right - lower, upper - solved_right))
        )
        max_right_arm_joint_delta = float(
            np.max(np.abs(solved_right - current_right))
        )
        ik_failure_reasons: list[str] = []
        if not np.isfinite(solved_q).all():
            ik_failure_reasons.append("non_finite_solution")
        if position_error > self.config.ik_position_tolerance:
            ik_failure_reasons.append("position_residual")
        if self.config.ik_validation_profile == "strict":
            if orientation_error > self.config.ik_orientation_tolerance:
                ik_failure_reasons.append("orientation_residual")
            if (
                joint_limit_margin
                < self.config.ik_right_arm_joint_limit_margin - 1e-3
            ):
                ik_failure_reasons.append("right_arm_soft_limit")
            if max_right_arm_joint_delta > self.config.ik_max_right_arm_joint_delta:
                ik_failure_reasons.append("right_arm_joint_jump")
        ik_ok = not ik_failure_reasons
        if ik_ok:
            for name in RIGHT_ARM_JOINTS:
                index = list(WHOLE_JOINTS).index(name)
                target_q[index] = solved_q[index]
            if self.config.integrate_eef_reference:
                self._target_tcp_in_torso = target_tcp_in_torso.copy()

        measured_base_se2 = np.asarray(
            [base_position[0], base_position[1], _yaw_from_xyzw(base_quat_xyzw)],
            dtype=float,
        )
        base_reference_initialized = self._target_base_se2 is not None
        if self.config.integrate_base_reference:
            if self._target_base_se2 is None:
                self._target_base_se2 = measured_base_se2.copy()
            base_x, base_y, base_yaw = self._target_base_se2
        else:
            base_x, base_y, base_yaw = measured_base_se2
        base_reference_translation_error = float(
            np.linalg.norm(
                np.asarray([base_x, base_y]) - measured_base_se2[:2]
            )
        )
        base_reference_yaw_error = abs(
            _wrap_angle(float(base_yaw) - float(measured_base_se2[2]))
        )
        target_x = (
            base_x + math.cos(base_yaw) * value[0] - math.sin(base_yaw) * value[1]
        )
        target_y = (
            base_y + math.sin(base_yaw) * value[0] + math.cos(base_yaw) * value[1]
        )
        target_yaw = _wrap_angle(base_yaw + float(value[2]))
        if self.config.integrate_base_reference:
            self._target_base_se2 = np.asarray(
                [target_x, target_y, target_yaw], dtype=float
            )
        joint_names = [*LEG_JOINTS, *RIGHT_ARM_JOINTS]
        command = AgentCommand(
            metadata={
                "source": "websocket_policy",
                "phase": "policy_rollout",
                "action_schema": MOMANIP_DELTA_EEF_ACTION_SCHEMA,
                "ik_ok": bool(ik_ok),
                "ik_validation_profile": self.config.ik_validation_profile,
                "ik_failure_reason": (
                    ",".join(ik_failure_reasons) if ik_failure_reasons else None
                ),
                "ik_position_error": position_error,
                "ik_orientation_error": orientation_error,
                "ik_right_arm_joint_limit_margin_rad": joint_limit_margin,
                "ik_right_arm_max_joint_delta_rad": max_right_arm_joint_delta,
                "ik_required_joint_limit_margin_rad": (
                    self.config.ik_right_arm_joint_limit_margin
                    if self.config.ik_validation_profile == "strict"
                    else None
                ),
                "action_clipped": bool(not np.allclose(raw, value)),
                "eef_reference_integrated": bool(
                    self.config.integrate_eef_reference
                ),
                "eef_reference_initialized": bool(reference_initialized),
                "eef_reference_reanchored": eef_reference_reanchored,
                "eef_reanchor_position_threshold_m": (
                    self.config.eef_reanchor_position_threshold
                ),
                "eef_reanchor_rotation_threshold_rad": (
                    self.config.eef_reanchor_rotation_threshold
                ),
                "base_reference_integrated": bool(
                    self.config.integrate_base_reference
                ),
                "kinematic_chassis_pose": bool(
                    self.config.kinematic_chassis_pose
                ),
                "base_reference_initialized": bool(base_reference_initialized),
                "eef_reference_position_error_m": eef_reference_position_error,
                "eef_reference_rotation_error_rad": eef_reference_rotation_error,
                "base_reference_translation_error_m": base_reference_translation_error,
                "base_reference_yaw_error_rad": base_reference_yaw_error,
            }
        )
        command.command["joint_states"] = [
            JointState(
                names=joint_names,
                positions=np.asarray(
                    [target_q[list(WHOLE_JOINTS).index(name)] for name in joint_names]
                ),
                prim_path=robot_prim_path,
            )
        ]
        command.command["rigid_body_states"] = [
            RigidBodyState(
                prim_path=robot_prim_path,
                name=(
                    info["env"]
                    ._require_simulator()
                    .get_robot(robot_prim_path)
                    .CHASSIS_BODY_NAME
                ),
                position=np.asarray([target_x, target_y, float(base_position[2])]),
                orientation=_xyzw_from_yaw(target_yaw),
            )
        ]
        command.command["gripper_widths"] = {
            "right_gripper": (
                self.config.gripper_closed_width
                if value[10] >= 0.5
                else self.config.gripper_open_width
            )
        }
        return command
