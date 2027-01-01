from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from long_horizon_vla.solver import matrix_to_quat, quat_to_matrix
from long_horizon_vla.task.momanip.robot_joints import RIGHT_ARM_JOINTS
from long_horizon_vla.utils.snapshot_accessors import (
    find_joint_state,
    find_rigid_body_state,
)


class RecoveryTargetSelectionError(RuntimeError):
    """Every alternative target failed planning or the separation requirement."""


@dataclass(slots=True)
class MomanipRecoveryRequest:
    """A post-intervention initial state and the task context needed to replay it."""

    snapshot: Any
    task_context: dict[str, Any]
    metadata: dict[str, Any]
    alternative_triggers: list[MomanipRecoveryRequest] = field(default_factory=list)


@dataclass(slots=True)
class EefPosePerturbation:
    """A sampled right-EEF SE(3) target expressed in the world frame."""

    target_position_world: np.ndarray
    target_quaternion_xyzw_world: np.ndarray
    translation_world: np.ndarray
    translation_reference_axis_world: np.ndarray
    translation_lateral_norm_m: float
    rotation_axis_world: np.ndarray
    rotation_angle_rad: float
    approach_axis_target_angle_rad: float


@dataclass(slots=True)
class BasePosePerturbation:
    """A sampled robot-base SE(2) target expressed in the world frame."""

    target_position_world: np.ndarray
    target_quaternion_xyzw_world: np.ndarray
    translation_world: np.ndarray
    yaw_delta_rad: float
    target_distance_before_m: float
    target_distance_after_m: float


def _axis_angle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float)
    unit /= max(float(np.linalg.norm(unit)), 1e-12)
    x, y, z = unit
    skew = np.asarray(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=float,
    )
    return (
        np.eye(3, dtype=float)
        + np.sin(float(angle_rad)) * skew
        + (1.0 - np.cos(float(angle_rad))) * (skew @ skew)
    )


def _random_perpendicular_unit_vector(
    rng: np.random.Generator,
    reference_axis: np.ndarray,
) -> np.ndarray:
    """Return a numerically stable random unit vector normal to an axis."""

    reference = np.asarray(reference_axis, dtype=float)
    reference /= max(float(np.linalg.norm(reference)), 1e-12)
    for _ in range(4):
        candidate = np.asarray(rng.normal(size=3), dtype=float)
        candidate -= float(np.dot(candidate, reference)) * reference
        norm = float(np.linalg.norm(candidate))
        if norm > 1e-8:
            return candidate / norm
    basis = np.eye(3, dtype=float)[int(np.argmin(np.abs(reference)))]
    candidate = basis - float(np.dot(basis, reference)) * reference
    return candidate / float(np.linalg.norm(candidate))


def sample_eef_pose_perturbation(
    position_world: np.ndarray,
    quaternion_xyzw_world: np.ndarray,
    rng: np.random.Generator,
    *,
    translation_min_m: float,
    translation_max_m: float,
    rotation_min_deg: float,
    rotation_max_deg: float,
    translation_reference_axis_world: np.ndarray | None = None,
    translation_lateral_min_m: float = 0.0,
    rotation_tilt_reference_axis_world: np.ndarray | None = None,
    away_from_position_world: np.ndarray | None = None,
) -> EefPosePerturbation:
    """Sample a simultaneous world-frame translation and rotation of the EEF."""

    position = np.asarray(position_world, dtype=float)
    distance = float(rng.uniform(translation_min_m, translation_max_m))
    if translation_reference_axis_world is None:
        reference_axis = np.asarray([1.0, 0.0, 0.0], dtype=float)
        direction = np.asarray(rng.normal(size=3), dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        translation = direction * distance
    else:
        reference_axis = np.asarray(
            translation_reference_axis_world, dtype=float
        )
        reference_axis /= max(float(np.linalg.norm(reference_axis)), 1e-12)
        lateral_direction = _random_perpendicular_unit_vector(
            rng,
            reference_axis,
        )
        lateral_min = min(float(translation_lateral_min_m), distance)
        lateral_distance = float(rng.uniform(lateral_min, distance))
        axial_distance = float(
            np.sqrt(max(0.0, distance * distance - lateral_distance**2))
        )
        if bool(rng.integers(0, 2)):
            axial_distance = -axial_distance
        translation = (
            lateral_direction * lateral_distance
            + reference_axis * axial_distance
        )
    if away_from_position_world is not None:
        toward_object = np.asarray(away_from_position_world, dtype=float) - position
        if float(np.dot(translation, toward_object)) > 0.0:
            translation = -translation

    current_rotation = quat_to_matrix(quaternion_xyzw_world)
    tilt_reference = (
        np.asarray(rotation_tilt_reference_axis_world, dtype=float)
        if rotation_tilt_reference_axis_world is not None
        else np.asarray(current_rotation[:, 0], dtype=float)
    )
    tilt_reference /= max(float(np.linalg.norm(tilt_reference)), 1e-12)
    rotation_axis = _random_perpendicular_unit_vector(rng, tilt_reference)
    rotation_angle_rad = float(
        np.deg2rad(rng.uniform(rotation_min_deg, rotation_max_deg))
    )
    delta_rotation = _axis_angle_matrix(rotation_axis, rotation_angle_rad)
    target_rotation = delta_rotation @ current_rotation
    target_approach_axis = np.asarray(target_rotation[:, 0], dtype=float)
    approach_axis_target_angle_rad = float(
        np.arccos(
            np.clip(
                float(np.dot(target_approach_axis, current_rotation[:, 0])),
                -1.0,
                1.0,
            )
        )
    )
    lateral_component = translation - (
        float(np.dot(translation, reference_axis)) * reference_axis
    )
    return EefPosePerturbation(
        target_position_world=position + translation,
        target_quaternion_xyzw_world=np.asarray(
            matrix_to_quat(target_rotation), dtype=float
        ),
        translation_world=translation,
        translation_reference_axis_world=reference_axis,
        translation_lateral_norm_m=float(np.linalg.norm(lateral_component)),
        rotation_axis_world=rotation_axis,
        rotation_angle_rad=rotation_angle_rad,
        approach_axis_target_angle_rad=approach_axis_target_angle_rad,
    )


def sample_base_pose_perturbation(
    position_world: np.ndarray,
    quaternion_xyzw_world: np.ndarray,
    target_position_world: np.ndarray,
    rng: np.random.Generator,
    *,
    translation_min_m: float,
    translation_max_m: float,
    away_direction_jitter_deg: float,
    yaw_min_deg: float,
    yaw_max_deg: float,
) -> BasePosePerturbation:
    """Move the base away from the target and rotate its heading off course."""

    position = np.asarray(position_world, dtype=float)
    target = np.asarray(target_position_world, dtype=float)
    away_xy = position[:2] - target[:2]
    before_distance = float(np.linalg.norm(away_xy))
    if before_distance <= 1e-8:
        current_rotation = quat_to_matrix(quaternion_xyzw_world)
        away_xy = -np.asarray(current_rotation[:2, 0], dtype=float)
    away_xy /= max(float(np.linalg.norm(away_xy)), 1e-12)
    jitter_rad = float(
        np.deg2rad(
            rng.uniform(-away_direction_jitter_deg, away_direction_jitter_deg)
        )
    )
    c, s = np.cos(jitter_rad), np.sin(jitter_rad)
    jittered_away = np.asarray(
        [c * away_xy[0] - s * away_xy[1], s * away_xy[0] + c * away_xy[1]],
        dtype=float,
    )
    distance = float(rng.uniform(translation_min_m, translation_max_m))
    translation = np.asarray(
        [distance * jittered_away[0], distance * jittered_away[1], 0.0],
        dtype=float,
    )

    current_rotation = quat_to_matrix(quaternion_xyzw_world)
    current_yaw = float(np.arctan2(current_rotation[1, 0], current_rotation[0, 0]))
    yaw_magnitude = float(np.deg2rad(rng.uniform(yaw_min_deg, yaw_max_deg)))
    yaw_delta = yaw_magnitude if bool(rng.integers(0, 2)) else -yaw_magnitude
    target_yaw = current_yaw + yaw_delta
    target_quaternion = np.asarray(
        [0.0, 0.0, np.sin(0.5 * target_yaw), np.cos(0.5 * target_yaw)],
        dtype=float,
    )
    target_position = position + translation
    after_distance = float(np.linalg.norm(target_position[:2] - target[:2]))
    return BasePosePerturbation(
        target_position_world=target_position,
        target_quaternion_xyzw_world=target_quaternion,
        translation_world=translation,
        yaw_delta_rad=yaw_delta,
        target_distance_before_m=before_distance,
        target_distance_after_m=after_distance,
    )


def set_snapshot_joint_positions(
    snapshot: Any,
    robot_prim_path: str,
    joint_positions: Mapping[str, float],
    *,
    zero_velocity_joints: Sequence[str] = RIGHT_ARM_JOINTS,
) -> Any:
    """Copy a snapshot and set measured/controller joint state consistently."""

    result = deepcopy(snapshot)
    found_current = False
    for use_target in (False, True):
        state = find_joint_state(result, robot_prim_path, use_target=use_target)
        if state is None or state.positions is None:
            if use_target:
                continue
            raise ValueError(f"No current joint state for {robot_prim_path!r}")
        if not use_target:
            found_current = True
        positions = np.asarray(state.positions, dtype=float).copy()
        for name, value in joint_positions.items():
            if name in state.names:
                positions[state.names.index(name)] = float(value)
        state.positions = positions
        if state.velocities is not None:
            velocities = np.asarray(state.velocities, dtype=float).copy()
            for name in zero_velocity_joints:
                if name in state.names:
                    velocities[state.names.index(name)] = 0.0
            state.velocities = velocities
    if not found_current:
        raise ValueError(f"No current joint state for {robot_prim_path!r}")
    result.comment = "momanip_pick_v0_5 right-EEF pose recovery intervention"
    return result


def set_snapshot_base_pose(
    snapshot: Any,
    robot_prim_path: str,
    position_world: np.ndarray,
    quaternion_xyzw_world: np.ndarray,
) -> Any:
    """Copy a snapshot and replace the robot root pose consistently."""

    result = deepcopy(snapshot)
    robot_state = find_rigid_body_state(result, robot_prim_path)
    if robot_state is None:
        raise ValueError(f"No rigid body state for {robot_prim_path!r}")
    robot_state.position = np.asarray(position_world, dtype=float).tolist()
    robot_state.orientation = np.asarray(
        quaternion_xyzw_world, dtype=float
    ).tolist()
    result.comment = "momanip_pick_v0_5 robot-base pose recovery intervention"
    return result


__all__ = [
    "BasePosePerturbation",
    "EefPosePerturbation",
    "MomanipRecoveryRequest",
    "RecoveryTargetSelectionError",
    "sample_base_pose_perturbation",
    "sample_eef_pose_perturbation",
    "set_snapshot_base_pose",
    "set_snapshot_joint_positions",
]
