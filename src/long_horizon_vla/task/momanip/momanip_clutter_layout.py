from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from long_horizon_vla.solver import quat_to_matrix
from long_horizon_vla.task.momanip.scene_config import MomanipObjectSpec


@dataclass(frozen=True)
class ClutterObjectPlacement:
    """One non-target object placed on an episode-owned support platform."""

    spec: MomanipObjectSpec
    support_platform_prim_path: str
    role: str
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    footprint_radius: float

    def payload(self) -> dict[str, object]:
        return {
            "object_id": self.spec.object_id,
            "prim_path": self.spec.prim_path,
            "role": self.role,
            "support_platform_prim_path": self.support_platform_prim_path,
            "position": list(self.position),
            "quaternion_xyzw": list(self.quaternion_xyzw),
            "footprint_radius": float(self.footprint_radius),
        }


@dataclass(frozen=True)
class ClutterPlatformPlacement:
    """One additional platform activated for an episode."""

    prim_path: str
    role: str
    pose_7d: tuple[float, float, float, float, float, float, float]

    def payload(self) -> dict[str, object]:
        return {
            "prim_path": self.prim_path,
            "role": self.role,
            "pose_7d": list(self.pose_7d),
        }


def object_footprint_offsets(
    spec: MomanipObjectSpec,
    quaternion_xyzw: Sequence[float],
    platform_axes_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return projected box offsets and a conservative XY enclosing radius.

    Offsets are relative to the object's body origin, not its geometry center.
    This matters for converted assets whose body frame is not centered on the
    visible/collision geometry.
    """

    if spec.dimensions is None:
        radius = 0.06
        return (
            np.asarray([-radius, -radius], dtype=float),
            np.asarray([radius, radius], dtype=float),
            radius,
        )
    dims = np.asarray(spec.dimensions, dtype=float)
    if dims.shape != (3,) or np.any(dims <= 1e-6):
        radius = 0.06
        return (
            np.asarray([-radius, -radius], dtype=float),
            np.asarray([radius, radius], dtype=float),
            radius,
        )
    center = np.zeros(3, dtype=float)
    if spec.geometry_center is not None:
        candidate = np.asarray(spec.geometry_center, dtype=float)
        if candidate.shape == (3,):
            center = candidate
    signs = np.asarray(
        [
            [sx, sy, sz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=float,
    )
    corners_local = center[None, :] + signs * (0.5 * dims)[None, :]
    rotation = quat_to_matrix(np.asarray(quaternion_xyzw, dtype=float))
    offsets_world_xy = (corners_local @ rotation.T)[:, :2]
    offsets_platform = offsets_world_xy @ np.asarray(platform_axes_xy, dtype=float)
    radius = float(np.max(np.linalg.norm(offsets_world_xy, axis=1)))
    return (
        np.min(offsets_platform, axis=0),
        np.max(offsets_platform, axis=0),
        max(radius, 0.01),
    )


def sample_support_position_in_obb(
    rng: np.random.Generator,
    *,
    center_xy: Sequence[float],
    axes_xy: np.ndarray,
    half_extents_xy: Sequence[float],
    surface_z: float,
    footprint_min_offset_xy: Sequence[float],
    footprint_max_offset_xy: Sequence[float],
    edge_margin: float,
    local_lower_xy: Sequence[float] | None = None,
    local_upper_xy: Sequence[float] | None = None,
) -> list[float] | None:
    """Sample an object body origin inside support and optional local bounds.

    The optional bounds constrain the body origin in the support OBB frame.
    They are useful for target-grade clutter, which must stay in the same
    reachable access band as a normal Pick v0.5 target while still respecting
    the exact projected footprint of the selected asset.
    """

    half_extents = np.asarray(half_extents_xy, dtype=float)
    min_offset = np.asarray(footprint_min_offset_xy, dtype=float)
    max_offset = np.asarray(footprint_max_offset_xy, dtype=float)
    margin = max(0.0, float(edge_margin))
    lower = -half_extents + margin - min_offset
    upper = half_extents - margin - max_offset
    if local_lower_xy is not None:
        candidate_lower = np.asarray(local_lower_xy, dtype=float)
        if candidate_lower.shape != (2,):
            raise ValueError("local_lower_xy must have shape (2,)")
        lower = np.maximum(lower, candidate_lower)
    if local_upper_xy is not None:
        candidate_upper = np.asarray(local_upper_xy, dtype=float)
        if candidate_upper.shape != (2,):
            raise ValueError("local_upper_xy must have shape (2,)")
        upper = np.minimum(upper, candidate_upper)
    if np.any(upper < lower):
        return None
    local = rng.uniform(lower, upper)
    world_xy = np.asarray(center_xy, dtype=float) + np.asarray(
        axes_xy, dtype=float
    ) @ local
    return [float(world_xy[0]), float(world_xy[1]), float(surface_z)]


def circle_separated(
    candidate_xy: Sequence[float],
    candidate_radius: float,
    occupied: Sequence[tuple[Sequence[float], float]],
    *,
    clearance: float,
) -> bool:
    """Conservative broad-phase separation used by the layout sampler."""

    candidate = np.asarray(candidate_xy, dtype=float)[:2]
    gap = max(0.0, float(clearance))
    for position, radius in occupied:
        distance = float(
            np.linalg.norm(candidate - np.asarray(position, dtype=float)[:2])
        )
        if distance < float(candidate_radius) + float(radius) + gap:
            return False
    return True


def obbs_separated(
    first: tuple[Sequence[float], np.ndarray, Sequence[float]],
    second: tuple[Sequence[float], np.ndarray, Sequence[float]],
    *,
    clearance: float = 0.0,
) -> bool:
    """Return whether two planar OBBs are separated on at least one SAT axis."""

    center_a = np.asarray(first[0], dtype=float)
    axes_a = np.asarray(first[1], dtype=float)
    half_a = np.asarray(first[2], dtype=float) + max(0.0, float(clearance)) * 0.5
    center_b = np.asarray(second[0], dtype=float)
    axes_b = np.asarray(second[1], dtype=float)
    half_b = np.asarray(second[2], dtype=float) + max(0.0, float(clearance)) * 0.5
    delta = center_b - center_a
    for axis in (
        axes_a[:, 0],
        axes_a[:, 1],
        axes_b[:, 0],
        axes_b[:, 1],
    ):
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-9:
            continue
        unit = axis / norm
        radius_a = float(
            abs(np.dot(unit, axes_a[:, 0])) * half_a[0]
            + abs(np.dot(unit, axes_a[:, 1])) * half_a[1]
        )
        radius_b = float(
            abs(np.dot(unit, axes_b[:, 0])) * half_b[0]
            + abs(np.dot(unit, axes_b[:, 1])) * half_b[1]
        )
        if abs(float(np.dot(delta, unit))) > radius_a + radius_b:
            return True
    return False


__all__ = [
    "ClutterObjectPlacement",
    "ClutterPlatformPlacement",
    "circle_separated",
    "obbs_separated",
    "object_footprint_offsets",
    "sample_support_position_in_obb",
]
