"""Target settling, support height and fall checks for expert replay."""

from __future__ import annotations

import numpy as np

from .pick_geometry import PickSample, _rotation, _SIGNS
from .target_stability import TargetPoseWindow


class PickSupport:
    """Track a target from S0. Call update once after each control command.

    The platform pose follows the current snapshot. The height used to measure
    lift freezes when the target becomes ready, before sampling that step's
    platform height. Surface annotations come from the active platform spec.
    """

    def __init__(self, task_info: dict):
        self.ready = bool(task_info.get("target_ready", False))
        self._step = 0
        self._window = TargetPoseWindow(samples=10)
        self._previous_z = None
        self._stable_steps = 0
        self._floor = task_info.get("target_placement_mode", "floor") == "floor"
        self.support_z = 0.0 if self._floor else float(task_info["target_support_z"])
        if self._floor:
            return

        spec = task_info["active_platform"]
        self._path = spec["prim_path"]
        size = np.asarray(spec["dimensions"], dtype=float)
        center = spec.get("geometry_center")
        self._center = np.zeros(3) if center is None else np.asarray(center, dtype=float)
        if self._center.shape != (3,) or size.shape != (3,) or np.any(size <= 1e-6):
            raise ValueError(f"Invalid platform geometry for {self._path}")
        self._corners = self._center + _SIGNS * (0.5 * size)
        offset = spec.get("surface_local_center_xy")
        half = spec.get("surface_local_half_extents_xy")
        self._offset = np.zeros(2) if offset is None else np.asarray(offset, dtype=float)
        self._half = 0.5 * size[:2] if half is None else np.asarray(half, dtype=float)
        if self._offset.shape != (2,) or self._half.shape != (2,) or np.any(self._half <= 0):
            raise ValueError(f"Invalid support rectangle for {self._path}")
        self._surface_z = spec.get("surface_z")
        self._surface_local = None
        if spec.get("surface_local_z") is not None:
            self._surface_local = np.array([
                *(self._center[:2] + self._offset), float(spec["surface_local_z"]),
            ])

    def update(self, sample: PickSample) -> float:
        if not self.ready:
            z = float(sample.target_center[2])
            if self._previous_z is not None and abs(z - self._previous_z) < 0.001:
                self._stable_steps += 1
            else:
                self._stable_steps = 0
            self._previous_z = z
            pose = self._window.update(sample.target_center, sample.target_quat_xyzw)
            self.ready = self._step >= 30 and self._stable_steps >= 5 and pose["stable"]
        self._step += 1

        if self._floor:
            return self.support_z
        pos, quat = sample.platforms[self._path]
        rotation = _rotation(quat)
        axes = rotation[:2, :2].copy()
        for i in range(2):
            length = np.linalg.norm(axes[:, i])
            if length <= 1e-8:
                raise ValueError(f"Degenerate platform axes for {self._path}")
            axes[:, i] /= length
        self._axes = axes
        self._support_xy = (pos + rotation @ self._center)[:2] + axes @ self._offset
        self._top_z = float((pos + self._corners @ rotation.T)[:, 2].max())
        if not self.ready:
            if self._surface_local is not None:
                self.support_z = float((pos + rotation @ self._surface_local)[2])
            elif self._surface_z is not None:
                self.support_z = float(self._surface_z)
            else:
                self.support_z = self._top_z
        return self.support_z

    def failure(self, sample: PickSample, lifted_once: bool) -> str | None:
        """Check an unheld target after ruling out success and truncation."""
        bottom = sample.target_bottom_z
        if not self.ready:
            if self._floor or bottom - self.support_z >= -0.20:
                return None
            return "object_dropped_after_lift" if lifted_once else "object_fell_off_platform"

        if lifted_once:
            if bottom - self.support_z < -0.04:
                return "object_dropped_after_lift"
            return None
        if self._floor:
            return None

        local = self._axes.T @ (sample.target_center[:2] - self._support_xy)
        if not np.all(np.abs(local) <= self._half + 0.08):
            return "object_fell_off_platform"
        if bottom < self.support_z - 0.04:
            # A settled object can rest below the annotated surface on the
            # collision mesh. Correct the baseline for subsequent lift checks.
            if (self._top_z - 0.12 <= bottom <= self._top_z + 0.04
                    and abs(self._top_z - self.support_z) <= 0.12):
                self.support_z = float(bottom)
            else:
                return "object_fell_off_platform"
        return None
