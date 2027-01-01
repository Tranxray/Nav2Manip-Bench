"""Shared lookup for the planner and the archived cylinder map."""
from __future__ import annotations

from typing import Sequence

import numpy as np


class ClearanceGrid:
    """Static distance field and normalized, oriented platform rectangles."""

    def __init__(self, static, origin, resolution, obstacles):
        self._static_clearance = np.asarray(static)
        self._ny, self._nx = self._static_clearance.shape
        self._world_min_xy = np.asarray(origin, float)
        self.resolution = float(resolution)
        self._dynamic_obbs = [
            tuple(np.asarray(item, float) for item in rect) for rect in obstacles
        ]

    def _point_to_cell(self, point_xy: Sequence[float] | np.ndarray) -> tuple[int, int]:
        point = np.asarray(point_xy, dtype=float)[:2]
        ix = int(np.rint((point[0] - self._world_min_xy[0]) / self.resolution))
        iy_ascending = int(
            np.rint((point[1] - self._world_min_xy[1]) / self.resolution)
        )
        return self._ny - 1 - iy_ascending, ix

    def _dynamic_clearance(self, point_xy: np.ndarray) -> float:
        clearance = float("inf")
        for center, axes, half in self._dynamic_obbs:
            local = axes.T @ (np.asarray(point_xy, dtype=float)[:2] - center)
            outside = np.maximum(np.abs(local) - half, 0.0)
            distance = float(np.linalg.norm(outside))
            if distance <= 0.0:
                distance = -float(np.min(half - np.abs(local)))
            clearance = min(clearance, distance)
        return clearance

    def clearance_at(self, point_xy: Sequence[float] | np.ndarray) -> float:
        row, column = self._point_to_cell(point_xy)
        if not (0 <= row < self._ny and 0 <= column < self._nx):
            return float("-inf")
        static = float(self._static_clearance[row, column])
        dynamic = self._dynamic_clearance(np.asarray(point_xy, dtype=float)[:2])
        return min(static, dynamic)
