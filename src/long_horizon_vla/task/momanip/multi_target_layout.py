"""Candidate positions for packing targets without changing clearance gates."""
from __future__ import annotations

import numpy as np


def packing_candidates(lower, upper, occupied, radius, clearance, *, access_axis=0):
    """Search support edges and circle tangencies, in platform-local XY.

    Existing targets remain obstacles. These are proposals only: the caller
    still checks the support footprint, target zone, stand and navigation.
    """
    lower, upper = np.asarray(lower), np.asarray(upper)
    if np.any(lower > upper):
        return []
    axis, lateral = int(access_axis), 1 - int(access_axis)
    reference_depth = occupied[0][0][axis] if occupied else (lower[axis] + upper[axis]) / 2
    depths = np.unique(np.clip(
        [reference_depth, lower[axis], upper[axis], (lower[axis] + upper[axis]) / 2],
        lower[axis], upper[axis],
    ))
    points = {}
    for depth in depths:
        lateral_values = list(np.linspace(lower[lateral], upper[lateral], 17))
        for center, other_radius in occupied:
            distance = radius + other_radius + clearance + 1e-6
            remaining = distance ** 2 - (depth - center[axis]) ** 2
            if remaining >= 0:
                delta = np.sqrt(remaining)
                lateral_values.extend([center[lateral] - delta, center[lateral] + delta])
        for side in lateral_values:
            point = np.zeros(2)
            point[axis], point[lateral] = depth, side
            if np.any(point < lower - 1e-10) or np.any(point > upper + 1e-10):
                continue
            if any(np.linalg.norm(point - center) < radius + other_radius + clearance - 1e-10
                   for center, other_radius in occupied):
                continue
            points[tuple(np.round(point, 10))] = point
    return sorted(points.values(), key=lambda point: (
        abs(point[axis] - reference_depth),
        min(point[lateral] - lower[lateral], upper[lateral] - point[lateral]),
        point[lateral],
    ))
