"""Versioned EEF position criteria; no simulator or ML dependencies.

The v149 target is FK(base_link -> right_gripper_tcp_link) with the compact
right-arm reset joints and all five leg joints zero. It is NOT torso-frame xyz.
"""
from __future__ import annotations

import math

V149_COMPACT_TARGET = (0.37299433832135653, -0.1991243067893256, 0.379744357901305)
TARGETS = {
    "legacy": (0.36352104, -0.24332581, 0.38304183),
    "v125": (0.42485344, -0.25032043, 0.34873998),
    "v149_compact": V149_COMPACT_TARGET,
}
RESET_JOINTS = (-2.2037799358, 1.5988873243, 0.5197066665, 2.3490281105,
                -0.0191026274, 0.2057416970, -0.0391407534)


def position_metrics(position, configured_target, tolerance, *, planned_target=None,
                     allow_planned_target=True):
    """Resolve the effective target explicitly, including historical planner overrides."""
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("EEF rest tolerance must be finite and positive")
    planned = allow_planned_target and planned_target is not None
    target = tuple(float(x) for x in (planned_target if planned else configured_target))
    if len(target) != 3 or not all(math.isfinite(x) for x in target):
        raise ValueError("EEF rest target must contain three finite base-frame coordinates")
    xyz = None if position is None else tuple(float(x) for x in position)
    valid = xyz is not None and len(xyz) == 3 and all(math.isfinite(x) for x in xyz)
    distance = math.dist(xyz, target) if valid else None
    return dict(eef_at_rest=distance is not None and distance <= tolerance,
                eef_dist_to_rest=distance, eef_rest_target_base=list(target),
                eef_rest_target_source="planned" if planned else "configured",
                right_eef_position_base=list(xyz) if valid else None,
                eef_rest_tolerance_m=tolerance)
