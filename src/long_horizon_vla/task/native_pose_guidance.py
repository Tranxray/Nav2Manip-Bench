"""Placement orientation hints using the existing grasp-library conventions."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def exhausted_occluded_pose_draw(diagnostics):
    """A bounded draw spent its budget without a visible stand; not a surface veto."""
    return (
        diagnostics.get("checked", 0) >= 3
        and diagnostics.get("visible_stands", 0) == 0
        and diagnostics.get("occluded_stands", 0) > 0
    )


def access_aligned_yaw(library, dimensions, access_direction, *, safe_width):
    """Orient a library grasp's approach toward a sampled native stand.

    This proposes an object pose only. It does not alter grasp candidates,
    certify reachability, or bypass footprint/collision checks after rotation.
    """
    if not library:
        return None
    direction = np.asarray(access_direction, dtype=float)[:2]
    if not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        return None
    angle = float(np.arctan2(direction[1], direction[0]))
    profile = library.get("grasp_profile")
    if profile in {"long_packaging", "flat_packaging"}:
        # The longest horizontal object axis lies along the support edge.
        long_axis = int(np.argmax(np.abs(np.asarray(dimensions)[:2])))
        return float(np.degrees(angle + np.pi / 2 - long_axis * np.pi / 2) % 360)
    if profile not in {"tall_box", "tall_container", "boxy_packaging"}:
        return None
    family = "top_down" if profile == "boxy_packaging" else "side"
    choices = []
    for candidate in library.get("grasps", []):
        if candidate.get("family") != family:
            continue
        try:
            width = float(candidate["required_width"])
            rotation = Rotation.from_quat(
                candidate["target_quat_xyzw_local"]
            ).as_matrix()
            score = float(candidate.get("score", 0.0)) - 0.2 * width
        except (KeyError, TypeError, ValueError):
            continue
        back = -rotation[:2, 0]
        if (
            not np.isfinite([width, score]).all()
            or width < 0
            or width > safe_width
            or np.linalg.norm(back) < 1e-6
        ):
            continue
        yaw = float(np.degrees(angle - np.arctan2(back[1], back[0])) % 360)
        choices.append(((score, -width, str(candidate.get("id", ""))), yaw))
    return max(choices)[1] if choices else None


@dataclass
class NativeTargetPoseGuide:
    stands: Callable
    library: Callable
    safe_width: float
    align_orientation: bool = True

    def __call__(self, patch, asset, yaw, xy):
        candidates = self.stands(asset, xy)
        # An expired hint budget is uncertainty. The normal planner still runs.
        return candidates is None or bool(candidates)

    def suggest_yaw(self, patch, asset, yaw, xy):
        if not self.align_orientation:
            return yaw
        candidates = self.stands(asset, xy)
        if not candidates:
            return yaw
        proposed = access_aligned_yaw(
            self.library(asset),
            asset.geometry.dimensions,
            np.asarray(candidates[0]["goal_xy"]) - np.asarray(xy),
            safe_width=self.safe_width,
        )
        return yaw if proposed is None else proposed
