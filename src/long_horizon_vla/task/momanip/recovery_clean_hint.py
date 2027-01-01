"""Successful clean solutions are recovery search hints, never safety proofs."""
from copy import deepcopy

import numpy as np

from .round_grasp import COVERAGE_KEY
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state

HINTS_KEY = "recovery_clean_successes"
HINT_KEY = "recovery_clean_hint"


def clean_success_hint(info, episode_id, snapshot=None):
    """Call only after a clean rollout passes physical success and export QC."""
    group = info.get("target_assignment_group_id")
    prim = info.get("target_prim_path")
    if not group or not prim:
        return None
    obj = next((o for o in info.get("objects", []) if o.get("prim_path") == prim), {})
    state = find_rigid_body_state(snapshot, prim) if snapshot is not None else None
    search = info.get("base_nav_candidate_search") or {}
    candidates = search.get("candidates") or []
    index = search.get("selected_candidate_index")
    goal = candidates[index] if isinstance(index, int) and 0 <= index < len(candidates) else {}
    return deepcopy(dict(
        group_id=group, object_id=info.get("target_object_id"), prim_path=prim,
        source_episode_id=str(episode_id),
        initial_position=list(state.position) if state is not None else obj.get("initial_position"),
        initial_quaternion_xyzw=list(state.orientation) if state is not None else obj.get("initial_quaternion_xyzw"),
        pose_reference="pregrasp_snapshot" if state is not None else "spawn_annotation",
        round_grasp=info.get(COVERAGE_KEY),
        grasp_candidate_id=(info.get("selected_grasp_candidate") or {}).get("id"),
        goal=({k: goal[k] for k in ("final_base_xy", "final_yaw")}
              if goal.get("accepted") and all(k in goal for k in ("final_base_xy", "final_yaw")) else None),
    ))


def matching_clean_hint(metadata, info, state, prim, object_id):
    hint = (metadata.get(HINTS_KEY) or {}).get(prim)
    if not hint or hint.get("group_id") != info.get("target_assignment_group_id"):
        return None
    if hint.get("prim_path") != prim or hint.get("object_id") != object_id:
        return None
    pos = np.asarray(hint.get("initial_position"), dtype=float)
    quat = np.asarray(hint.get("initial_quaternion_xyzw"), dtype=float)
    if pos.shape != (3,) or quat.shape != (4,) or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(quat)):
        return None
    # A disturbed B no longer has the clean's grasp geometry. Quaternion signs
    # are equivalent; tiny settling motion is allowed, moved objects are not.
    if np.linalg.norm(pos - np.asarray(state.position)) > .02:
        return None
    actual = np.asarray(state.orientation)
    if min(np.linalg.norm(quat - actual), np.linalg.norm(quat + actual)) > .02:
        return None
    return deepcopy(hint)
