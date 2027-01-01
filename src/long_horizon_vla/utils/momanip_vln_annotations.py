"""Final VLN annotations that may change during online handoff planning."""
from copy import deepcopy
from typing import Any

VLN_PLANNED_ANNOTATION_KEYS = (
    "language_instruction", "pick_instruction", "preserve_recorded_instruction",
    "vln_instruction_source", "vln_instruction_steps", "vln_motion_segments",
    "vln_route_xy", "vln_route_length_m", "vln_pick_route_xy", "vln_full_route_xy",
    "vln_transition_xy", "vln_transition_original_xy", "vln_transition_geometric_xy",
    "vln_transition_target_distance_m", "vln_transition_target_visible",
    "vln_transition_visibility", "vln_transition_handoff_alignment",
    "vln_transition_handoff_mode", "vln_transition_predicted_pose",
    "vln_transition_local_validity_refinement",
)


def vln_planned_annotations(info: dict[str, Any]) -> dict[str, Any]:
    """Snapshot planning annotations without replacing initial physical state."""
    return {key: deepcopy(info[key]) for key in VLN_PLANNED_ANNOTATION_KEYS if key in info}


def append_final_vln_annotations(task: Any) -> None:
    info = task.task_info
    if info.get("episode_variant", "clean") != "clean":
        return
    if not info.get("vln_command_annotation_valid") or info.get("vln_transition_xy") is None:
        return
    append_metric = getattr(task, "append_metric_line", None)
    if callable(append_metric):
        append_metric({"event": "vln_planned_annotations", "annotations": vln_planned_annotations(info)})
