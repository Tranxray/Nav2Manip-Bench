"""Versioned retention and structural checks for published target assignments."""

from typing import Any

from long_horizon_vla.utils.momanip_native_metadata import (
    NATIVE_TASK_VERSION,
    NATIVE_TASK_VERSIONS,
    native_lineage,
    validate_native_metadata,
)

VLN_CLUTTER_TASK_VERSIONS = frozenset({"vln_pick_v1.4", "vln_pick_v1.4.1", "vln_pick_v1.4.7", "vln_pick_v1.4.8", "vln_pick_v1.4.9", "vln_pick_v1.4.10", "vln_pick_v1.4.10.1", "vln_pick_v1.4.10.2", NATIVE_TASK_VERSION})
PICK_CLUTTER_TASK_VERSIONS = frozenset({"pick_v0.6", "pick_v0.6.7", "pick_v0.6.8", "pick_v0.7"})
CLUTTER_TASK_VERSIONS = PICK_CLUTTER_TASK_VERSIONS | VLN_CLUTTER_TASK_VERSIONS


ACCEPTED_SINGLE_POLICY = "accepted_single_v1"
COMPLETE_PAIR_EVAL_POLICY = "complete_pair_eval_v1"
MIN_TWO_TARGETS_POLICY = "min_two_targets_v1"
# One clean episode qualifies its group, including paired recovery episodes.
TRAINING_SINGLE_POLICY = "training_single_v1"


def retains_multi_target_group(init: dict[str, Any] | None) -> bool:
    return bool(isinstance(init, dict) and init.get("task_version") in {"pick_v0.6.8", "pick_v0.7", "vln_pick_v1.4.8", "vln_pick_v1.4.9", "vln_pick_v1.4.10", "vln_pick_v1.4.10.1", "vln_pick_v1.4.10.2"}
                and init.get("target_assignment_retention_policy") == MIN_TWO_TARGETS_POLICY)


def retains_training_single(init: dict[str, Any] | None) -> bool:
    return bool(
        isinstance(init, dict)
        and init.get("task_version") in CLUTTER_TASK_VERSIONS
        and init.get("target_assignment_retention_policy") == TRAINING_SINGLE_POLICY
    )


def retains_qualified_single(init: dict[str, Any] | None) -> bool:
    return bool(
        isinstance(init, dict)
        and init.get("task_version") in CLUTTER_TASK_VERSIONS
        and init.get("target_assignment_retention_policy") == ACCEPTED_SINGLE_POLICY
    ) or retains_training_single(init)


def tracks_published_pairs(init: dict[str, Any] | None) -> bool:
    """Publish versioned group status incrementally, one export at a time."""
    return bool(isinstance(init, dict) and init.get("task_version") in CLUTTER_TASK_VERSIONS
                and init.get("target_assignment_retention_policy") in {
                    ACCEPTED_SINGLE_POLICY, COMPLETE_PAIR_EVAL_POLICY, MIN_TWO_TARGETS_POLICY,
                    TRAINING_SINGLE_POLICY,
                })


def complete_target_pair(
    inits: list[dict[str, Any]], *, validate_native_layout: bool = True
) -> bool:
    """Validate distinct clean assignments and return the versioned retention gate.

    v0.6.8 requires any two of 2..6 candidates; legacy pairs require both;
    training_single_v1 is one clean of 2..6 candidates.
    """
    if inits and retains_training_single(inits[0]):
        if len(inits) != 1:
            raise ValueError("training single group must contain exactly one clean member")
        init = inits[0]
        candidates = init.get("target_candidate_object_ids") or []
        index = init.get("target_assignment_index")
        if validate_native_layout:
            validate_native_metadata(init)
        if (not 2 <= len(candidates) <= 6 or len(set(candidates)) != len(candidates) or not init.get("layout_id")
                or type(index) is not int or not 0 <= index < len(candidates)
                or init.get("target_object_id") != candidates[index]):
            raise ValueError("training single group needs 2..6 distinct candidates, a layout_id and its target index")
        return True
    if inits and retains_multi_target_group(inits[0]):
        first = inits[0]
        candidates = first.get("target_candidate_object_ids") or []
        if not 2 <= len(candidates) <= 6 or len(set(candidates)) != len(candidates) or not first.get("layout_id"):
            raise ValueError("multi-target group needs 2..6 distinct candidates and a layout_id")
        if not 1 <= len(inits) <= len(candidates):
            raise ValueError("invalid multi-target clean member count")
        for init in inits:
            if validate_native_layout:
                validate_native_metadata(init)
            if init.get("task_version") != first.get("task_version"):
                raise ValueError("multi-target group mixes task versions")
            index = init.get("target_assignment_index")
            if (not retains_multi_target_group(init)
                    or init.get("target_candidate_object_ids") != candidates
                    or init.get("layout_id") != first["layout_id"]
                    or init.get("target_assignment_group_id") != first.get("target_assignment_group_id")
                    or type(index) is not int or not 0 <= index < len(candidates)
                    or init.get("target_object_id") != candidates[index]):
                raise ValueError("inconsistent multi-target candidates, layout or index")
        if len({i["target_object_id"] for i in inits}) != len(inits):
            raise ValueError("duplicate target assignment target")
        return len(inits) >= 2
    if len(inits) not in {1, 2}:
        raise ValueError(
            "target assignment group must contain one or two clean members"
        )
    first = inits[0]
    candidates = set(first.get("target_candidate_object_ids") or [])
    if len(candidates) != 2 or not first.get("layout_id"):
        raise ValueError("target assignment group needs two candidates and a layout_id")
    for init in inits:
        if validate_native_layout:
            validate_native_metadata(init)
        if init.get("task_version") == NATIVE_TASK_VERSION and native_lineage(
            init
        ) != native_lineage(first):
            raise ValueError(
                "v1.5 target assignment changes native layout or cleanup variant"
            )
        if (
            init.get("task_version") != first.get("task_version")
            or init.get("target_assignment_index") not in {0, 1}
            or init.get("target_object_id") not in candidates
            or set(init.get("target_candidate_object_ids") or []) != candidates
            or init.get("layout_id") != first["layout_id"]
        ):
            raise ValueError(
                "inconsistent target assignment candidates, layout or index"
            )
    if len({i["target_assignment_index"] for i in inits}) != len(inits):
        raise ValueError("duplicate target assignment index")
    if len({i["target_object_id"] for i in inits}) != len(inits):
        raise ValueError("duplicate target assignment target")
    return len(inits) == 2


def validate_recovery_parent(init: dict[str, Any], parent: dict[str, Any], *,
                             allow_external_v149_parent: bool = False,
                             validate_native_layout: bool = True) -> None:
    """Validate scene/target lineage and version-specific instruction scope."""
    target_switch = init.get("intervention_type") == "target_object_switch"
    if allow_external_v149_parent and not (
        target_switch and init.get("task_version") == "vln_pick_v1.4.10"
        and parent.get("task_version") == "vln_pick_v1.4.9"
        and init.get("backfill_protocol") == "v149_clean_to_v1410_target_recovery_v1"
    ):
        raise ValueError("unsupported external recovery version relationship")
    for key in ("task_version", "layout_id",
                "target_assignment_group_id", "target_assignment_index"):
        if key == "task_version" and allow_external_v149_parent:
            continue
        if init.get(key) != parent.get(key):
            raise ValueError(f"recovery parent mismatch: {key}")
    if init.get("task_version") in NATIVE_TASK_VERSIONS:
        if validate_native_layout:
            validate_native_metadata(init)
            validate_native_metadata(parent)
        if native_lineage(init) != native_lineage(parent):
            raise ValueError(
                "recovery parent mismatch: native layout or cleanup variant"
            )

    if retains_multi_target_group(parent):
        if not retains_multi_target_group(init) or init.get("target_candidate_object_ids") != parent.get("target_candidate_object_ids"):
            raise ValueError("recovery parent mismatch: target candidates")
    if target_switch:
        target = init.get("target_object_id")
        annotation = init.get("instruction_annotation") or {}
        source_objects = {obj.get("object_id"): obj for obj in parent.get("objects", [])}
        old = source_objects.get(parent.get("target_object_id"), {})
        new = source_objects.get(target, {})
        if (not target or target == parent.get("target_object_id")
                or init.get("source_target_object_id") != parent.get("target_object_id")
                or init.get("recovery_target_object_id") != target
                or not old.get("support_platform_prim_path")
                or new.get("support_platform_prim_path") != old.get("support_platform_prim_path")
                or init.get("source_target_prim_path") != old.get("prim_path")
                or init.get("recovery_target_prim_path") != new.get("prim_path")):
            raise ValueError("recovery parent mismatch: target switch")
        if (annotation.get("target_object_id") != target
                or not annotation.get("instruction")
                or init.get("language_instruction") != annotation["instruction"]
                or init.get("source_language_instruction") != parent.get("language_instruction")):
            raise ValueError("recovery parent mismatch: target switch instruction")
        return
    if init.get("target_object_id") != parent.get("target_object_id"):
        raise ValueError("recovery parent mismatch: target_object_id")
    if init.get("task_version") in VLN_CLUTTER_TASK_VERSIONS:
        if (
            not parent.get("pick_instruction")
            or init.get("language_instruction") != parent["pick_instruction"]
            or init.get("source_language_instruction")
            != parent.get("language_instruction")
        ):
            raise ValueError("recovery parent mismatch: language_instruction")
    elif init.get("language_instruction") != parent.get("language_instruction"):
        raise ValueError("recovery parent mismatch: language_instruction")
