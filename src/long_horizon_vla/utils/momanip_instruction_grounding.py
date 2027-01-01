"""Shared, simulator-independent language checks for Pick v0.6."""

from __future__ import annotations

import re
from typing import Any
from long_horizon_vla.utils.momanip_instruction_taxonomy import (
    INSTRUCTION_TAXONOMY_VERSION, validate_reviewed_object_classes,
)


_PLATFORM_ALIASES = {
    "keting zhuozi 01 1": "coffee table",
    "keting zhuozi 01 3": "round wooden table",
}


def platform_instruction_name(platform: dict[str, Any]) -> str:
    name = re.sub(r"[_\-]+", " ", str(platform.get("name") or "").strip())
    name = " ".join(name.lower().split())
    name = re.sub(r"^(?:a|an|the)\s+", "", name).strip(" .")
    name = _PLATFORM_ALIASES.get(name, name)
    if not name or not re.fullmatch(r"[a-z]+(?: [a-z]+)*", name):
        raise ValueError(
            "pick_v0.6 platform has no readable instruction name: "
            f"{platform.get('name')!r}"
        )
    return name


def class_unique_grounding(
    *,
    objects: list[dict[str, Any]],
    target_object_id: str,
    active_platform: dict[str, Any],
    platforms: list[dict[str, Any]],
) -> dict[str, Any]:
    if (
        not isinstance(objects, list)
        or not all(isinstance(o, dict) for o in objects)
        or not isinstance(platforms, list)
        or not all(isinstance(p, dict) for p in platforms)
    ):
        raise ValueError("pick_v0.6 objects and platforms must be lists of metadata objects")
    validate_reviewed_object_classes(objects)
    targets = [o for o in objects if o.get("object_id") == target_object_id]
    flagged = [o for o in objects if o.get("is_target") is True]
    if len(targets) != 1 or (flagged and flagged != targets):
        raise ValueError("pick_v0.6 target identity is inconsistent")
    target = targets[0]
    target_class = str(target.get("instruction_class") or "")
    support = str(target.get("support_platform_prim_path") or "")
    local = [o for o in objects if o.get("support_platform_prim_path") == support]
    local_matches = [o for o in local if o.get("instruction_class") == target_class]
    if not target_class or not support or len(local_matches) != 1:
        raise ValueError("pick_v0.6 instruction is not class-unique on its support")
    active_prim = active_platform.get("prim_path")
    if active_prim and active_prim != support:
        raise ValueError("pick_v0.6 target support does not match active platform")
    name = platform_instruction_name(active_platform)
    names = {support: name}
    for platform in platforms:
        prim = str(platform.get("prim_path") or "")
        if not prim:
            raise ValueError("pick_v0.6 platform is missing its prim_path")
        platform_name = platform_instruction_name(platform)
        if prim in names and names[prim] != platform_name:
            raise ValueError("pick_v0.6 platform descriptions are inconsistent")
        names[prim] = platform_name
    matches = []
    for obj in objects:
        obj_support = str(obj.get("support_platform_prim_path") or "")
        if obj_support not in names:
            raise ValueError(f"pick_v0.6 object support is not described: {obj_support!r}")
        # A generic "table" or "side table" also describes a more specific
        # "round wooden table" or "round side table" in the metadata catalog.
        platform_matches = set(name.split()).issubset(names[obj_support].split())
        if obj.get("instruction_class") == target_class and platform_matches:
            matches.append(str(obj.get("object_id") or ""))
    if matches != [target_object_id]:
        raise ValueError(
            "pick_v0.6 instruction is ambiguous across platforms: "
            f"class={target_class!r}, platform={name!r}, matches={matches}"
        )
    return {
        "instruction_taxonomy_version": INSTRUCTION_TAXONOMY_VERSION,
        "strategy": "class_and_platform_unique_in_scene",
        "uniqueness_scope": "episode_objects",
        "unique": True,
        "platform_name": name,
        "platform_name_source": "normalized_platform_name",
        "instruction_class": target_class,
        "instruction_class_name": target.get("instruction_class_name") or target_class,
        "instruction_class_zh": target.get("instruction_class_zh"),
        "visual_confusion_group": target.get("visual_confusion_group"),
        "support_platform_prim_path": support,
        "candidate_object_ids": [str(o.get("object_id") or "") for o in local],
        "matching_object_ids": [target_object_id],
        "scene_matching_object_ids": matches,
    }


def frozen_grounding(info: dict[str, Any], target_id: str) -> dict[str, Any]:
    """Describe the frozen layout, including intentional same-class distractors."""
    objects = info["objects"]
    targets = [o for o in objects if o["is_target"]]
    if len(targets) != 1 or targets[0]["object_id"] != target_id:
        raise ValueError("Frozen target identity mismatch")
    target = targets[0]
    support = target["support_platform_prim_path"]
    category = target["instruction_class"]
    names = {"floor": "floor"}
    for platform in info["platforms"]:
        names[platform["prim_path"]] = platform_instruction_name(platform)
    name = names[support]
    local = [o for o in objects if o["support_platform_prim_path"] == support]
    matching = [o["object_id"] for o in local if o["instruction_class"] == category]
    # Preserve the generator's semantics for generic platform descriptions.
    tokens = set(name.split())
    scene = [o["object_id"] for o in objects if o["instruction_class"] == category
             and tokens.issubset(names[o["support_platform_prim_path"]].split())]
    unique = scene == [target_id]
    return {
        "instruction_class": category,
        "platform_name": name,
        "support_platform_prim_path": support,
        "candidate_object_ids": [o["object_id"] for o in local],
        "matching_object_ids": matching,
        "scene_matching_object_ids": scene,
        "unique": unique,
        "uniqueness_scope": "episode_objects",
        "strategy": ("class_and_platform_unique_in_scene" if unique
                     else "class_and_platform_not_unique_in_scene"),
    }
