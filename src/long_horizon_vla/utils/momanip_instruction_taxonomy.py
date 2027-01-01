"""Reviewed object nouns for the frozen production asset pool, without a simulator."""
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

INSTRUCTION_TAXONOMY_VERSION = 2
V0_6_INSTRUCTION_ANNOTATION_VERSION = 4


@lru_cache(maxsize=1)
def reviewed_instruction_classes() -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "config/momanip_instruction_taxonomy_v2.json"
    payload = json.loads(path.read_text())
    if payload["version"] != INSTRUCTION_TAXONOMY_VERSION:
        raise ValueError("instruction taxonomy registry version mismatch")
    return payload["classes"]


def catalog_object_id(obj: dict[str, Any]) -> str:
    object_id = str(obj.get('object_id') or '')
    if obj.get('role') == 'scene_background' and object_id.startswith('native_background_'):
        return str(obj.get('source_object_id') or '')
    return object_id


def validate_reviewed_object_classes(objects: list[dict[str, Any]]) -> None:
    registry = reviewed_instruction_classes()
    for obj in objects:
        object_id = str(obj.get("object_id") or "")
        if not object_id.startswith("pickandplace_") and obj.get("source") != "storage/Assets_PickandPlace":
            continue
        expected = registry.get(catalog_object_id(obj))
        if expected is None:
            raise ValueError(f"unreviewed production instruction asset: {object_id}")
        if obj.get("instruction_class") != expected:
            raise ValueError(
                f"instruction class disagrees with reviewed visible object: "
                f"{object_id}: recorded={obj.get('instruction_class')!r}, expected={expected!r}"
            )
        if obj.get("instruction_class_name", expected.replace("_", " ")) != expected.replace("_", " "):
            raise ValueError(f"instruction noun disagrees with reviewed class: {object_id}")
        if obj.get("visual_confusion_group", expected) != expected:
            raise ValueError(f"visual confusion group disagrees with reviewed class: {object_id}")
