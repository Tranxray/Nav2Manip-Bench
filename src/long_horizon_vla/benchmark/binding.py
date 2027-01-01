"""Check the files and scene split bound to each task.

A subset of a registry may have a different overall digest. Verify every
referenced scene, object, support platform, robot and pool file against the
task's recorded SHA-256 digest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

BINDING_VERSION = "per_file_v1"
REGISTRY = "config/registry.json"


def _sha256(path: Path, cache: dict[Path, str]) -> str | None:
    if path not in cache:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                h.update(block)
        cache[path] = h.hexdigest()
    return cache[path]


def _rows(registry: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    return {kind: {row["id"]: row for row in registry[kind]} for kind in ("scenes", "objects", "platforms")}


def _scene_id(binding: dict[str, Any]) -> str:
    family, _, scene = str(binding["scene_key"]).partition("/")
    if family != "astra" or not scene:
        raise ValueError(f"unsupported scene key {binding['scene_key']}")
    return scene


def bound_files(registry: dict[str, Any], binding: dict[str, Any]) -> tuple[dict[str, str], str]:
    """{path: sha256} of what ``binding`` uses, as ``registry`` lists it, and the scene's split there."""
    rows = _rows(registry)
    scene = rows["scenes"].get(_scene_id(binding))
    if scene is None:
        raise ValueError(f"scene {binding['scene_key']} not in the registry")
    records = list(scene["files"].values())
    for kind in ("objects", "platforms"):
        for identifier in binding.get(kind) or []:
            row = rows[kind].get(identifier)
            if row is None:
                raise ValueError(f"{kind[:-1]} {identifier} not in the registry")
            records += row["files"].values()
    records += (registry.get("pools") or {}).values()
    files = {r["path"]: r["sha256"] for r in records}
    files.update(binding.get("robot_files_sha256") or {})
    return dict(sorted(files.items())), scene["split"]


def check(binding: dict[str, Any], bundle: Path, *, cache: dict[Path, str] | None = None) -> dict[str, Any]:
    """Whether ``bundle`` provides exactly the bound files; raises with the differences.

    Packages before per_file_v1 carry only the whole registry's hash, which no
    copy of the package can match; they are reported, not checked.
    """
    if binding.get("binding_version") != BINDING_VERSION:
        return {"mode": "registry_only", "checked": False}
    cache = {} if cache is None else cache
    bundle = Path(bundle)
    if binding.get("external_n3"):
        from long_horizon_vla.utils.momanip_n3_assets import verify_descriptor
        verify_descriptor(binding["external_n3"])
    current, split = bound_files(json.loads((bundle / REGISTRY).read_text()), binding)
    problems = []
    if split != binding["scene_split"]:
        problems.append(f"scene split {split}, bound {binding['scene_split']}")
    rows = sorted(p for p in set(current) | set(binding["files"]) if current.get(p) != binding["files"].get(p))
    if rows:
        problems.append(f"registry rows differ for {len(rows)} files: {rows[:5]}")
    files = sorted(p for p, sha in binding["files"].items() if _sha256(bundle / p, cache) != sha)
    if files:
        problems.append(f"{len(files)} files missing or changed: {files[:5]}")
    if problems:
        raise ValueError("asset binding not satisfied: " + "; ".join(problems))
    return {"mode": BINDING_VERSION, "checked": True, "files": len(binding["files"])}
