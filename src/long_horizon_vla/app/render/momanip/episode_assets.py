"""Select complete episode geometry before rendering any sensor frames."""

from typing import Any

FLOOR_SUPPORT = "floor"


def _platforms(episode_init: dict[str, Any]) -> list[dict[str, Any]]:
    platforms = list(episode_init.get("platforms") or [])
    active = episode_init.get("active_platform")
    if active:
        platforms.append(active)
    return [item for item in platforms if isinstance(item, dict)]


def episode_lazy_asset_selection(
    episode_init: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Include background platforms and every object's declared support."""
    object_ids: set[str] = set()
    prim_paths: set[str] = set()
    for field in ("target_object_id", "distractor_object_id"):
        if episode_init.get(field):
            object_ids.add(str(episode_init[field]))
    for item in episode_init.get("objects") or []:
        if not isinstance(item, dict):
            continue
        if item.get("object_id"):
            object_ids.add(str(item["object_id"]))
        for field in ("prim_path", "support_platform_prim_path"):
            # Floor placement does not reference a support asset.
            if item.get(field) and item[field] != FLOOR_SUPPORT:
                prim_paths.add(str(item[field]))
    for platform in _platforms(episode_init):
        if not platform.get("prim_path"):
            raise ValueError("Episode platform is missing prim_path")
        prim_paths.add(str(platform["prim_path"]))
    if not object_ids and not prim_paths:
        raise ValueError("episode_init contains no target object or active platform asset")
    return sorted(object_ids), sorted(prim_paths)


def validate_episode_asset_activation(
    episode_init: dict[str, Any], activation: dict[str, Any],
) -> None:
    """Reject incomplete activation instead of exporting unsupported objects.

    Only explicitly scene-existing platforms may be absent from the payload
    set: their geometry is supplied by the base scene. Unknown support paths
    are required, rather than silently assumed to belong to the base scene.
    """
    _, required = episode_lazy_asset_selection(episode_init)
    platforms = _platforms(episode_init)
    scene_existing = {
        str(item["prim_path"]) for item in platforms
        if item.get("scene_existing") is True
    }
    # Conflicting metadata must never exempt a separately loaded platform.
    scene_existing -= {
        str(item["prim_path"]) for item in platforms
        if item.get("scene_existing") is not True
    }
    missing = set(required) - set(activation.get("loaded") or []) - scene_existing
    if missing:
        raise RuntimeError(
            "Incomplete episode render assets; refusing to render: "
            + ", ".join(sorted(missing))
        )
