"""Explicit release identity for the shared Pick repair and its task families."""

SHARED_PICK_RELEASE = "pick_v0.5.7"


def shared_pick_release(config) -> bool:
    value = getattr(config, "shared_pick_baseline_version", None)
    if value not in (None, SHARED_PICK_RELEASE):
        raise ValueError(f"unsupported shared Pick release: {value!r}")
    return value == SHARED_PICK_RELEASE


def pick_behavior_version(config, legacy_version: str) -> str:
    return SHARED_PICK_RELEASE if shared_pick_release(config) else legacy_version
