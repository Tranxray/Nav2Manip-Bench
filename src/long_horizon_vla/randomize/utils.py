"""Load the three render events used by the released benchmark."""
from __future__ import annotations

import json
from pathlib import Path

from long_horizon_vla.runtime.events import EventScope, RenderEvent

from .camera_randomizer import CameraRandomizer, CameraRandomizerConfig
from .hdri_randomizer import HDRIRandomizer, HDRIRandomizerConfig
from .light_randomizer import LightRandomizer, LightRandomizerConfig


def load_events_from_config(
    path: Path | str | None,
    *,
    scope: EventScope = EventScope.RENDER,
) -> dict[str, RenderEvent]:
    if scope is not EventScope.RENDER:
        raise ValueError("Only render events are supported")
    if path is None:
        return {}

    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        import json5

        payload = json5.loads(text)
    for name in ("background", "joint"):
        if payload.get(name, {}).get("enable", False):
            raise ValueError(f"{name} randomization is unavailable in benchmark rendering")

    events = {}
    for name, config_type, event_type in (
        ("camera", CameraRandomizerConfig, CameraRandomizer),
        ("hdri", HDRIRandomizerConfig, HDRIRandomizer),
        ("light", LightRandomizerConfig, LightRandomizer),
    ):
        config = config_type(**payload.get(name, {}))
        if not isinstance(config.enable, bool):
            raise ValueError(f"{name}.enable must be a boolean")
        if config.enable:
            events[name] = event_type(config)
    return events
