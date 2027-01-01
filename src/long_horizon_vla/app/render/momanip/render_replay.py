"""Replay an episode's recorded render randomization instead of sampling a new one.

Re-rendering a published episode must reproduce its camera, HDRI and light values. When
``MOMANIP_RENDER_REPLAY_DIR`` is set, ``<dir>/<episode_id>.json`` (the episode's
``render_randomization.events``) is required; its values are written into each event's state
and the state is marked as already reset for this episode, so ``before_episode`` skips sampling
and ``apply`` uses the recorded values. Without the variable, rendering is unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPLAY_DIR_ENV = 'MOMANIP_RENDER_REPLAY_DIR'


def load_recorded_events(episode_id: str) -> dict | None:
    root = os.environ.get(REPLAY_DIR_ENV)
    if not root:
        return None
    return json.loads((Path(root) / f'{episode_id}.json').read_text())


def preload_recorded_state(events: dict, episode_id: str) -> list[str]:
    """Write recorded values into event states; return the names replayed."""
    recorded = load_recorded_events(episode_id)
    if recorded is None:
        return []
    import numpy as np
    replayed = []
    for name, event in events.items():
        if not hasattr(event, '_rng'):
            continue
        values = recorded.get(name)
        if values is None:
            raise KeyError(f'no recorded render randomization for event {name} of episode {episode_id}')
        state = event.state
        for field, value in values.items():
            if field == 'episode_id' or not hasattr(state, field):
                continue
            current = getattr(state, field)
            if isinstance(current, np.ndarray) or (current is None and isinstance(value, list)):
                value = np.asarray(value, dtype=np.float64)
            if field == 'prim_paths' and list(value) != list(current):
                raise ValueError(f'{name}: recorded prims {value} differ from the stage {current}')
            setattr(state, field, value)
        state.episode_id = episode_id
        replayed.append(name)
    return replayed
