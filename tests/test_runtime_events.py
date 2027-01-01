"""Render event contract checks that don't import a simulator or access a stage."""
import json
from pathlib import Path

import numpy as np
import pytest

from long_horizon_vla.app.render.momanip.render_replay import preload_recorded_state
from long_horizon_vla.randomize import load_events_from_config
from long_horizon_vla.runtime.events import EventContext, EventManager, EventScope


def test_expert_render_event_order_and_recorded_replay(tmp_path, monkeypatch):
    # Use the released event configuration and the compact asset path convention.
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "bundle_paths.json").write_text('{"layout": "compact-v1"}')
    (tmp_path / "config").mkdir()
    (tmp_path / "config/registry.json").write_text('{"scenes": [], "objects": [], "platforms": []}')
    sky = tmp_path / "shared/hdri/hdr_4k/sky.exr"
    sky.parent.mkdir(parents=True)
    sky.touch()
    monkeypatch.setenv("MOMANIP_ASSET_BUNDLE_ROOT", str(tmp_path))
    path = Path(__file__).resolve().parents[1] / "src/long_horizon_vla/config/momanip_event_config.json"
    events = load_events_from_config(path, scope=EventScope.RENDER)
    assert list(events) == ["camera", "hdri", "light"]
    # Only the interaction with the renderer is substituted. Sampling, event
    # dispatch, serialization and replay use the real implementations.
    calls = []
    for index, (name, event) in enumerate(events.items()):
        event._rng = np.random.default_rng(index)
        monkeypatch.setattr(event, "startup", lambda ctx, key=name: calls.append(("start", key)))
        monkeypatch.setattr(event, "apply", lambda ctx, key=name: calls.append(("apply", key)))

    manager = EventManager(scope=EventScope.RENDER, events=events)
    manager.startup(EventContext())
    camera = events["camera"].state
    camera.prim_paths = ["/wrist"]
    camera.local_pos_stack = np.zeros((1, 3))
    camera.local_quat_xyzw_stack = np.array([[0, 0, 0, 1]], dtype=float)
    camera.local_pos_offset = np.zeros((1, 3))
    camera.local_rot_rpy_offset = np.zeros((1, 3))
    light = events["light"].state
    light.prim_paths = ["/rect"]
    light.authored_intensities = np.array([15000.0])
    events["hdri"].state.prim_path = "/dome"

    episode = EventContext(episode_id="sample")
    manager.before_episode(episode)
    assert calls == [(phase, name) for phase in ("start", "apply") for name in events]
    record = manager.dump_state()
    assert record["light"]["intensities"] == [15000.0]
    assert record["hdri"]["selected_hdri_path"] == str(sky)
    assert "available_hdri_paths" not in record["hdri"]
    assert 0 < abs(record["camera"]["local_pos_offset"][0][0]) <= 0.015
    manager.before_step(episode)
    manager.after_step(episode)
    manager.after_episode(episode)
    assert manager.dump_state() == record

    (tmp_path / "replayed.json").write_text(json.dumps(record, allow_nan=False))
    manager.before_episode(EventContext(episode_id="another"))
    assert manager.dump_state()["camera"]["local_pos_offset"] != record["camera"]["local_pos_offset"]
    monkeypatch.setenv("MOMANIP_RENDER_REPLAY_DIR", str(tmp_path))
    assert preload_recorded_state(events, "replayed") == list(events)
    manager.before_episode(EventContext(episode_id="replayed"))
    assert manager.dump_state() == {k: {**v, "episode_id": "replayed"} for k, v in record.items()}
    camera.prim_paths = ["/wrong"]
    with pytest.raises(ValueError, match="recorded prims"):
        preload_recorded_state(events, "replayed")


@pytest.mark.parametrize("name", ["joint", "background"])
def test_generation_only_events_rejected(tmp_path, name):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({name: {"enable": True}}))
    with pytest.raises(ValueError, match=name):
        load_events_from_config(path)


def test_no_render_events(tmp_path):
    assert load_events_from_config(None) == {}
    path = tmp_path / "config.json"
    path.write_text('{"camera": {"enable": false}}')
    manager = EventManager(events=load_events_from_config(path))
    manager.startup(EventContext())
    manager.before_episode(EventContext(episode_id="plain"))
    assert manager.dump_state() == {}
