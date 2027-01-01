"""Exercise real file formats with a synthetic clock and four in-memory cameras."""
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from long_horizon_vla.app.datagen.export_episode_native_dataset import export_episode_native_dataset
from long_horizon_vla.app.render.momanip import _offline_render_runtime as offline
from long_horizon_vla.app.render.momanip import offline_render_app
from long_horizon_vla.app.render.momanip.camera_paths import CAMERA_NAMES
from long_horizon_vla.benchmark.command_io import read_commands
from long_horizon_vla.benchmark.config import read_json, write_json
from long_horizon_vla.benchmark.render import head_first_frame
from long_horizon_vla.env.recording import record_episode
from long_horizon_vla.runtime.commands import AgentCommand, JointState
from long_horizon_vla.runtime.scene_config import SceneConfig
from long_horizon_vla.runtime.snapshot import PhysicsSnapshot, RigidBodyStateIndex


def _world():
    scene = SceneConfig(objects=[{"prim_path": path} for path in (
        "/World/Scene", "/World/MomanipPick_a", "/World/MomanipPick_inactive",
    )])
    init = {"objects": [{"prim_path": "/World/MomanipPick_a", "support_platform_prim_path": "floor"}]}
    env = SimpleNamespace(control_dt=0.025, episode_id="ep", scene_config=scene)
    episode = SimpleNamespace(metadata={"episode_init": init, "scene": "test"})
    return SimpleNamespace(env=env, episode=episode)


def _record(root):
    world = _world()
    with record_episode(world, root, record_dt=0.05) as capture:
        for i in range(5):
            now = 2 + i * world.env.control_dt
            world.env.get_snapshot = lambda: PhysicsSnapshot(
                simulation_time=now, physics_timestep=0.0005,
                rigid_body_state_index=RigidBodyStateIndex(
                    prim_paths=["/World/MomanipPick_a"], positions=[[i, 0, 0]],
                    orientations=[[0, 0, 0, 1]], categories=["object"],
                ),
            )
            joint = JointState(names=["q1", "q2"], positions=[i, None])
            capture(AgentCommand(command={"joint_states": [joint]},
                                 metadata={"phase": "hold" if i == 4 else "policy_rollout"}), now)


def test_record_commands_and_pre_action_snapshots(tmp_path):
    from long_horizon_vla.utils.physics_snapshot_io import SnapshotReaderHDF5

    root = tmp_path / "sim"
    _record(root)
    timeline = [json.loads(line) for line in (root / "planner_commands.timeline.jsonl").read_text().splitlines()]
    assert [row["record_frame_index"] for row in timeline] == [0, 0, 1, 1, 2]
    assert read_json(root / "metadata.json")["phases"] == ["policy_rollout", "policy_rollout", "hold"]
    commands = read_commands(root / "planner_commands.h5", 5, [])
    for step, command in enumerate(commands):
        np.testing.assert_equal(command.command["joint_states"][0].positions, [step, np.nan])
    with SnapshotReaderHDF5(root / "physics.h5") as reader:
        assert len(reader) == 3
        assert [reader.get(i).simulation_time for i in range(3)] == [2.0, 2.05, 2.1]


def test_failed_producer_does_not_publish_recording(tmp_path):
    root = tmp_path / "sim"
    world = _world()
    world.env.get_snapshot = PhysicsSnapshot
    with pytest.raises(ValueError, match="drift"):
        with record_episode(world, root, record_dt=0.05) as capture:
            capture(None, 0.0)
            capture(None, 0.05)
    assert not (root / "metadata.json").exists()


class _Camera:
    def __init__(self):
        self.camera = self

    def add_distance_to_image_plane_to_frame(self):
        self.depth_ready = True

    def add_instance_segmentation_to_frame(self):
        self.id_ready = True

    def get_data(self):
        return np.full((32, 48, 4), [255, 80, 0, 255], np.uint8)

    def get_depth(self):
        assert self.depth_ready
        return np.full((32, 48), 1.25, dtype=np.float32)

    def get_segmentation(self):
        assert self.id_ready
        return {"data": np.full((32, 48), 70000, np.uint32),
                "info": {"idToLabels": {70000: "mug"}}}


def test_local_video_export(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pq = pytest.importorskip("pyarrow.parquet")
    from long_horizon_vla.app.render.momanip import scene_placeholders, snapshot_renderer

    root, shard, dataset = (tmp_path / name for name in ("sim", "shard", "dataset"))
    _record(root)
    steps, times = [], []

    class Renderer:
        def __init__(self, config):
            self.config = config
            self.sensors = {name: {"config": SimpleNamespace(name=name), "instance": _Camera()}
                            for name in CAMERA_NAMES}

        def initialize(self):
            assert self.config.fast_load and Path(self.config.isaac_sim_config.experience).is_absolute()
            assert [o.prim_path for o in self.config.scene_config.objects] == [
                "/World/Scene", "/World/MomanipPick_a",
            ]

        def get_sensor(self, path):
            return self.sensors[path]["instance"]

        def set_physics_snapshot(self, snapshot):
            times.append(snapshot.simulation_time)

        def step(self, n, *, physics, render):
            assert render and not physics
            steps.append(n)

        def close(self):
            steps.append("closed")

    monkeypatch.setattr(snapshot_renderer, "MomanipSnapshotRenderer", Renderer)
    monkeypatch.setattr(scene_placeholders, "hide_renderer_placeholders", lambda *_: [])
    monkeypatch.delenv("MOMANIP_RENDER_REPLAY_DIR", raising=False)
    events = tmp_path / "events.json"
    write_json(events, {name: {"enable": False} for name in ("camera", "light", "hdri")})
    args = offline_render_app._parse_args([
        "--sim-run-root", str(root), "--shard-path", str(shard), "--record-fps", "20",
        "--record-depth", "--record-segmentation", "--event-config-path", str(events),
    ])
    offline.run(args)
    assert times == [2.0, 2.05, 2.1]
    assert steps == [20, 1, 1, 1, "closed"]
    export_episode_native_dataset(sim_run_root=root, shard_root=shard,
                                  output_root=dataset, scene_name="test")
    extra = dataset / "extras" / "episode_000000"
    assert head_first_frame(dataset, tmp_path / "first.png")["shape"] == [32, 48, 3]
    assert len(list(dataset.rglob("*.mp4"))) == 4
    assert read_json(extra / "ep_meta.json")["sensor_arrays"]["segmentation_label_validation"]["complete"]
    with h5py.File(extra / "sensors.h5") as arrays:
        for name in CAMERA_NAMES:
            np.testing.assert_equal(arrays[f"depth/{name}"][()], 1.25)
            np.testing.assert_equal(arrays[f"segmentation/{name}"][()], 70000)
    table = pq.read_table(dataset / "data/chunk-000/episode_000000.parquet")
    assert table["timestamp"].to_pylist() == [0.0, 0.05, 0.1]
    assert table["phase"].to_pylist() == ["policy_rollout", "policy_rollout", "hold"]
