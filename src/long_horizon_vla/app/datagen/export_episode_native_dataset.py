"""Publish a single local expert replay in the benchmark's episode layout."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py

from long_horizon_vla.app.render.momanip.camera_paths import CAMERA_NAMES
from long_horizon_vla.app.render.momanip.local_video import video_path
from long_horizon_vla.benchmark.config import read_json, write_json

from .momanip_video_validation import validate_mp4


def _validate_streams(shard, streams, count, fps):
    import cv2

    if streams["frame_count"] != count or streams["fps"] != fps:
        raise ValueError("Rendered frame count or rate differs from the recording")
    for name in CAMERA_NAMES:
        path = video_path(shard, name)
        validate_mp4(path, ffprobe_bin=shutil.which("ffprobe"),
                     expected_frames=count, expected_fps=fps)
        video = cv2.VideoCapture(str(path))
        try:
            ok, frame = video.read()
            if (not ok or list(frame.shape[:2]) != streams["camera_sizes"][name]
                    or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != count
                    or not math.isclose(video.get(cv2.CAP_PROP_FPS), fps, abs_tol=1e-6)):
                raise ValueError(f"Invalid video for {name}")
        finally:
            video.release()
    arrays = streams.get("sensor_arrays")
    if arrays:
        with h5py.File(shard / "sensors.h5", "r") as sensors:
            if sensors.attrs["fps"] != fps:
                raise ValueError("Sensor array rate differs from the recording")
            for kind, dtype in (("depth", "float32"), ("segmentation", "uint32")):
                if arrays[kind]:
                    for name in CAMERA_NAMES:
                        dataset = sensors[f"{kind}/{name}"]
                        if dataset.shape != (count, *streams["camera_sizes"][name]) or dataset.dtype != dtype:
                            raise ValueError(f"Invalid {kind} stream for {name}")


def export_episode_native_dataset(*, sim_run_root: Path, shard_root: Path,
                                  output_root: Path, scene_name: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from long_horizon_vla.utils.physics_snapshot_io import SnapshotReaderHDF5

    if output_root.exists():
        raise FileExistsError(output_root)
    episode = read_json(sim_run_root / "episode.json")
    meta = read_json(sim_run_root / "metadata.json")
    render = read_json(shard_root / "render.json")
    streams = read_json(shard_root / "streams.json")
    if episode["scene"] != scene_name or render["episode_id"] != meta["episode_id"]:
        raise ValueError("Scene or episode differs from the rendered recording")
    fps = meta["record_fps"]
    count = len(meta["phases"])
    with SnapshotReaderHDF5(sim_run_root / "physics.h5") as source:
        if not count or len(source) != count:
            raise ValueError("Snapshot count differs from the recording")
    planner = meta["planner_commands"]
    stride = planner["commands_per_record_frame"]
    with h5py.File(sim_run_root / "planner_commands.h5", "r") as source:
        commands = source["agent_command/agent_commands_binary"]
        if (stride < 1 or len(commands) != planner["command_count"]
                or commands.attrs["action_count"] != len(commands)
                or count != math.ceil(len(commands) / stride)):
            raise ValueError("Planner commands differ from the recording")
    _validate_streams(shard_root, streams, count, fps)
    episode.update(
        episode_uuid=meta["episode_id"], episode_name="episode_000000",
        length=count, episode_index=0, planner_commands=planner,
        render_randomization={"events": render["events"]},
        episode_extra_info={**(episode.get("episode_extra_info") or {}),
                            "render_config": render["render_config"]},
    )
    if streams.get("sensor_arrays"):
        episode["sensor_arrays"] = streams["sensor_arrays"]
    # Build in a sibling directory. A partial export must never appear valid
    # to the independent evaluator process.
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root.parent, prefix=".episode-") as tmp:
        root = Path(tmp) / "dataset"
        extra = root / "extras" / "episode_000000"
        extra.mkdir(parents=True)
        for name in ("physics.h5", "planner_commands.h5", "planner_commands.timeline.jsonl"):
            shutil.copyfile(sim_run_root / name, extra / name)
        if streams.get("sensor_arrays"):
            shutil.copyfile(shard_root / "sensors.h5", extra / "sensors.h5")
        for name in CAMERA_NAMES:
            dest = video_path(root, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(video_path(shard_root, name), dest)
        write_json(extra / "ep_meta.json", episode)
        data = root / "data" / "chunk-000"
        data.mkdir(parents=True)
        pq.write_table(pa.table({
            "phase": meta["phases"], "timestamp": [i / fps for i in range(count)],
            "frame_index": list(range(count)), "episode_index": [0] * count,
        }), data / "episode_000000.parquet")
        write_json(root / "meta" / "info.json", {
            "chunks_size": 1000, "codebase_version": "v2.1",
            "total_episodes": 1, "total_frames": count, "fps": fps,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        })
        root.rename(output_root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--shard-root", "--output-root", "--sim-run-root"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--scene-name", required=True)
    # Old benchmark drivers pass these flags. Local replay always exports
    # one fresh standalone problem and requires the planner-command stream.
    for flag in ("--append", "--require-planner-commands", "--standalone-problems"):
        parser.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    export_episode_native_dataset(sim_run_root=args.sim_run_root, shard_root=args.shard_root,
                                  output_root=args.output_root, scene_name=args.scene_name)


if __name__ == "__main__":
    main()
