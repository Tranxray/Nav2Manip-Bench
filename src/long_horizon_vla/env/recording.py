"""Sample completed evaluator states without invoking the physics backend."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path

import h5py

from long_horizon_vla.benchmark.command_io import write_command
from long_horizon_vla.benchmark.config import write_json
from long_horizon_vla.runtime.loop import ticks


@contextmanager
def record_episode(world, root: Path, *, record_dt: float):
    """Capture the actual command after cylinder handling, before env.step.

    Keep recording until execute returns, including every command after the
    first success. Publish the manifest only after all files are closed.
    """
    from long_horizon_vla.utils.physics_snapshot_io import SnapshotWriterHDF5

    env = world.env
    stride = ticks(record_dt, env.control_dt)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "scene.json", env.scene_config.model_dump(mode="json"))
    write_json(root / "episode.json", world.episode.metadata)
    start = None
    count = 0
    phases = []
    absent = []
    with (
        SnapshotWriterHDF5(root / "physics.h5", structured=False) as snapshots,
        h5py.File(root / "planner_commands.h5", "x") as commands,
        (root / "planner_commands.timeline.jsonl").open("x", encoding="utf-8") as timeline,
    ):
        stream = commands.create_group("agent_command/agent_commands_binary")

        def capture(command, simulation_time: float):
            nonlocal start, count
            if start is None:
                start = simulation_time
            elapsed = simulation_time - start
            if not math.isclose(elapsed, count * env.control_dt, rel_tol=0, abs_tol=1e-7):
                raise ValueError(f"Command clock drift at step {count}")
            if count % stride == 0:
                snapshots.append(env.get_snapshot())
                metadata = command.metadata if command is not None else {}
                phases.append(metadata.get("phase", "policy_rollout"))
            write_command(stream, count, command)
            if command is None:
                absent.append(count)
            timeline.write(json.dumps({
                "control_step_index": count, "simulation_time_s": simulation_time,
                "episode_time_s": elapsed, "record_frame_index": count // stride,
                "source_command_was_none": command is None,
            }) + "\n")
            count += 1

        yield capture

    if not count:
        raise ValueError("Cannot render an empty episode")
    write_json(root / "metadata.json", {
        "episode_id": env.episode_id, "phases": phases, "record_fps": 1 / record_dt,
        "planner_commands": {
            "format": "momanip_planner_commands", "format_version": 1,
            "command_encoding": "AgentCommand.to_hdf5", "episode_id": env.episode_id,
            "control_dt_s": env.control_dt, "command_hz": 1 / env.control_dt,
            "observation_record_dt_s": record_dt, "observation_fps": 1 / record_dt,
            "commands_per_record_frame": stride, "command_count": count,
            "empty_command_count": len(absent), "none_command_steps": absent,
            "files": {"commands": "planner_commands.h5", "timeline": "planner_commands.timeline.jsonl"},
        },
    })
