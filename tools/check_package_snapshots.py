"""Run from the release checkout with PYTHONPATH=src. Verify each episode and the matching archived initial snapshot."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py

from long_horizon_vla.benchmark.initial_snapshot import read_snapshot
from long_horizon_vla.runtime.scene_config import SceneConfig
from long_horizon_vla.runtime.snapshot import PhysicsSnapshot
from long_horizon_vla.utils.physics_snapshot_schema import OLD_CONTAINER


def check(case):
    root, problem, meta_digest, frame_digest = case
    try:
        directory = root / "datasets" / problem / "extras" / "episode_000000"
        meta = (directory / "ep_meta.json").read_bytes()
        if sha256(meta).hexdigest() != meta_digest:
            raise ValueError("ep_meta.json checksum")
        raw = json.loads(meta)["episode_extra_info"]["render_config"]["scene_config"]
        scene = SceneConfig.model_validate(raw)
        out = scene.model_dump(mode="json")
        if out != raw:
            raise ValueError(f"Scene round trip mismatches in {[k for k in raw if raw[k]!=out.get(k)]}")
        data = (directory / "physics.h5").read_bytes()
        if sha256(data).hexdigest() != frame_digest:
            raise ValueError("physics.h5 checksum")
        archived = (root / "problems" / problem / "initial_snapshot.h5").read_bytes()
        if archived != data:
            raise ValueError("Initial snapshot differs from the episode HDF5")
        with h5py.File(io.BytesIO(data), "r") as h5:
            stream = h5[OLD_CONTAINER]
            if dict(stream.attrs) != {"format": "PhysicsSnapshot.to_hdf5", "snapshot_count": 1,
                                      "snapshot_version": 3} or len(stream) != 1:
                raise ValueError("Unexpected frame container")
            frame = PhysicsSnapshot.from_hdf5(stream["snapshot_000000"])
        # Compare with the independent records reader, which never imports the runtime codec.
        original = read_snapshot(io.BytesIO(archived))
        index = frame.rigid_body_state_index
        if not all(getattr(index, key) == value for key, value in vars(original.rigid_body_state_index).items()):
            raise ValueError("Archived rigid pose mismatch")
        if any(getattr(original, k) != getattr(frame, k) for k in (
            "uuid", "simulation_time", "timestamp", "physics_timestep"
        )):
            raise ValueError("Archived time or ID mismatch")
        for key in ("current_joint_states", "target_joint_states"):
            left, right = getattr(original, key)[0], getattr(frame, key)[0]
            if left.names != right.names or left.prim_path != right.prim_path or left.timestamp != right.timestamp:
                raise ValueError("Archived joint metadata mismatch")
            for field in ("positions", "velocities", "efforts"):
                a, b = getattr(left, field), getattr(right, field)
                if (a is None) != (b is None) or (a is not None and a.tobytes() != b.tobytes()):
                    raise ValueError("Archived joint values mismatch")
        if index.mapping_hash != frame.compute_mapping_hash(index.prim_paths):
            raise ValueError("Incorrect rigid mapping hash")
        if frame.to_dict() != PhysicsSnapshot.from_buffer(frame.to_buffer()).to_dict():
            raise ValueError("Frame round trip mismatch")
        return problem, (len(index.prim_paths), len(frame.current_joint_states[0].names),
                         len(scene.sensors)), None
    except Exception as exc:
        return problem, None, f"{type(exc).__name__}: {exc}"


def cases(root):
    rows = [json.loads(line) for line in (root / "checksums.jsonl").read_text().splitlines()]
    sums = {r["path"]: r["sha256"] for r in rows}
    problems = sorted(k.split("/")[1] for k in sums if k.endswith("/initial_snapshot.h5"))
    count = json.loads((root / "evaluation_package.json").read_text())["selected_episodes"]
    if len(set(problems)) != count or count != 800:
        raise ValueError(f"Expected 800 unique cases in {root}")
    for problem in problems:
        folder = f"datasets/{problem}/extras/episode_000000"
        digest = sums[folder + "/physics.h5"]
        if digest != sums[f"problems/{problem}/initial_snapshot.h5"]:
            raise ValueError(f"Archived HDF5 has different manifest checksum for {problem}")
        yield root, problem, sums[folder + "/ep_meta.json"], digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Worker count must be positive")
    if args.roots[0].resolve() == args.roots[1].resolve():
        parser.error("Pass the seen and unseen packages")
    errors = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for root in args.roots:
            stats = Counter()
            for n, (problem, shape, error) in enumerate(pool.map(check, cases(root)), 1):
                if error:
                    errors[error] += 1
                    if errors[error] <= 3:
                        print(root.name, problem, error, flush=True)
                else:
                    stats[shape] += 1
                if n % 100 == 0:
                    print(root.name, n, "ok", sum(stats.values()), flush=True)
            print("counts by (rigid bodies, joints, sensors)", dict(stats), flush=True)
    print("issues", dict(errors))
    raise SystemExit(int(bool(errors)))
