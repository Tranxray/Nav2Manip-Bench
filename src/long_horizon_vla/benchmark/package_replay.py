"""Run expert replay on an archive containing recorded commands.

The replay worker builds a temporary run directory from the task and its
simulation rules. It links the dataset and materializes the verified scene
variant. Compare the package digests before and after replay to detect writes.
For older archives, record any episode UUID substitution in the replay report.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from long_horizon_vla.benchmark import binding as binding_mod
from long_horizon_vla.benchmark import config as bconfig

VERIFY_FIELDS = ("passed", "initial_state_sha256_match", "initial_state_bitwise", "model_state_match",
                 "task_info_match", "task_rng_match", "replay.bitwise_identical", "replay.steps",
                 "replay.success", "replay.violated", "exact_state_replay.bitwise_identical",
                 "exact_state_replay.success")
# problem.json certificate.render key -> render.json field
RENDER_FIELDS = {"passed": "passed", "dataset_exact": "dataset_exact",
                 "trace_bitwise": "produce.replay.bitwise_identical",
                 "restore_bitwise": "check.initial_state_bitwise"}
CERTIFICATE_FILES = ("commands.h5", "commands.meta.json", "trace.npz", "tail_trace.npz")
INITIAL_STATE_FILES = ("initial_state.npz", "initial_snapshot.h5", "initial_context.json")


def field(record: dict[str, Any] | None, dotted: str) -> Any:
    for key in dotted.split("."):
        if not isinstance(record, dict):
            return None
        record = record.get(key)
    return record


def view(package_root: Path, problem_id: str, *, bundle: Path, root: Path,
         benchmark: dict[str, Any] | None = None) -> Path:
    """A run directory ``root/<problem_id>`` of one packaged problem; returns its candidate."""
    package_root = Path(package_root).resolve()
    problem_dir = package_root / "problems" / problem_id
    problem = bconfig.read_json(problem_dir / "problem.json")
    packaged = problem_dir / "certificate" / "benchmark.json"
    if packaged.is_file():
        benchmark = bconfig.read_json(packaged)
    elif benchmark is None:
        raise ValueError(f"{problem_id}: the package has no certificate/benchmark.json; "
                         "give the track's benchmark config")
    run = Path(root) / problem_id
    if run.exists():
        raise FileExistsError(f"{run} exists; one view per problem and replay")
    track, scene = problem["track"], problem["scene"]["registry_key"]
    bconfig.write_json(run / "prepared.json", {
        "asset_bundle_root": str(bundle), "split": problem.get("split"),
        "source": {"package": str(package_root), "problem_id": problem_id}})
    bconfig.write_json(run / "tracks" / track / "collection.json", {"benchmark": benchmark})
    candidate = run / "candidates" / track / scene / problem["source_candidate"]
    (candidate / "certificate" / "initial_state").mkdir(parents=True)
    bconfig.write_json(candidate / "candidate.json", {
        "key": problem["source_candidate"], "track": track, "scene": scene, "seed": problem["seed"],
        "status": "proposed", "source": {"package": str(package_root), "problem_id": problem_id}})
    cert = bconfig.read_json(problem_dir / "certificate" / "certify.json")
    legacy = _legacy_packaged_dataset(problem_dir, cert, (problem_dir / problem["dataset"]["root"]).resolve())
    if legacy is not None:
        cert = {**cert, "release_paths": {**(cert.get("release_paths") or {}), "packaged_dataset": legacy}}
    bconfig.write_json(candidate / "certify.json", cert)
    for name in CERTIFICATE_FILES:
        if (problem_dir / "certificate" / name).is_file():
            shutil.copy2(problem_dir / "certificate" / name, candidate / "certificate" / name)
    for name in INITIAL_STATE_FILES:
        shutil.copy2(problem_dir / name, candidate / "certificate" / "initial_state" / name)
    dataset = (problem_dir / problem["dataset"]["root"]).resolve()
    os.symlink(dataset, candidate / "dataset")
    variant = _packaged_variant(dataset)
    if variant is not None:
        shutil.copy2(package_root / "evaluation_package.json", run / "evaluation_package.json")
        shutil.copytree((package_root / variant).parent, (run / variant).parent)
    return candidate


def _legacy_packaged_dataset(problem_dir: Path, cert: dict[str, Any], dataset: Path) -> dict[str, Any] | None:
    """For a package without ``packaged_dataset``: the stored task info with the packaged dataset's uuid."""
    from long_horizon_vla.benchmark.certify import _digest_json, stable_task_info, with_packaged_dataset

    if (cert.get("release_paths") or {}).get("packaged_dataset"):
        return None
    stored = bconfig.read_json(problem_dir / "initial_context.json").get("task_info")
    packaged = bconfig.read_json(dataset / "extras" / "episode_000000" / "ep_meta.json").get("episode_uuid")
    if stored is None or packaged is None or stored.get("dataset_episode_uuid") in (None, packaged):
        return None
    record = {"uuid": {"stored": stored["dataset_episode_uuid"], "packaged": packaged},
              "certified_stable_sha256": {**cert, **(cert.get("release_paths") or {})}.get(
                  "initial_task_info_stable_sha256"),
              "legacy_uuid_substitution": True}
    record["packaged_stable_sha256"] = _digest_json(stable_task_info(with_packaged_dataset(stored, record)))
    return record


def _packaged_variant(dataset: Path) -> str | None:
    """The package path of the cleanup manifest the packaged dataset names, if any."""
    meta = Path(dataset) / "extras" / "episode_000000" / "ep_meta.json"
    if not meta.is_file():
        return None
    return (json.loads(meta.read_text(encoding="utf-8")).get("evaluation_scene_cleanup") or {}).get("package_path")


def package_digests(package_root: Path, problem_id: str) -> dict[str, str]:
    """sha256 of every package file a replay of the problem reads: its problem and dataset
    directories and its packaged cleanup variant."""
    package_root = Path(package_root).resolve()
    problem_dir = package_root / "problems" / problem_id
    dataset = (problem_dir / bconfig.read_json(problem_dir / "problem.json")["dataset"]["root"]).resolve()
    roots = [problem_dir, dataset]
    variant = _packaged_variant(dataset)
    if variant is not None:
        roots.append((package_root / variant).parent)
    return {path.relative_to(package_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for root in roots for path in sorted(root.rglob("*")) if path.is_file()}


def cleanup_outside_package(candidate: Path) -> str | None:
    """The cleanup manifest the rendered dataset records, when the problem has a variant."""
    render = bconfig.read_json(candidate / "render.json") if (candidate / "render.json").is_file() else {}
    if not render.get("dataset"):
        return None
    meta = candidate / render["dataset"] / "extras" / "episode_000000" / "ep_meta.json"
    if not meta.is_file():
        return None
    data = json.loads(meta.read_text(encoding="utf-8"))
    if (data.get("evaluation_scene_cleanup") or {}).get("package_path"):
        return None
    cleanup = (data.get("episode_init") or {}).get("scene_cleanup") or {}
    return cleanup.get("manifest_path") if cleanup.get("variant_id") else None


def compare(package_root: Path, problem_id: str, candidate: Path, *, label: str) -> dict[str, Any]:
    """The view's verify and render against what the package records for the problem."""
    problem_dir = Path(package_root) / "problems" / problem_id
    problem = bconfig.read_json(problem_dir / "problem.json")
    verify_path = candidate / f"verify_{label}.json"
    verify = bconfig.read_json(verify_path) if verify_path.is_file() else None
    recorded_path = problem_dir / "certificate" / "verify_fresh.json"
    if not recorded_path.is_file():
        recorded_path = next(iter(sorted((problem_dir / "certificate").glob("verify_*.json"))), None)
    if recorded_path is None:
        # Without the package's own verify there is nothing to compare: a failed row, not a stopped batch.
        return {"problem_id": problem_id, "split": problem.get("split"), "track": problem["track"],
                "passed": False, "reason": "the package records no verify for the problem"}
    recorded = bconfig.read_json(recorded_path)
    render = bconfig.read_json(candidate / "render.json") if (candidate / "render.json").is_file() else None
    packaged_render = problem["certificate"].get("render")
    packaged = (bconfig.read_json(candidate / "certify.json").get("release_paths") or {}).get("packaged_dataset") or {}
    row: dict[str, Any] = {
        "problem_id": problem_id, "split": problem.get("split"), "track": problem["track"],
        "compared_with": recorded_path.name,
        "legacy_uuid_substitution": bool(packaged.get("legacy_uuid_substitution")),
        "verify_full": field(verify, "replay.steps") is not None,
        "verify_passed": bool(verify and verify.get("passed")),
        "verify_differs": {f: [field(verify, f), field(recorded, f)] for f in VERIFY_FIELDS
                           if field(verify, f) != field(recorded, f)},
        "verify_reason": (verify or {}).get("reason"),
        "replay_diagnostics": {key: (verify or {}).get(key) for key in
                               ("task_info_diff_paths", "replay", "exact_state_replay")},
        "render_passed": bool(render and render.get("passed")),
        "render_reason": (render or {}).get("reason"),
        "cleanup_outside_package": cleanup_outside_package(candidate),
        "render_env": (bconfig.read_json(candidate / "replay_render_env.json")
                       if (candidate / "replay_render_env.json").is_file() else None),
    }
    if render is not None and packaged_render is not None:
        row["render_differs"] = {k: [field(render, f), packaged_render.get(k)] for k, f in RENDER_FIELDS.items()
                                 if field(render, f) != packaged_render.get(k)}
    else:
        row["render_differs"] = None if render is not None else {"render": [None, packaged_render]}
    # The packaged preview is the head camera's first frame of the packaged render.
    frames = [candidate / render["attempt"] / "head_first_frame.png" if render else None,
              problem_dir / "preview" / "head_first_frame.png"]
    digests = [hashlib.sha256(f.read_bytes()).hexdigest() if f is not None and f.is_file() else None
               for f in frames]
    row["head_first_frame_sha256"] = {"replay": digests[0], "package": digests[1]}
    row["head_first_frame_identical"] = None if digests[1] is None else digests[0] == digests[1]
    # RTX sampling varies between runs. Report the frame difference for inspection.
    row["head_first_frame_diff"] = frame_diff(*frames) if all(f is not None and f.is_file() for f in frames) else None
    row["passed"] = bool(row["verify_full"] and row["verify_passed"] and not row["verify_differs"]
                         and row["render_passed"] and not row["render_differs"])
    return row


def frame_diff(a: Path, b: Path) -> dict[str, Any]:
    """Per-pixel absolute difference of two images: max, mean and the fraction of pixels above 8."""
    import cv2
    import numpy as np

    x, y = (cv2.imread(str(p), cv2.IMREAD_COLOR) for p in (a, b))
    if x is None or y is None or x.shape != y.shape:
        return {"comparable": False, "shapes": [None if x is None else list(x.shape), None if y is None else list(y.shape)]}
    d = np.abs(x.astype(np.int16) - y.astype(np.int16))
    return {"comparable": True, "max": int(d.max()), "mean": round(float(d.mean()), 4),
            "fraction_above_8": round(float((d.max(axis=2) > 8).mean()), 6)}


def check_binding(package_root: Path, problem_id: str, bundle: Path) -> dict[str, Any]:
    problem = bconfig.read_json(Path(package_root) / "problems" / problem_id / "problem.json")
    return binding_mod.check(problem["asset_binding"], Path(bundle))
