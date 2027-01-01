"""Verify a released certificate in a fresh evaluator process.

``verify`` repeats the restore in another fresh process, checks the initial
integration state, model arrays, task context and RNG bit for bit, re-executes
the certificate and compares every step. It also restores with a different
evaluator seed (the evaluator passes ``--seed + ordinal``) to show the initial
state does not depend on it.

Call ``run`` before importing any task module (``evalworld.bind``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark import binding as binding_mod
from long_horizon_vla.benchmark import config as bconfig
from long_horizon_vla.benchmark import evalworld
from long_horizon_vla.benchmark import state_io

VERIFY_VERSION = "benchmark_verify_v4"
_VOLATILE_KEY = re.compile(r"(timing|elapsed_s$|elapsed_seconds$|wall_s$|_wall$)")


def stable_task_info(value: Any, path: str = "", dropped: list[str] | None = None) -> Any:
    """task_info without wall-clock timing fields (the only per-process values)."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if _VOLATILE_KEY.search(str(key)):
                if dropped is not None:
                    dropped.append(f"{path}.{key}")
                continue
            out[key] = stable_task_info(item, f"{path}.{key}", dropped)
        return out
    if isinstance(value, list):
        return [stable_task_info(item, f"{path}[{i}]", dropped) for i, item in enumerate(value)]
    return value


def json_diff_paths(a: Any, b: Any, limit: int = 50) -> list[str]:
    """Paths where two JSON values differ (diagnostic, at most ``limit``)."""
    out: list[str] = []

    def walk(x, y, p):
        if len(out) >= limit:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y), key=str):
                walk(x.get(key), y.get(key), f"{p}.{key}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
        elif x != y:
            out.append(p)
    walk(a, b, "")
    return out


def _digest_json(value: Any) -> str:
    return hashlib.sha256(bconfig.canonical_bytes(state_io.json_safe(value))).hexdigest()


def _initial_record(world: evalworld.EvalWorld) -> dict[str, Any]:
    from long_horizon_vla.benchmark import runtime as rt

    state = evalworld.integration_state(world.env)
    model_state = evalworld.model_state(world.env)
    # Copies taken at S0: execution mutates task_info and the task RNG.
    task_info = state_io.json_safe(world.task.task_info)
    task_rng = state_io.json_safe(world.task._rng.bit_generator.state)
    return {"state": state, "model_state": model_state,
            "state_sha256": rt.sha256_array(state),
            "model_state_sha256": {k: rt.sha256_array(v) for k, v in model_state.items()},
            "task_info": task_info, "task_rng": task_rng,
            "task_info_sha256": _digest_json(task_info),
            "task_info_stable_sha256": _digest_json(stable_task_info(task_info)),
            "task_rng_sha256": _digest_json(task_rng),
            "named": rt.named_state(world.env)}


def _same_initial(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    keys = ("state_sha256", "model_state_sha256", "task_info_stable_sha256", "task_rng_sha256")
    mismatched = [k for k in keys if a[k] != b[k]]
    diff = (float(np.max(np.abs(a["state"] - b["state"])))
            if a["state"].shape == b["state"].shape else None)
    return {"identical": not mismatched, "mismatched": mismatched, "max_state_abs_diff": diff}


def _steps_limit(bench: dict[str, Any], command_count: int, control_dt: float) -> int:
    return int(max(command_count, math.ceil(float(bench["time_limit"]["min_seconds"]) / control_dt))) + 1


def _world(candidate: Path, run_dir: Path, *, mode: str, seed: int, max_steps: int):
    cfg = bconfig.read_json(run_dir / "prepared.json")
    record = bconfig.read_json(candidate / "candidate.json")
    collection = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")
    external_root = collection.get("n3_external_assets_root")
    runtime = run_dir / "eval_runtime" / candidate.name / f"{mode}-{uuid.uuid4().hex[:12]}"
    binding = evalworld.bind(candidate / "dataset", bundle=Path(cfg["asset_bundle_root"]),
                             runtime=runtime, scene=record["scene"], split=cfg.get("split"),
                             external_n3_assets_root=(Path(external_root) if external_root else None))
    world = evalworld.build(binding, candidate / "dataset", seed=seed, max_steps=max_steps)
    return world, binding


def compare_traces(reference: dict[str, np.ndarray], replay: evalworld.Execution,
                   tolerance: float) -> dict[str, Any]:
    n = min(len(reference["qpos"]), len(replay.trace_qpos))
    same_shape = reference["qpos"].shape[1:] == replay.trace_qpos.shape[1:]
    if not n or not same_shape:
        return {"ok": False, "reason": "shape_mismatch"}
    dq = np.abs(reference["qpos"][:n] - replay.trace_qpos[:n])
    dv = np.abs(reference["qvel"][:n] - replay.trace_qvel[:n])
    dt = np.abs(reference["time"][:n] - replay.trace_time[:n])
    per_step = dq.max(axis=1)
    nonzero = np.flatnonzero(per_step > 0)
    same_length = len(reference["qpos"]) == len(replay.trace_qpos)
    return {"ok": bool(same_length and dq.max() <= tolerance), "compared_states": int(n),
            "same_length": same_length, "bitwise_identical": bool(
                same_length and dq.max() == 0 and dv.max() == 0 and dt.max() == 0),
            "max_qpos_abs_diff": float(dq.max()), "max_qvel_abs_diff": float(dv.max()),
            "max_time_abs_diff": float(dt.max()), "tolerance": tolerance,
            "first_divergent_step": int(nonzero[0]) if len(nonzero) else None}


def rest_arguments(bench: dict[str, Any]) -> dict[str, Any]:
    """``evalworld.execute`` arguments that run a certificate to rest."""
    tail = bench.get("rest_tail")
    if not tail:
        return {}
    return {"through_rest": True, "max_target_slip_m": float(tail["max_target_slip_m"])}


# The task-info fields a restore takes from the dataset it restores from. A
# package ships the rendered dataset, whose episode differs from the one the
# certificate restored; nothing else may differ.
PACKAGED_DATASET_FIELDS = ("dataset_episode_uuid",)


def with_packaged_dataset(stored_info: dict[str, Any], packaged: dict[str, Any] | None) -> dict[str, Any]:
    """The stored task info as a restore from the packaged dataset yields it."""
    if not packaged:
        return stored_info
    return {**stored_info, **{key: packaged["uuid"]["packaged"] for key in PACKAGED_DATASET_FIELDS
                              if key in stored_info}}


def packaged_dataset_record(stored_info: dict[str, Any], restored_info: dict[str, Any],
                            certified_stable_sha256: str | None) -> dict[str, Any]:
    """certify.json ``release_paths.packaged_dataset`` from a restore of the packaged dataset.

    Raises unless the restored task info equals the stored one up to timing and
    PACKAGED_DATASET_FIELDS."""
    stored, restored = stable_task_info(stored_info), stable_task_info(restored_info)
    allowed = {f".{key}" for key in PACKAGED_DATASET_FIELDS}
    outside = [path for path in json_diff_paths(stored, restored) if path not in allowed]
    if outside:
        raise ValueError(f"the restored task info differs from the stored one outside {sorted(allowed)}: {outside[:5]}")
    record = {"uuid": {"stored": stored_info.get("dataset_episode_uuid"),
                       "packaged": restored_info.get("dataset_episode_uuid")},
              "certified_stable_sha256": certified_stable_sha256,
              "packaged_stable_sha256": _digest_json(restored)}
    assert _digest_json(stable_task_info(with_packaged_dataset(stored_info, record))) == record["packaged_stable_sha256"]
    return record


def initial_checks(initial: dict[str, Any], *, stored_state: np.ndarray, stored_model: dict[str, np.ndarray],
                   stored_info: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    """The evaluator-restored initial state against the certificate's, item by item.

    Check the integration state, mutable model arrays,
    task context and task RNG; any mismatch rejects the problem.
    """
    dropped: list[str] = []
    stable_task_info(initial["task_info"], dropped=dropped)
    # A packaged certificate's task info names placeholder roots (benchmark/portable.py),
    # and its dataset is the packaged one (packaged_dataset_record).
    hashes = {**cert, **(cert.get("release_paths") or {})}
    packaged = hashes.get("packaged_dataset")
    expected = packaged["packaged_stable_sha256"] if packaged else hashes.get("initial_task_info_stable_sha256")
    stored_info = with_packaged_dataset(stored_info, packaged)
    result = {
        "initial_state_bitwise": bool(initial["state"].shape == stored_state.shape
                                      and np.array_equal(initial["state"], stored_state)),
        "initial_state_sha256_match": initial["state_sha256"] == cert["initial_state_sha256"],
        "model_state_match": set(stored_model) <= set(initial["model_state"]) and all(
            np.array_equal(initial["model_state"][k], v) for k, v in stored_model.items()),
        "task_info_raw_match": initial["task_info_sha256"] == hashes["initial_task_info_sha256"],
        "task_info_match": (
            initial["task_info_stable_sha256"] == expected
            and initial["task_info_stable_sha256"] == _digest_json(stable_task_info(stored_info))),
        "task_info_excluded_timing_paths": dropped,
        "task_info_diff_paths": json_diff_paths(stored_info, initial["task_info"]),
        "task_rng_match": initial["task_rng_sha256"] == cert["initial_task_rng_sha256"],
    }
    result["initial_ok"] = bool(result["initial_state_bitwise"] and result["model_state_match"]
                                and result["task_info_match"] and result["task_rng_match"])
    return result


def verify(project: Path, run_dir: Path, candidate: Path, *, label: str, replay: bool = True) -> dict[str, Any]:
    """Fresh-process verify. ``replay=False``
    restores the initial state the evaluator's way and compares it only; the
    full verify also replays the certificate (architecture validation, spot checks)."""
    from long_horizon_vla.benchmark import runtime as rt

    record = bconfig.read_json(candidate / "candidate.json")
    cert = bconfig.read_json(candidate / "certify.json")
    if cert.get("status") != "certified":
        raise ValueError(f"{candidate.name} is not certified")
    bench = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")["benchmark"]
    directory = candidate / "certificate"
    commands = state_io.load_commands(directory)
    stored_state, stored_model, _, _ = state_io.load_state(directory / "initial_state")
    reference = state_io.load_trace(directory / "trace.npz") if replay else None
    tolerance = float(bench["certificate"]["replay_joint_tolerance"])
    limit = _steps_limit(bench, len(commands), 0.025)
    world, _ = _world(candidate, run_dir, mode=label, seed=record["seed"], max_steps=limit)
    result: dict[str, Any] = {"key": record["key"], "label": label, "verify_version": VERIFY_VERSION,
                              "mode": "full" if replay else "restore"}
    # Evaluator restore with a different evaluator seed first.
    evalworld.restore(world, seed=record["seed"] + 1)
    other_seed = _initial_record(world)
    evalworld.restore(world, seed=record["seed"])
    initial = _initial_record(world)
    stored_info = bconfig.read_json(directory / "initial_state" / "initial_context.json")["task_info"]
    result.update(initial_checks(initial, stored_state=stored_state, stored_model=stored_model,
                                 stored_info=stored_info, cert=cert))
    result["other_eval_seed"] = _same_initial(initial, other_seed)
    if not replay:
        result["passed"] = result["initial_ok"]
        bconfig.write_json(candidate / f"verify_{label}.json", result)
        return result
    execution = evalworld.execute(world, commands, violation_thresholds=bench["violations"],
                                  cylinder_rules=evalworld.cylinder_rules(bench))
    result["replay"] = compare_traces(reference, execution, tolerance)
    result["replay"].update(success=execution.success, violated=execution.violations["violated"],
                            steps=execution.steps)
    # Exact path: install the stored integration state over the restored world.
    evalworld.restore(world, seed=record["seed"])
    rt.apply_integration_state(world.env, stored_state, stored_model)
    exact = evalworld.execute(world, commands, violation_thresholds=bench["violations"],
                              cylinder_rules=evalworld.cylinder_rules(bench))
    result["exact_state_replay"] = compare_traces(reference, exact, tolerance) | {
        "success": exact.success}
    result["passed"] = bool(
        result["initial_ok"] and result["replay"]["ok"] and execution.success
        and not execution.violations["violated"])
    bconfig.write_json(candidate / f"verify_{label}.json", result)
    return result


def _geometry_value(info, key):
    for part in key.split("."):
        info = info[part]
    return info


def _evaluation_geometry(stored, restored):
    """Tolerate roundoff only in derived geometry, never in the simulated state."""
    adjusted = dict(stored)
    errors = {}

    def reconcile(left, right, out, key, *, prefix="", limits=()):
        if key not in left or key not in right or left[key] == right[key]:
            return
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if (a.dtype != np.float64 or b.dtype != np.float64 or a.shape != b.shape
                or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all()):
            return
        # Absolute floor near zero and a scale term for metre-scale coordinates.
        tolerance = 1e-15 + 8 * np.finfo(float).eps * np.maximum(np.abs(a), np.abs(b))
        if not np.all(np.abs(a - b) <= tolerance):
            return
        for limit in limits:
            # Reaching a margin exactly must also remain distinguishable.
            if not np.array_equal(np.sign(a - limit), np.sign(b - limit)):
                return
        out[key] = right[key]
        errors[prefix + key] = float(np.max(np.abs(a - b)))

    for key in ("active_platform_aabb_min", "active_platform_aabb_max",
                "active_platform_obb_axes_xy", "active_platform_access_dir_xy", "target_support_z"):
        reconcile(stored, restored, adjusted, key)
    left, right = stored.get("self_collision_safety"), restored.get("self_collision_safety")
    if isinstance(left, dict) and isinstance(right, dict):
        safety = adjusted["self_collision_safety"] = dict(left)
        margins = [0.0, *(value for name, value in left.items() if name.endswith("_margin"))]
        for key in ("exact_query_min_distance", "runtime_min_distance"):
            reconcile(left, right, safety, key, prefix="self_collision_safety.", limits=margins)
    return adjusted, errors


def restore_packaged(package_root: Path, problem_id: str, dataset_root: Path, *, bundle: Path,
                     runtime_root: Path, out: Path) -> dict[str, Any]:
    """Fresh-process evaluator restore of one packaged problem, compared bitwise."""
    started = time.monotonic()
    result: dict[str, Any] = {"problem_id": problem_id}
    try:
        problem_dir = Path(package_root) / "problems" / problem_id
        problem = bconfig.read_json(problem_dir / "problem.json")
        # The bound files, not the registry's hash: any copy of the package (binding.py).
        result["asset_binding"] = binding_mod.check(problem["asset_binding"], bundle)
        runtime = Path(runtime_root) / f"{problem_id}-{uuid.uuid4().hex[:12]}"
        binding = evalworld.bind(dataset_root, bundle=bundle, runtime=runtime,
                                 scene=problem["scene"]["registry_key"], split=problem.get("split"),
                                 external_n3_assets_root=(Path(problem["asset_binding"]["external_n3"]["root"])
                                                          if problem["asset_binding"].get("external_n3") else None))
        world = evalworld.build(binding, dataset_root, seed=problem["seed"], max_steps=10)
        evalworld.restore(world, seed=problem["seed"])
        initial = _initial_record(world)
        stored_state, stored_model, _, _ = state_io.load_state(problem_dir)
        result.update(
            initial_state_sha256_match=(initial["state_sha256"]
                                        == problem["certificate"]["initial_state_sha256"]),
            initial_state_bitwise=bool(np.array_equal(initial["state"], stored_state)),
            model_state_match=all(np.array_equal(initial["model_state"][k], v)
                                  for k, v in stored_model.items()),
            cleanup_variant=binding.get("cleanup_variant"),
            packaged_cleanup=bool((evalworld.read_metadata(dataset_root).get("evaluation_scene_cleanup")
                                   or {}).get("package_path")))
        # Keep the raw differences visible even when they are one floating-point step.
        stored_info = bconfig.read_json(problem_dir / "initial_context.json").get("task_info")
        if stored_info is not None:
            result["task_info_diff_paths"] = json_diff_paths(stable_task_info(stored_info),
                                                             stable_task_info(initial["task_info"]))
            if problem["certificate"].get("certification_type") == "evaluation_only":
                certified = None
                original = stored_info
                stored_info, errors = _evaluation_geometry(original, initial["task_info"])
                result["geometry_roundoff_values"] = {
                    key: {"stored": _geometry_value(original, key),
                          "restored": _geometry_value(initial["task_info"], key)}
                    for key in errors
                }
                result["geometry_roundoff_max_abs"] = errors
            else:
                cert = bconfig.read_json(problem_dir / "certificate" / "certify.json")
                certified = {**cert, **(cert.get("release_paths") or {})}.get("initial_task_info_stable_sha256")
            result["packaged_dataset"] = packaged_dataset_record(stored_info, initial["task_info"], certified)
        result["passed"] = bool(result["initial_state_sha256_match"] and result["initial_state_bitwise"]
                                and result["model_state_match"])
    except Exception as exc:
        result.update(passed=False, reason=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc())
    result["wall_s"] = time.monotonic() - started
    bconfig.write_json(out, result)
    print(json.dumps({k: result.get(k) for k in ("problem_id", "passed", "reason", "wall_s")}), flush=True)
    return result


def run(project: Path, run_dir: Path, candidate: Path, *, mode: str, label: str = "fresh",
        replay: bool = True) -> dict[str, Any]:
    if mode != "verify":
        raise ValueError(f"unsupported certificate operation: {mode!r}")
    started = time.monotonic()
    try:
        result = verify(project, run_dir, candidate, label=label, replay=replay)
    except Exception as exc:
        result = {"key": candidate.name, "status": "error", "mode": mode,
                  "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        bconfig.write_json(candidate / f"verify_{label}.json", result)
    result["wall_s"] = time.monotonic() - started
    print(json.dumps({k: result.get(k) for k in ("key", "status", "passed", "reason", "wall_s")}),
          flush=True)
    return result
