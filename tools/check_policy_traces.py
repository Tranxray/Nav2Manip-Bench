#!/usr/bin/env python3
"""Check recorded paths, timing and SPL under the 20 Hz benchmark protocol.

The check uses the task package as a reference and reads success and
violation verdicts from the results. It cannot infer them from qpos and
qvel alone.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nav2manip_score import cli, instructions, protocol, records

PHYSICS_DT = 0.0005
POLICY_TICKS = 100
EXPERT_TICKS = 50
BASE = {"base_x_joint": 0, "base_y_joint": 1, "base_yaw_joint": 2}
# A single clock, accumulated one binary64 tick at a time as in MuJoCo.
CLOCK = np.zeros(1 + int(max(protocol.TIME_LIMITS_S.values()) / PHYSICS_DT))
CLOCK[1:] = PHYSICS_DT
np.cumsum(CLOCK, out=CLOCK)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, field):
    if isinstance(expected, bool):
        ok = actual is expected
    elif isinstance(expected, int):
        ok = type(actual) is int and actual == expected
    elif isinstance(expected, float):
        ok = type(actual) in (float, int) and actual == expected
    else:
        ok = actual == expected
    require(ok, f"{field}: expected {expected!r}, got {actual!r}")


def close(actual, expected, tolerance, field):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and abs(actual - expected) <= tolerance,
            f"{field}: expected {expected!r} within {tolerance}, got {actual!r}")


def _trace(raw, ticks, nv):
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        equal(sorted(data.files), ["qpos", "qvel", "time"], "trace arrays")
        q, v, times = data["qpos"], data["qvel"], data["time"]
    for name, a in (("qpos", q), ("qvel", v), ("time", times)):
        require(a.dtype == np.float64 and np.isfinite(a).all(), f"Invalid {name} or dtype")
    require(q.ndim == v.ndim == 2 and len(q) and len(q) == len(v)
            and times.shape == (len(q),), "Inconsistent trace shapes")
    # 36 scalar robot joints followed by zero or more free objects.
    equal(v.shape[1], nv, "Packaged model velocity dimension")
    free = q.shape[1] - nv
    require(free >= 0 and v.shape[1] == 36 + 6 * free, "Unexpected G1 state dimensions")
    last = ticks * (len(q) - 1)
    if last < len(CLOCK):
        expected = CLOCK[:last + 1:ticks]
    else:
        # Expert duration is independent of the fixed policy time budget.
        require(ticks == EXPERT_TICKS, "Policy exceeded the maximum time limit")
        clock = np.full(last + 1, PHYSICS_DT)
        clock[0] = 0.
        expected = np.cumsum(clock)[::ticks]
    wrong = np.flatnonzero(times != expected)
    if len(wrong):
        i = int(wrong[0])
        raise ValueError(f"time[{i}]: expected {expected[i]}, got {times[i]}")
    return q, v, times


def measured_xy(qpos, qvel):
    """Recover the measured base positions for SPL and Reach.

    S0 has just been forwarded. Each subsequent observation reads base_link
    xpos left by the final mj_step, before the implicitfast integration that
    produced the saved qpos. The planar slides use world XY axes. Undo one
    tick with the saved post-step velocity, including in the cylinder phase.
    Policy commands do not enable the expert's ghost_substep_joint_lock.
    """
    xy = qpos[:, :2].copy()
    delta = PHYSICS_DT * qvel[1:, :2]
    xy[1:] -= delta
    return xy


def measured_path(qpos, qvel):
    xy = measured_xy(qpos, qvel)
    # Accumulate the individual norms in time order like AuxiliaryMetrics.
    distance = 0.
    for segment in np.linalg.norm(np.diff(xy, axis=0), axis=1):
        distance += float(segment)
    # Each inverted addition can lose an ulp of position. Both endpoints
    # contribute to every segment. Include rounding in the ordered sum.
    eps = np.finfo(float).eps
    tolerance = float(4 * np.spacing(np.abs(xy)).sum()
                      + 2 * len(xy) * eps * max(distance, 1.))
    require(math.isfinite(distance) and math.isfinite(tolerance), "Invalid measured path")
    return distance, tolerance


def _length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def _start(q, v, times, initial, *, old_heading=None):
    values = np.concatenate(([times[0]], q[0], v[0]))
    expected = initial[:len(values)].copy()
    require(expected.shape == values.shape, "Incomplete integration state")
    if old_heading is not None:
        equal(float(expected[3]), old_heading["new_yaw"], "heading_variant.new_yaw")
        expected[3] = old_heading["old_yaw"]
    wrong = np.flatnonzero(values != expected)
    if len(wrong):
        i = int(wrong[0])
        raise ValueError(f"S0[{i}]: expected {expected[i]}, got {values[i]}")


def reference(problem, initial, nv, read):
    """Recompute the reference using only the certificate's navigation evidence."""
    summary = problem["certificate"]
    length = protocol.evaluation_reference(problem)
    if length is not None:
        return {"kind": "evaluation_only", "reference_path_m": length}
    cert = json.loads(read("certificate/certify.json"))
    path = cert["base_path"]
    sampled = np.asarray(path["x_y_yaw"], dtype=float)
    require(sampled.ndim == 2 and sampled.shape[1] == 3 and np.isfinite(sampled).all(),
            "Invalid certificate base_path")
    if summary.get("certification_type") == "feasibility" and summary.get("expert_certificate") is False:
        equal(cert["status"], "reference_only", "feasibility status")
        witness = json.loads(read("certificate/feasibility.json"))["witness"]["navigation"]
        xy = np.asarray(witness["path_xy"], dtype=float)
        require(path["final"] is None and np.array_equal(sampled[:, :2], xy),
                "Reference path differs from the navigation witness")
        length = _length(xy)
        for item, key in ((witness, "path_length_m"), (cert, "reference_path_m")):
            close(item[key], length, 1e-12, key)
        return {"kind": "feasibility", "reference_path_m": length}

    equal(cert["status"], "certified", "certificate status")
    equal(cert["trace_base_qpos_adr"], BASE, "certificate base joints")
    equal(path["stride"], 4, "certificate sampling stride")
    raw = read("certificate/trace.npz")
    digest = sha256(raw).hexdigest()
    equal(cert["trace_sha256"], digest, "expert trace_sha256")
    q, v, times = _trace(raw, EXPERT_TICKS, nv)
    steps = len(times) - 1
    duration = steps * (EXPERT_TICKS * PHYSICS_DT)
    for item in (summary, cert):
        equal(item["steps"], steps, "expert steps")
        equal(item["duration_s"], duration, "expert duration_s")
    equal(summary["control_hz"], 40., "expert control_hz")

    heading = None
    if cert["initial_state_sha256"] != summary["initial_state_sha256"]:
        heading = problem.get("heading_variant") or {}
        require(heading.get("version") == "heading_variant_v1" and heading.get("delta_deg")
                and heading.get("old_initial_state_sha256") == cert["initial_state_sha256"],
                "Unexplained expert initial state mismatch")
    _start(q, v, times, initial, old_heading=heading)
    require(np.array_equal(q[::4, :3], sampled) and np.array_equal(q[-1, :3], path["final"]),
            "Certificate base_path differs from expert trace")
    # The last point is appended even if the stride already included it.
    xy = np.concatenate((q[::4, :2], q[-1:, :2]))
    return {"kind": "old_heading" if heading else "expert",
            "reference_path_m": _length(xy), "expert_trace_sha256": digest,
            "expert_steps": steps, "expert_duration_s": duration,
            "expert_physics_duration_s": float(times[-1])}


def check_policy(row, raw, initial, nv, ref, *, target_xy=None):
    """Verify a completed episode. A command rejected at handoff has no physics step."""
    digest = sha256(raw).hexdigest()
    equal(row["trace_sha256"], digest, "policy trace_sha256")
    equal(row["status"], "completed", "status")
    equal(row["evaluation_protocol"], protocol.EVALUATION_PROTOCOL, "evaluation_protocol")
    spec = row["protocol"]
    protocol.check_v5_rules(spec, row.get("problem_id", "episode"))
    dt = POLICY_TICKS * PHYSICS_DT
    limit = protocol.TIME_LIMITS_S[row["track"]]
    budget = int(limit / dt)
    equal(row["time_limit_s"], limit, "time_limit_s")
    for key, expected in (("control_dt", dt), ("physics_steps_per_action", POLICY_TICKS),
                          ("max_steps", budget), ("time_limit_s", limit), ("judgement_hz", 1 / dt)):
        equal(spec[key], expected, f"protocol.{key}")
    q, v, times = _trace(raw, POLICY_TICKS, nv)
    _start(q, v, times, initial)
    steps = len(q) - 1
    require(steps <= budget, "Policy exceeded the track time limit")
    equal(row["steps"], steps, "steps")
    overlap = row["failure_reason"] == "cylinder_switch_overlap"
    equal(row["policy_stats"]["steps"], steps + int(overlap), "policy_stats.steps")
    timeout = row["failure_reason"] == "time_limit"
    equal(row["time_limit_reached"], timeout, "time_limit_reached")
    if timeout:
        require(steps == budget and row["truncated"] is True, "Invalid timeout")
    if timeout or overlap:
        equal(row["task_success"], False, "task_success at timeout or handoff rejection")
    equal(row["duration_s"], steps * dt, "duration_s")
    equal(row["physics_duration_s"], float(times[-1]), "physics_duration_s")
    equal(row["benchmark_metrics"]["version"], protocol.BENCHMARK_METRICS_VERSION, "metrics version")
    done = row["task_success"]
    violated = row["violations"]["violated"]
    require(type(done) is type(violated) is bool, "Invalid task or violation flag")
    equal(row["pass"], done and not violated, "pass")
    completion = row["benchmark_metrics"]["completion"]
    for key, expected in (("task_success", done), ("steps", steps if done else None),
                          ("time_s", steps * dt if done else None),
                          ("physics_time_s", float(times[-1]) if done else None)):
        equal(completion[key], expected, f"completion.{key}")

    if target_xy is not None:
        records.check_reach_samples(row, measured_xy(q, v), target_xy)
    length, tolerance = measured_path(q, v)
    reference_m = ref["reference_path_m"]
    require(math.isfinite(reference_m) and reference_m > 0, "Invalid reference length")
    stats = row["benchmark_metrics"]["spl"]
    equal(stats["reference"], "certificate_base_path", "spl.reference")
    equal(stats["success"], done, "spl.success")
    equal(stats["reference_path_m"], reference_m, "reference_path_m")
    close(stats["path_length_m"], length, tolerance, "path_length_m")
    require(stats["path_length_m"] >= 0., "Negative path_length_m")
    recorded_reference = stats["reference_path_m"]
    expected = float(done) * recorded_reference / max(recorded_reference, stats["path_length_m"])
    equal(stats["spl"], expected, "recorded SPL")
    ratio = reference_m / max(reference_m, length)
    close(stats["spl"], done * ratio, tolerance / reference_m, "trace SPL")
    return {**ref, "trace_sha256": digest, "steps": steps, "duration_s": steps * dt,
            "physics_duration_s": float(times[-1]), "path_length_m": length,
            "path_error_m": length - stats["path_length_m"],
            "qpos_path_error_m": _length(q[:, :2]) - stats["path_length_m"],
            "reference_error_m": reference_m - recorded_reference, "task_success": done,
            "pass": row["pass"], "completion_spl": done * ratio,
            "paper_spl": row["pass"] * ratio, "spl_error": done * ratio - stats["spl"]}


def _policy_file(path, row, artifacts_root):
    trace = path.with_name("trace.npz")
    if not trace.exists() and artifacts_root is not None:
        # Aggregated reports may point at the original worker. Never open
        # arbitrary result-supplied paths without a user-provided boundary.
        trace = (artifacts_root / row["artifacts_dir"] / "trace.npz").resolve()
        require(trace.is_relative_to(artifacts_root) and trace.parent.name == row["problem_id"],
                "Trace outside the allowed artifacts directory or wrong problem")
    return trace.read_bytes()


def _checked_bytes(root, checksums, key):
    raw = (root / key).read_bytes()
    equal(sha256(raw).hexdigest(), checksums[key], f"Package checksum {key}")
    return raw


def check_case(pid, case, path, artifacts_root=None):
    root, split, track, checksums, prompts = case

    def read(name):
        return _checked_bytes(root, checksums, f"problems/{pid}/{name}")

    require(path is not None, "Missing result.json")
    row = json.loads(path.read_bytes())
    problem = json.loads(read("problem.json"))
    for key, value in (("split", split), ("track", track), ("problem_id", pid)):
        equal(problem[key], value, key)
    prompt = prompts.resolve(root, pid)
    cli.validate_result(row, pid, split, track, prompt)
    source_version = row["instruction_source"]["version"]
    require(isinstance(source_version, str) and source_version, "Invalid instruction version")
    with np.load(BytesIO(read("initial_state.npz")), allow_pickle=False) as archive:
        nv, = archive["model__dof_damping"].shape
        initial = archive["integration_state"]
    require(initial.ndim == 1 and initial.dtype == np.float64 and np.isfinite(initial).all(),
            "Invalid initial state")
    equal(sha256(initial.tobytes()).hexdigest(), problem["certificate"]["initial_state_sha256"],
          "Initial state SHA-256")
    ref = reference(problem, initial, nv, read)
    target_xy = None
    if ref["kind"] == "evaluation_only" or f"problems/{pid}/initial_context.json" in checksums:
        state = json.loads(read("initial_context.json"))["named_state"]
        target_xy = state["free_bodies"][problem["target"]["prim_path"]][:2]
    report = check_policy(row, _policy_file(path, row, artifacts_root), initial, nv, ref, target_xy=target_xy)
    return {"split": split, "track": track, "instruction_version": source_version,
            "policy_identity": row.get("policy_identity", {}),
            "policy_metadata_sha256": row["policy_metadata_sha256"], **report}


def cases(packages, style):
    manifests = instructions.PaperManifests()
    result = {}
    splits = set()
    for root in packages:
        checksums = {}
        for line in (root / "checksums.jsonl").read_bytes().splitlines():
            rec = json.loads(line)
            require(rec["path"] not in checksums, "Duplicate package checksum")
            checksums[rec["path"]] = rec["sha256"]
        info = json.loads(_checked_bytes(root, checksums, "benchmark.json"))
        split = info["split"]
        require(split in ("seen", "unseen")
                and split not in splits, f"Invalid or duplicate release split in {root}")
        splits.add(split)
        prompts = manifests.load(root, style)
        for track in protocol.TIME_LIMITS_S:
            manifest = json.loads(_checked_bytes(root, checksums, f"tracks/{track}/manifest.json"))
            equal(manifest["track"], track, "track")
            equal(len(manifest["problems"]), 400, f"{split}/{track} problem count")
            for problem in manifest["problems"]:
                pid = problem["problem_id"]
                require(pid and pid not in result and Path(pid).name == pid and pid != "..",
                        f"Invalid or duplicate problem {pid!r}")
                result[pid] = (root, split, track, checksums, prompts)
    return result


def run(args):
    tasks = cases(args.packages, args.instructions)
    ids = sorted(args.problems or tasks)
    require(len(ids) == len(set(ids)) and set(ids) <= tasks.keys(), "Duplicate or unknown problem ID")
    files = {}
    for directory in args.results:
        for folder in (directory / "problems").iterdir():
            if not (folder / "result.json").is_file():
                continue
            pid = folder.name
            require(pid in tasks and pid not in files, f"Unknown or duplicate result for {pid}")
            files[pid] = folder / "result.json"
    allowed = args.artifacts_root.resolve(strict=True) if args.artifacts_root else None

    def check(pid):
        try:
            return check_case(pid, tasks[pid], files.get(pid), allowed)
        except (ValueError, TypeError, OSError, KeyError, IndexError, OverflowError,
                EOFError, BadZipFile, AttributeError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = dict(zip(ids, pool.map(check, ids), strict=True))
    valid = [r for r in rows.values() if "error" not in r]
    summary = {
        "instructions": args.instructions, "expected": len(ids), "checked": len(valid),
        "errors": len(rows) - len(valid),
        "reference_kinds": dict(Counter(r["kind"] for r in valid)),
        "instruction_versions": dict(Counter(r["instruction_version"] for r in valid)),
        "max_abs": {k: max((abs(r[k]) for r in valid), default=None) for k in
                    ("path_error_m", "qpos_path_error_m", "reference_error_m", "spl_error")},
    }
    # Never publish a partial score when a requested episode failed verification.
    if not summary["errors"]:
        cli.check_policy(valid)
        summary.update(passed=sum(r["pass"] for r in valid),
                       completed=sum(r["task_success"] for r in valid),
                       paper_spl=math.fsum(r["paper_spl"] for r in valid) / len(valid))
    return {"summary": summary, "problems": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", nargs="+", type=Path, required=True)
    parser.add_argument("--results", nargs="+", type=Path, required=True,
                        help="Output directories containing problems/<id>/result.json and trace.npz")
    parser.add_argument("--instructions", required=True, choices=tuple(instructions.PAPER_RELEASES))
    parser.add_argument("--problems", nargs="+", help="Only check the listed IDs")
    parser.add_argument("--artifacts-root", type=Path,
                        help="Allow missing local traces to be read from artifacts_dir beneath this root")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Write the full JSON report here instead of stdout")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        report = run(args)
    except records.INPUT_ERRORS as exc:
        parser.error(str(exc))
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(content, encoding="utf-8")
        print(json.dumps(report["summary"]))
        for pid, item in report["problems"].items():
            if "error" in item:
                print(f"{pid}: {item['error']}", file=sys.stderr)
    else:
        print(content, end="")
    return int(bool(report["summary"]["errors"]))


if __name__ == "__main__":
    sys.exit(main())
