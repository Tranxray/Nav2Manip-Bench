"""Score Nav2Manip-Bench or compare two runs by problem ID, without simulation."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nav2manip_score import instructions, protocol, records


def results_index(roots):
    index = {}
    for root in roots:
        paths = list((root / "problems").glob("*/result.json"))
        if not paths:
            raise ValueError(f"No results under {root}")
        for path in paths:
            pid = path.parent.name
            if pid in index:
                raise ValueError(f"Duplicate result for {pid}")
            index[pid] = path
    return index


def certificate_length(package, pid):
    """Match the evaluator's planar samples, including its appended last pose."""
    directory = Path(package) / "problems" / pid
    length = protocol.evaluation_reference(json.loads((directory / "problem.json").read_bytes()))
    if length is not None:
        return length
    path = directory / "certificate" / "certify.json"
    base = json.loads(path.read_bytes())["base_path"]
    poses = list(base["x_y_yaw"])
    if base.get("final") is not None:
        poses.append(base["final"])
    if any(not isinstance(p, list) or len(p) < 2 or
           any(type(x) not in (float, int) or not math.isfinite(x) for x in p[:2]) for p in poses):
        raise ValueError(f"{pid}: invalid certificate path")
    length = math.fsum(math.dist(a[:2], b[:2]) for a, b in zip(poses, poses[1:]))
    if not math.isfinite(length) or length <= 0:
        raise ValueError(f"{pid}: empty certificate path")
    return length


def check_policy(rows):
    if len({(row["policy_metadata_sha256"], records.policy_identity(row)) for row in rows}) != 1:
        raise ValueError("Mixed policy metadata in one run")


def navigation_start(package, pid):
    directory = Path(package) / "problems" / pid
    problem = json.loads((directory / "problem.json").read_bytes())
    if protocol.evaluation_reference(problem) is not None:
        state = json.loads((directory / "initial_context.json").read_bytes())["named_state"]
        target = state["free_bodies"][problem["target"]["prim_path"]][:2]
        base = [state["joints"][f"/World/robot/base_{axis}_joint"][0] for axis in "xy"]
        return target, base
    return None


def read_result(path, pid, split, track, prompt, *, reference_m=None, data=None, package=None):
    row = json.loads(path.read_bytes()) if data is None else data
    result = validate_result(row, pid, split, track, prompt, reference_m=reference_m)
    start = navigation_start(package, pid) if package is not None else None
    records.verify_trace(path, pid, result["trace_sha256"], result["steps"], row=row, start=start)
    return result


def validate_result(row, pid, split, track, prompt, *, reference_m=None, require_paper_cameras=True):
    """Shared metadata checks for scoring, paired tables and trace verification."""
    if not isinstance(row, dict):
        raise ValueError(f"{pid}: expected a result object")
    expected = {
        "problem_id": pid, "split": split, "track": track, "status": "completed",
        "evaluation_protocol": protocol.EVALUATION_PROTOCOL, "time_limit_s": protocol.TIME_LIMITS_S[track],
        "instruction": prompt["instruction"], "instruction_sha256": prompt["instruction_sha256"],
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{pid}: mismatched {key}")
    source = prompt.get("instruction_source", {})
    if source.get("source") == "manifest":
        actual = row.get("instruction_source")
        if not isinstance(actual, dict) or actual.get("sha256") != source.get("sha256"):
            raise ValueError(f"{pid}: instruction manifest digest mismatch")
    success, completed = row["pass"], row["task_success"]
    violation = row["violations"]["violated"]
    if type(row.get("steps")) is not int or row["steps"] < 0:
        raise ValueError(f"{pid}: invalid step count")
    audit = row.get("camera_contract_audit")
    if not isinstance(audit, dict) or audit.get("status") != "passed":
        raise ValueError(f"{pid}: missing camera audit")
    names = audit.get("policy_camera_names")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{pid}: invalid camera list")
    if require_paper_cameras:
        protocol.check_paper_cameras(["observation.rgbs." + name for name in names])
    protocol.policy_episode_id(row)
    opaque = row.get("opaque_episode_id", False)
    spec = row.get("protocol")
    if not isinstance(spec, dict):
        raise ValueError(f"{pid}: protocol must be an object")
    budget = int(protocol.TIME_LIMITS_S[track] * 20)
    if not isinstance(row.get("initial"), dict) or row["initial"].get("ok") is not True:
        raise ValueError(f"{pid}: initial state was not verified")
    initial_audit = row.get("initial_state_audit")
    if initial_audit is not None and (not isinstance(initial_audit, dict) or initial_audit.get("status") != "passed"):
        raise ValueError(f"{pid}: failed initial state audit")
    for key in ("initial_state_bitwise", "initial_state_sha256_match", "model_state_match"):
        if row["initial"].get(key, True) is not True:
            raise ValueError(f"{pid}: failed initial state check {key}")
    for key, value in {"evaluation_protocol": protocol.EVALUATION_PROTOCOL,
                       "control_dt": 0.05, "physics_steps_per_action": 100,
                       "render_profile": "v125_exact", "ik_validation_profile": "legacy",
                       "max_steps": budget}.items():
        if spec.get(key) != value:
            raise ValueError(f"{pid}: mismatched protocol.{key}")
    protocol.check_v5_rules(spec, pid)
    interval = spec.get("replan_steps")
    if type(interval) is not int or interval <= 0:
        raise ValueError(f"{pid}: invalid replan_steps")
    if row["steps"] > budget or (row.get("failure_reason") == "time_limit" and row["steps"] != budget):
        raise ValueError(f"{pid}: inconsistent 20 Hz step budget")
    metrics = protocol._current_metrics(row)
    if metrics is None:
        raise ValueError(f"{pid}: missing v1 metrics")
    completion = metrics["completion"]
    if (completion["task_success"] is not completed
            or completion["steps"] != (row["steps"] if completed else None)):
        raise ValueError(f"{pid}: inconsistent completion")
    elapsed = completion["time_s"]
    reason = row.get("failure_reason")
    if spec.get("time_limit_s", row["time_limit_s"]) != row["time_limit_s"]:
        raise ValueError(f"{pid}: inconsistent protocol time limit")
    if completed:
        if (reason is not None or type(elapsed) not in (int, float)
                or not math.isclose(elapsed, row["steps"] / 20, rel_tol=1e-12)):
            raise ValueError(f"{pid}: invalid completion time or failure reason")
    elif elapsed is not None or not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"{pid}: incomplete task requires a failure reason and no completion time")
    recorded = metrics["spl"]
    raw, length, reference = (recorded[k] for k in ("spl", "path_length_m", "reference_path_m"))
    if (recorded["success"] is not completed or recorded["reference"] != "certificate_base_path"
            or not all(type(x) in (float, int) and math.isfinite(x) for x in (raw, length, reference))
            or not 0 <= raw <= 1 or length < 0 or reference <= 0):
        raise ValueError(f"{pid}: invalid SPL inputs")
    if reference_m is not None and not math.isclose(reference, reference_m, rel_tol=1e-12):
        raise ValueError(f"{pid}: reference_path_m disagrees with certificate")
    recomputed = protocol.spl_metrics(completed, length, reference)["spl"]
    if not math.isclose(raw, recomputed, rel_tol=1e-12):
        raise ValueError(f"{pid}: SPL disagrees with recorded path lengths")
    spl = recomputed if success else 0.0
    trace = row.get("trace_sha256")
    policy = row.get("policy_metadata_sha256")
    records.check_policy_digest(pid, policy)
    records.check_outcome(pid, row)
    return {"opaque_episode_id": opaque, "split": split, "track": track, "replan_steps": interval, "pass": success, "task_success": completed,
            "violated": violation, "paper_spl": spl, "completion_spl": raw,
            "steps": row["steps"], "failure_reason": row.get("failure_reason"),
            "policy_identity": row.get("policy_identity", {}),
            "final_grasped": row.get("final_grasped"),
            **{k: row.get(k) for k in ("navigation_entered_target_3m", "navigation_entered_target_3m_step",
                                        "navigation_entered_target_3m_distance_m", "navigation_minimum_target_distance_m")},
            "policy_metadata_sha256": policy, "trace_sha256": trace}


def summarize(rows):
    def group(items):
        n = len(items)
        sr = sum(r["pass"] for r in items)
        cr = sum(r["task_success"] for r in items)
        return {"n": n, "passed": sr, "completed": cr, "SR": sr / n, "CR": cr / n,
                "SPL": math.fsum(r["paper_spl"] for r in items) / n}

    cells = {"all": group(rows)}
    for split, track in sorted({(r["split"], r["track"]) for r in rows}):
        cells[f"{split}_{track}"] = group([r for r in rows if (r["split"], r["track"]) == (split, track)])
    return cells


def compare(args):
    manifests = instructions.PaperManifests()
    packages = {}
    tasks = {}
    for root in args.packages:
        info = json.loads((root / "benchmark.json").read_bytes())
        split = info["split"]
        if split not in ("seen", "unseen") or split in packages:
            raise ValueError("Supply one seen and one unseen package")
        packages[split] = root
        source = manifests.load(root, args.instructions)
        digest = source.identity["sha256"]
        for track in ("short", "long"):
            manifest = json.loads((root / "tracks" / track / "manifest.json").read_bytes())
            if len(manifest["problems"]) != 400:
                raise ValueError(f"{split}/{track}: expected 400 problems")
            for task in manifest["problems"]:
                pid = task["problem_id"]
                if pid in tasks or source.rows[(split, pid)][0]["track"] != track:
                    raise ValueError(f"{pid}: duplicate ID or track mismatch")
                tasks[pid] = split, track, source
    ids = sorted(args.problems or tasks)
    if len(set(ids)) != len(ids) or set(ids) - tasks.keys():
        raise ValueError("Duplicate or unknown problem ID")
    runs = {"results": results_index(args.results)}
    if args.reference:
        runs["reference"] = results_index(args.reference)
    for name, index in runs.items():
        missing = set(ids) - index.keys()
        extra = index.keys() - tasks.keys()
        if missing or extra:
            raise ValueError(f"{name}: {len(missing)} missing, {len(extra)} unknown, "
                             f"examples: {sorted(missing | extra)[:5]}")

    def load(pid):
        split, track, source = tasks[pid]
        prompt = source.resolve(packages[split], pid)
        length = certificate_length(packages[split], pid)
        return {name: read_result(index[pid], pid, split, track, prompt, reference_m=length, package=packages[split])
                for name, index in runs.items()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        pairs = dict(zip(ids, pool.map(load, ids), strict=True))
    for name in runs:
        check_policy(pair[name] for pair in pairs.values())
    modes = {row["opaque_episode_id"] for pair in pairs.values() for row in pair.values()}
    if len(modes) != 1:
        raise ValueError("Mixed episode ID modes")
    intervals = {row["replan_steps"] for pair in pairs.values() for row in pair.values()}
    if len(intervals) != 1:
        raise ValueError(f"Mixed replan_steps: {sorted(intervals)}")
    report = {"evaluation_protocol": protocol.EVALUATION_PROTOCOL, "opaque_episode_id": modes.pop(),
              "policy_identities": {name: pairs[ids[0]][name]["policy_identity"] for name in runs},
              "replan_steps": intervals.pop(), "instructions": args.instructions, "manifest_sha256": digest,
              "scope": "subset" if args.problems else "full",
              **{name: summarize([p[name] for p in pairs.values()]) for name in runs}}
    if args.reference:
        changes = {}
        for pid, pair in pairs.items():
            old, new = pair["reference"], pair["results"]
            if old != new:
                changes[pid] = {k: [old[k], new[k]] for k in old if old[k] != new[k]}
        report["changed_counts"] = dict(Counter(k for diff in changes.values() for k in diff))
        report["changed_problems"] = changes
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", nargs=2, required=True, type=Path, metavar=("SEEN", "UNSEEN"))
    parser.add_argument("--instructions", required=True, choices=tuple(instructions.PAPER_RELEASES))
    parser.add_argument("--results", required=True, nargs="+", type=Path, help="Run root(s) containing problems/")
    parser.add_argument("--reference", nargs="+", type=Path, help="Reference run root(s) for paired comparison")
    parser.add_argument("--problems", nargs="+", help="Explicit subset of IDs (default: all 1600)")
    args = parser.parse_args()
    try:
        report = compare(args)
    except records.INPUT_ERRORS as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(bool(report.get("changed_problems")))


if __name__ == "__main__":
    sys.exit(main())
