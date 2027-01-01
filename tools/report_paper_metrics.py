#!/usr/bin/env python3
"""Report Nav2Manip-Bench paper metrics for one paired Fine/Coarse experiment."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nav2manip_score import cli, instructions, protocol, records

TRACK_SIZE = 400
STYLES = ("fine", "coarse")
CATEGORIES = {
    "regular": set(),
    "obstacle_aware_manipulation": {"N2", "C4", "C6"},
    "manipulation_aware_navigation": {"C1", "C3"},
    "disambiguation": {"C2"},
}
VIOLATIONS = records.VIOLATION_KINDS
FAILURES = ("time_limit", "cylinder_switch_overlap", "wrong_object_lifted",
            "object_dropped_after_lift", "object_fell_off_platform")


def load_tasks(packages, scope):
    """Bind both instruction releases and the diagnostic labels to the same tasks."""
    tasks, sources = {}, {}
    manifests = instructions.PaperManifests()
    for root in packages:
        info = json.loads((root / "benchmark.json").read_bytes())
        split = info["split"]
        if split not in ("seen", "unseen") or split in sources:
            raise ValueError("Supply one seen and one unseen package")
        sources[split] = {}
        for style in STYLES:
            sources[split][style] = manifests.load(root, style)
        for track in ("short", "long"):
            manifest = root / "tracks" / track / "manifest.json"
            entries = json.loads(manifest.read_bytes())["problems"]
            if len(entries) != TRACK_SIZE:
                raise ValueError(f"{split}/{track}: expected {TRACK_SIZE} problems")
            for entry in entries:
                pid = entry["problem_id"]
                if pid in tasks or any(src.rows[split, pid][0]["track"] != track
                                       for src in sources[split].values()):
                    raise ValueError(f"{pid}: duplicate ID or track mismatch")
                tasks[pid] = (root, split, track, entry["case_labels"])
    if len(sources) != 2:
        raise ValueError("Both split packages are required")
    for pair in sources.values():
        for src in pair.values():
            src.require_coverage({"split": t[1], "problem_id": pid} for pid, t in tasks.items())

    def prepare(pid):
        root, split, track, labels = tasks[pid]
        prompts = {k: src.resolve(root, pid) for k, src in sources[split].items()}
        problem = json.loads((root / "problems" / pid / "problem.json").read_bytes())
        if ((problem["problem_id"], problem["split"], problem["track"]) != (pid, split, track)
                or labels != problem["case_labels"]["labels"]
                or not isinstance(labels, list) or set(labels) - set.union(*CATEGORIES.values())):
            raise ValueError(f"{pid}: invalid problem identity or case labels")
        return pid, (split, track, labels, prompts, cli.certificate_length(root, pid), root)

    ids = [pid for pid, (_, sp, tr, _) in tasks.items()
           if scope == "full" or (sp, tr) == ("unseen", "long")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(prepare, ids))


def read_episode(path, pid, task, style):
    split, track, labels, prompts, reference_m, root = task
    raw = json.loads(path.read_bytes())
    row = cli.read_result(path, pid, split, track, prompts[style], reference_m=reference_m, data=raw, package=root)
    if row["opaque_episode_id"]:
        raise ValueError(f"{pid}: paper tables require the original problem ID for policy seeds")
    if row["replan_steps"] != 5:
        raise ValueError(f"{pid}: paper tables require replan_steps=5")
    metrics = raw["benchmark_metrics"]
    kinds = metrics["collisions"]["kinds"]
    flags = [kinds[k] for k in VIOLATIONS]
    reach = raw["navigation_entered_target_3m"]
    grasp = raw["final_grasped"]
    if (raw["case_labels"] != labels or not all(type(v) is bool for v in [reach, grasp, *flags])
            or row["violated"] != any(flags)):
        raise ValueError(f"{pid}: invalid labels, stage flags or violations")
    reason, elapsed = raw["failure_reason"], metrics["completion"]["time_s"]
    if row["task_success"]:
        outcome = "success" if row["pass"] else "completed_with_violation"
    elif reason in FAILURES:
        outcome = reason
    else:
        raise ValueError(f"{pid}: invalid failure reason or completion time")
    switch = kinds["cylinder_switch_overlap"]
    if switch != (reason == "cylinder_switch_overlap"):
        raise ValueError(f"{pid}: inconsistent switch overlap")
    return dict(row, labels=labels, reach_3m=reach, final_grasp=grasp, time_s=elapsed,
                self_collision=kinds["self_collision"], switch_overlap=switch, outcome=outcome)


def rates(group):
    n = group["n"]
    return dict(n=n, SR=100 * group["passed"] / n, CR=100 * group["completed"] / n)


def report(tasks, fine, coarse, scope):
    indices = {}
    for style, roots in zip(STYLES, (fine, coarse)):
        # Avoid thousands of sequential stat calls for a complete run on network
        # storage. The parallel reads below still require every result.json.
        if len(roots) == 1:
            paths = {d.name: d / "result.json" for d in (roots[0] / "problems").iterdir()}
            if paths.keys() == tasks.keys():
                indices[style] = paths
                continue
        indices[style] = cli.results_index(roots)
    for style, index in indices.items():
        missing, extra = tasks.keys() - index.keys(), index.keys() - tasks.keys()
        if missing or extra:
            raise ValueError(f"{style}: {len(missing)} missing, {len(extra)} extra results, "
                             f"examples: {sorted(missing | extra)[:5]}")

    def load(pid):
        return {s: read_episode(index[pid], pid, tasks[pid], s) for s, index in indices.items()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        pairs = list(pool.map(load, sorted(tasks)))
    cli.check_policy(row for pair in pairs for row in pair.values())
    output = {"evaluation_protocol": protocol.EVALUATION_PROTOCOL,
              "scope": scope, "rate_unit": "percent", "n_per_instruction": len(tasks),
              "table_3": {}}
    for style in STYLES:
        rows = [pair[style] for pair in pairs]
        summary = cli.summarize(rows)
        output["table_3"][style] = rates(summary["unseen_long"])["SR"]
        if scope == "unseen-long":
            continue
        output.setdefault("table_1", {})[style] = {k: rates(g)["SR"] for k, g in summary.items()}
        total = summary["all"]
        times = [r["time_s"] for r in rows if r["task_success"]]
        stage = dict(rates(total), SPL=100 * total["SPL"],
                     median_completion_s=statistics.median(times) if times else None)
        for key in ("reach_3m", "final_grasp", "violated", "self_collision", "switch_overlap"):
            stage[key] = 100 * sum(r[key] for r in rows) / len(rows)
        output.setdefault("table_10", {})[style] = stage
        categories = {}
        for name, codes in CATEGORIES.items():
            subset = [r for r in rows if (codes.intersection(r["labels"]) if codes else not r["labels"])]
            categories[name] = rates(cli.summarize(subset)["all"])
        output.setdefault("table_11", {})[style] = categories
        if style == "fine":
            counts = Counter(r["outcome"] for r in rows)
            output["table_12"] = {"fine": {k: 100 * counts[k] / len(rows)
                                          for k in ("success", "completed_with_violation", *FAILURES)}}
    output["table_3"]["average_SR"] = statistics.mean(output["table_3"].values())
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", nargs=2, required=True, type=Path, metavar=("SEEN", "UNSEEN"))
    for style in STYLES:
        parser.add_argument("--" + style, nargs="+", action="extend", required=True, type=Path, metavar="RUN",
                            help="Disjoint result roots containing problems/<id>/result.json")
    parser.add_argument("--scope", choices=("full", "unseen-long"), default="full",
                        help="Require exactly 1600 episodes per instruction or 400 for Table 3 only")
    args = parser.parse_args(argv)
    try:
        tasks = load_tasks(args.packages, args.scope)
        result = report(tasks, args.fine, args.coarse, args.scope)
    except records.INPUT_ERRORS as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
