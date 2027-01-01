"""Read and audit a released benchmark package."""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Any, NamedTuple
from long_horizon_vla.benchmark import config as bconfig
from long_horizon_vla.benchmark import portable
from nav2manip_score.instructions import ANNOTATION_VERSION, BUDGET_VERSION, CONTEXT_VERSION, TASK_VERSION
from nav2manip_score.protocol import CONTROL_HZ, TIME_LIMITS_S, evaluation_reference, evaluation_success
from long_horizon_vla.benchmark.labels import LABELS
from long_horizon_vla.benchmark.records import replay_kind

CASES = LABELS

FORBIDDEN_PATH_PREFIXES = ("/tmp/", "/dev/shm/", "/local/", "/mnt/local/", "/root/")
FORBIDDEN_PATH_PARTS = ("staging", "node_local", "prefetch")


def _digest(path: Path) -> str:
    return bconfig.file_sha256(path)


def manifest_paths(root: Path) -> list[Path]:
    """The track manifests of a split package or of a release (``eval_<split>/tracks``, benchmark/release.py)."""
    root = Path(root)
    return sorted(root.glob("tracks/*/manifest.json")) + sorted(root.glob("eval_*/tracks/*/manifest.json"))


def problem_ids(root: Path) -> list[tuple[str, Path]]:
    """(problem_id, dataset root) for every manifest row, in manifest order."""
    rows = []
    for manifest_path in manifest_paths(root):
        for row in bconfig.read_json(manifest_path)["problems"]:
            rows.append((row["problem_id"], resolve_in(root, manifest_path.parent, row["dataset_root"])))
    return rows


class AuditEntry(NamedTuple):
    root: Path
    pid: str
    track: str
    split: str
    dataset: Path
    report_key: str
    limit_s: float | None = None

    def read_problem(self) -> dict[str, Any]:
        directory = self.root / "problems" / self.pid
        problem = bconfig.read_json(directory / "problem.json")
        if (problem["problem_id"], problem["track"], problem["split"]) != (self.pid, self.track, self.split):
            raise ValueError(f"{self.pid}: problem ID, track or split differs from manifest")
        if resolve_in(self.root, directory, problem["dataset"]["root"]) != self.dataset:
            raise ValueError(f"{self.pid}: problem and manifest dataset roots differ")
        if self.limit_s is not None and problem.get("time_limit_s") != self.limit_s:
            raise ValueError(f"{self.pid}: problem time_limit_s disagrees with evaluation protocol")
        return problem


def audit_entries(root: Path) -> list[AuditEntry]:
    """Check each split independently before combining assets across packages."""
    root = root.resolve()
    benchmark = bconfig.read_json(root / "benchmark.json")
    counts, split = benchmark["problems"], benchmark["split"]
    paths = manifest_paths(root)
    if not counts or set(paths) != {root / "tracks" / track / "manifest.json" for track in counts}:
        raise ValueError(f"{root}: track manifests differ from benchmark.json")
    entries, ids = [], set()
    for path in paths:
        manifest = bconfig.read_json(path)
        track, rows = path.parent.name, manifest["problems"]
        if manifest["track"] != track or manifest.get("split", split) != split:
            raise ValueError(f"{path}: track or split mismatch")
        if not rows or len(rows) != counts[track]:
            raise ValueError(f"{path}: expected {counts[track]} problems, found {len(rows)}")
        key = f"{split}/{track}" if manifest.get("split") else track
        budgeted = benchmark.get("version") in (TASK_VERSION, ANNOTATION_VERSION, CONTEXT_VERSION, BUDGET_VERSION)
        limit = TIME_LIMITS_S[track] if budgeted else None
        for row in rows:
            pid = row["problem_id"]
            if limit is not None and row.get("time_limit_s") != limit:
                raise ValueError(f"{pid}: manifest time_limit_s disagrees with evaluation protocol")
            if not isinstance(pid, str) or pid in {"", ".", ".."} or Path(pid).name != pid or pid in ids:
                raise ValueError(f"{path}: duplicate or invalid problem ID {pid!r}")
            ids.add(pid)
            problem = resolve_in(root, path.parent, row["problem"])
            dataset = resolve_in(root, path.parent, row["dataset_root"])
            if problem != root / "problems" / pid / "problem.json" or dataset != root / "datasets" / pid:
                raise ValueError(f"{pid}: manifest paths do not match problem ID")
            if not dataset.is_dir():
                raise ValueError(f"{pid}: missing dataset {dataset}")
            entries.append(AuditEntry(root, pid, track, split, dataset, key, limit))
    if ids != {p.name for p in (root / "problems").iterdir() if p.is_dir()}:
        raise ValueError(f"{root}: problem directories differ from manifest IDs")
    return entries


_PATH = re.compile(r'"(/(?:[^"\\/]+/)+[^"\\]*)"')


def scan_absolute_paths(root: Path, bundle_root: str) -> dict[str, Any]:
    """Absolute paths in package text: bundle provenance, other provenance, forbidden."""
    found = {"bundle_provenance": 0, "other": collections.Counter(), "forbidden": []}
    for path in sorted(root.rglob("*.json")) + sorted(root.rglob("*.jsonl")):
        for match in _PATH.findall(path.read_text(encoding="utf-8", errors="replace")):
            rel = path.relative_to(root).as_posix()
            if match.startswith(FORBIDDEN_PATH_PREFIXES) or any(
                    part in match.lower() for part in FORBIDDEN_PATH_PARTS):
                found["forbidden"].append({"file": rel, "path": match})
            elif match.startswith(bundle_root.rstrip("/") + "/") or match == bundle_root:
                found["bundle_provenance"] += 1
            else:
                found["other"][match.split("/")[1] + "/" + match.split("/")[2]
                               if match.count("/") > 2 else match] += 1
    found["other"] = dict(found["other"])
    return found


def verify_checksums(root: Path) -> dict[str, Any]:
    bad, listed = [], set()
    for line in (root / "checksums.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        listed.add(row["path"])
        path = root / row["path"]
        if not path.is_file() or _digest(path) != row["sha256"]:
            bad.append(row["path"])
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"checksums.jsonl"}
    return {"files": len(listed), "mismatched": bad, "unlisted": sorted(actual - listed),
            "missing": sorted(listed - actual), "ok": not bad and actual == listed}


def distribution(root: Path) -> dict[str, Any]:
    report: dict[str, Any] = {}
    tracks = collections.defaultdict(list)
    for entry in audit_entries(root):
        tracks[entry.report_key].append(entry.read_problem())
    for track, problems in tracks.items():
        labels = [tuple((p.get("case_labels") or {}).get("labels", [])) for p in problems]
        cooc = {a: {b: sum(1 for l in labels if a in l and b in l) for b in CASES} for a in CASES}
        durations = [(p.get("certificate") or {}).get("duration_s") for p in problems]
        report[track] = {
            "problems": len(problems),
            "replay_coverage": dict(collections.Counter(
                replay_kind(root / "problems" / p["problem_id"], p) for p in problems
            )),
            "per_scene": dict(collections.Counter(p["scene"]["registry_key"] for p in problems)),
            "label_counts": {c: sum(1 for l in labels if c in l) for c in CASES},
            "label_cooccurrence": cooc,
            "unlabeled_fraction": (sum(1 for l in labels if not l) / len(labels)) if labels else None,
            "intents": dict(collections.Counter(p["generator_intent"]["intent"] for p in problems
                                                if "generator_intent" in p)),
            "targets": dict(collections.Counter(p["target"]["object_id"] for p in problems)),
            "target_platforms": dict(collections.Counter(
                p["target"]["support_platform_prim_path"] for p in problems)),
            "certificate_duration_s": _summary_stats(durations),
            "certificate_duration_missing": sum(1 for d in durations if d is None),
            "time_limit_s": _summary_stats([p["time_limit_s"] for p in problems]),
        }
    return report


def _summary_stats(values: list[float]) -> dict[str, Any] | None:
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return None
    return {"n": len(values), "min": values[0], "median": values[len(values) // 2],
            "max": values[-1], "mean": sum(values) / len(values)}


def resolve_in(package_root: Path, base: Path, relative: str) -> Path:
    """A manifest-relative path that must stay inside the package."""
    if Path(relative).is_absolute():
        raise ValueError("package path must be relative")
    path = (Path(base) / relative).resolve()
    if not path.is_relative_to(Path(package_root).resolve()):
        raise ValueError(f"package path escapes the package: {relative}")
    return path


def check_instruction_annotation(pid: str, target: dict, info: dict, episode: dict) -> None:
    """Validate both copies of the auxiliary annotation against the task target."""
    annotation = info.get("instruction_annotation")
    if not isinstance(annotation, dict) or annotation != episode.get("instruction_annotation"):
        raise ValueError(f"{pid}: inconsistent instruction annotation copies")
    text = annotation.get("instruction")
    if (annotation.get("target_object_id") != target["object_id"]
            or annotation.get("support_platform_prim_path") != target["support_platform_prim_path"]
            or (annotation.get("platform_name") == "floor") != (target["support"] == "floor")
            or not isinstance(text, str) or not text.strip() or episode.get("pick_instruction") != text
            or "占位" in text or "占位" in str(annotation.get("instruction_zh"))
            or "placeholder" in str(target.get("instruction_status"))):
        raise ValueError(f"{pid}: inconsistent instruction annotation or placeholder")


def check_evaluation_metadata(folder: Path, problem: dict, *, check_annotations: bool = True,
                              check_grounding: bool = False) -> None:
    """Cross-check descriptive fields with the frozen state and controller budget."""
    pid = folder.name
    context = bconfig.read_json(folder / "initial_context.json")
    info, state = context["task_info"], context["named_state"]
    target = problem["target"]
    support = info["target_placement_mode"]
    if (target["prim_path"] != info["target_prim_path"]
            or target["support_platform_prim_path"] != support
            or target["support"] != ("floor" if support == "floor" else "platform")):
        raise ValueError(f"{pid}: inconsistent target or support")
    base = [state["joints"][f"/World/robot/base_{axis}_joint"][0] for axis in "xy"]
    distance = math.dist(base, state["free_bodies"][target["prim_path"]][:2])
    episode = folder.parents[1] / "datasets" / pid / "extras/episode_000000/ep_meta.json"
    if bconfig.file_sha256(episode) != problem["dataset"]["ep_meta_sha256"]:
        raise ValueError(f"{pid}: inconsistent episode digest")
    episode_init = bconfig.read_json(episode)["episode_init"]
    if check_annotations:
        check_instruction_annotation(pid, target, info, episode_init)
    if check_grounding:
        from long_horizon_vla.utils.momanip_instruction_grounding import frozen_grounding

        expected = frozen_grounding(info, target["object_id"])
        annotation = info["instruction_annotation"]
        for key, value in expected.items():
            if type(annotation.get(key)) is not type(value) or annotation[key] != value:
                raise ValueError(f"{pid}: inconsistent frozen instruction annotation: {key}")
    for item in (info, episode_init):
        value = item.get("robot_initial_distance_to_target")
        if type(value) not in (float, int) or not math.isclose(value, distance, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{pid}: inconsistent initial target distance")
    spec = bconfig.read_json(folder / "certificate/benchmark.json")
    limit = TIME_LIMITS_S[problem["track"]]
    if (spec.get("success") != evaluation_success() or spec.get("control_hz") != CONTROL_HZ
            or spec.get("time_limit_s") != limit or spec.get("track") != problem["track"]
            or spec.get("split") != problem["split"]
            or problem["success"]["evaluator_arguments"]["max_steps"] != int(limit * CONTROL_HZ)):
        raise ValueError(f"{pid}: inconsistent evaluation metadata")


def static_audit(root: Path, *, with_checksums: bool = True) -> dict[str, Any]:
    root = Path(root)
    benchmark = bconfig.read_json(root / "benchmark.json")
    eval_package = bconfig.read_json(root / "evaluation_package.json")
    checks = {"distribution": distribution(root),
              "checksums": verify_checksums(root) if with_checksums else {"ok": True, "skipped": True},
              "absolute_paths": scan_absolute_paths(root, eval_package["source_bundle"])}
    previews = {p.parent.parent.name for p in root.glob("problems/*/preview/top_down.svg")}
    problems = {p.name for p in root.glob("problems/*") if p.is_dir()}
    public = benchmark.get("distribution") == "evaluation_only"
    if public:
        allowed = {"problem.json", "initial_state.npz", "initial_context.json",
                   "initial_snapshot.h5", "certificate/benchmark.json"}
        for pid in problems:
            folder = root / "problems" / pid
            if {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} != allowed:
                raise ValueError(f"{pid}: unexpected evaluation file set")
            problem = bconfig.read_json(folder / "problem.json")
            if benchmark.get("version") in (TASK_VERSION, ANNOTATION_VERSION, CONTEXT_VERSION):
                check_evaluation_metadata(
                    folder, problem, check_annotations=benchmark["version"] != CONTEXT_VERSION,
                    check_grounding=benchmark["version"] == TASK_VERSION,
                )
            if evaluation_reference(problem) is None:
                raise ValueError(f"{pid}: expected evaluation-only metadata")
    checks["previews_missing"] = [] if public else sorted(problems - previews)
    heads = {p.parent.parent.name for p in root.glob("problems/*/preview/head_first_frame.png")}
    # Rendering failures do not affect solvability; they are listed, not fatal.
    checks["head_preview_missing"] = [] if public else sorted(problems - heads)
    checks["unrendered_datasets"] = sorted(
        pid for pid in problems
        if not (bconfig.read_json(root / "problems" / pid / "problem.json").get("dataset") or {}).get("rendered"))
    # Reject host paths in packages that declare portable placeholders.
    checks["host_paths"] = portable.scan(root) if benchmark.get("host_paths") == portable.FORMAT else None
    checks["passed"] = bool(checks["checksums"]["ok"] and not checks["absolute_paths"]["forbidden"]
                            and not checks["previews_missing"] and not checks["host_paths"])
    checks["benchmark"] = benchmark
    return checks
