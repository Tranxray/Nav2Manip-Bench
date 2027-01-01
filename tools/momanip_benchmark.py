#!/usr/bin/env python3
"""Evaluate policies on Nav2Manip-Bench.

Use audit and audit-assets to verify the inputs, then check-policy to
test a policy server. Run evaluate for closed-loop evaluation. Expert
replay commands require an archive with recorded actions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
os.environ["MOMANIP_IGNORE_DOTENV"] = "1"  # common/env_utils.py

from nav2manip_score import records  # noqa: E402
from long_horizon_vla.benchmark import config as bconfig  # noqa: E402



IDENTITY_DIRS = ("src", "tools", "config", "scripts")


def code_identity(project: Path = PROJECT) -> dict[str, str | bool | None]:
    """Commit and uncommitted diff of the code tree; the file hashes of a tree without ``.git``.

    A release is a ``git archive`` of a tag: it has no
    ``.git``, and ``git -C`` there would report whatever repository holds the
    unpacked tree.
    """
    if not (project / ".git").exists():
        digest = hashlib.sha256()
        for path in sorted(f for d in IDENTITY_DIRS for f in (project / d).rglob("*")
                           if f.is_file() and "__pycache__" not in f.parts):
            digest.update(f"{path.relative_to(project).as_posix()}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                          .encode())
        return {"commit": None, "source": "release-archive", "tree_sha256": digest.hexdigest()}

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(project), *args], check=True,
                              capture_output=True, text=True).stdout
    diff = git("diff", "HEAD", "--", *IDENTITY_DIRS)
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "src/long_horizon_vla/benchmark",
                    "tools/momanip_benchmark.py")
    return {"commit": git("rev-parse", "HEAD").strip(),
            "diff_sha256": hashlib.sha256((diff + untracked).encode()).hexdigest(),
            "dirty": bool(diff.strip() or untracked.strip())}


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def visible_gpus(environ=os.environ) -> list[str]:
    """The GPUs a child may use: CUDA_VISIBLE_DEVICES, else those nvidia-smi lists."""
    if environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return [g.strip() for g in environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(i) for i, line in enumerate(line for line in listed.splitlines() if line.startswith("GPU "))]


def _run_pool(jobs: list[tuple[list[str], Path]], workers: int, *, one_gpu: bool = False,
              stall_timeout_s: int = 0) -> list[int]:
    """Each job is a fresh interpreter with its own log; returns exit codes.

    With one_gpu, assign visible devices round-robin. Multi-GPU Kit startup
    can stall during world reset when workers see all devices."""
    from long_horizon_vla.utils.momanip_eval_watchdog import PROGRESS_ENV, cancellation_signals, run_episode

    workers = max(1, workers)
    gpus = visible_gpus() if one_gpu else []
    slots: queue.Queue = queue.Queue()
    for slot in range(workers):
        slots.put(slot)

    def one(job):
        if cancelled.is_set():
            return 130
        argv, log = job
        log.parent.mkdir(parents=True, exist_ok=True)
        slot = slots.get()
        try:
            env = _worker_env()
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = gpus[slot % len(gpus)]
            with log.open("ab") as stream:
                progress = log.with_suffix(".progress.json")
                if len(jobs) == 1 and env.get(PROGRESS_ENV):
                    progress = Path(env[PROGRESS_ENV])
                return run_episode(argv, cwd=PROJECT, env=env, stream=stream, progress=progress,
                                   timeout_s=stall_timeout_s, cancelled=cancelled)
        finally:
            slots.put(slot)
    with cancellation_signals() as cancelled, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            return list(pool.map(one, jobs))
        finally:
            cancelled.set()


def _verify_one(args) -> None:
    from long_horizon_vla.benchmark import certify

    result = certify.run(PROJECT, args.run_dir.resolve(), args.candidate.resolve(),
                         mode="verify", label=args.label, replay=True)
    if not result.get("passed"):
        raise SystemExit(1)


def _require_isaac_eula():
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise SystemExit("Isaac Sim workers cannot prompt for license acceptance. "
                         "Review the NVIDIA EULA first. If you accept it, export OMNI_KIT_ACCEPT_EULA=YES "
                         "as described in docs/installation.md. CPU replay supports --skip-render.")


def _replay_package(args) -> None:
    """Full verify and render of packaged problems from the package alone (benchmark/package_replay.py)."""
    from long_horizon_vla.benchmark import package, package_replay
    verify_workers = getattr(args, "verify_workers", None)
    package_root, bundle, out = Path(args.package).resolve(), Path(args.bundle).resolve(), Path(args.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; one directory per replay")
    benchmarks = {track: bconfig.read_json(path)["benchmark"]
                  for track, path in _benchmark_configs(args.benchmark_config).items()}
    ids = args.problems or [pid for pid, _ in package.problem_ids(package_root)]
    metadata = package_root / "benchmark.json"
    if metadata.is_file() and bconfig.read_json(metadata).get("distribution") == "evaluation_only":
        raise SystemExit("Evaluation-only packages omit expert commands. Use restore-one or evaluate.")
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit("Replay requires a nonempty list of unique problem IDs")
    if not args.skip_render:
        _require_isaac_eula()
    label = "package"
    skipped = {"feasibility": [], "old_heading": []}
    rows, views, before = {}, {}, {}
    for pid in ids:
        try:
            problem_dir = package_root / "problems" / pid
            problem = bconfig.read_json(problem_dir / "problem.json")
            kind = package.replay_kind(problem_dir, problem)
            if kind in skipped:
                skipped[kind].append(pid)
                reason = ("no expert trajectory" if kind == "feasibility"
                          else "expert trajectory starts at the old heading")
                rows[pid] = {"problem_id": pid, "skipped": reason}
                continue
            before[pid] = package_replay.package_digests(package_root, pid)
            binding = package_replay.check_binding(package_root, pid, bundle)
            views[pid] = package_replay.view(package_root, pid, bundle=bundle, root=out / "runs",
                                             benchmark=benchmarks.get(problem["track"]))
            rows[pid] = {"asset_binding": binding}
        except Exception as exc:
            rows[pid] = {"problem_id": pid, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    _run_pool([([sys.executable, "-u", __file__, "verify-one", "--run-dir", str(c.parents[3]),
                 "--candidate", str(c), "--label", label], out / "logs" / f"verify_{pid}.log")
               for pid, c in views.items()], args.workers if verify_workers is None else verify_workers)
    if not args.skip_render:
        # One process per problem, bound first: see _replay_render_one.
        pythons = [arg for flag, value in (("--physics-python", args.physics_python),
                                           ("--render-python", args.render_python),
                                           ("--export-python", args.export_python)) if value for arg in (flag, value)]
        _run_pool([([sys.executable, "-u", __file__, "replay-render-one", "--candidate", str(c),
                     "--runtime", str(out / "eval_runtime" / pid), *pythons], out / "logs" / f"render_{pid}.log")
                   for pid, c in views.items()], args.workers, one_gpu=True)
    for pid, candidate in views.items():
        try:
            rows[pid] = {**package_replay.compare(package_root, pid, candidate, label=label), **rows[pid]}
            if args.skip_render and "verify_full" in rows[pid]:
                rows[pid]["passed"] = bool(rows[pid]["verify_full"] and rows[pid]["verify_passed"]
                                           and not rows[pid]["verify_differs"])
            changed = sorted(set(before[pid].items()) ^ set(package_replay.package_digests(package_root, pid).items()))
            rows[pid]["package_changed"] = sorted({name for name, _ in changed})
            rows[pid]["passed"] = bool(rows[pid].get("passed")) and not changed
        except Exception as exc:
            rows[pid] = {**rows[pid], "problem_id": pid, "passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    summary = {"package": str(package_root), "bundle": str(bundle), "rendered": not args.skip_render,
               "environment": bconfig.runtime_versions(),
               "problems": len(ids), "passed": sum(bool(r.get("passed")) for r in rows.values()),
               "skipped_feasibility": skipped["feasibility"],
               "skipped_old_heading": skipped["old_heading"],
               "failed": [pid for pid, r in rows.items() if not r.get("passed") and not r.get("skipped")],
               "cleanup_outside_package": {pid: r["cleanup_outside_package"] for pid, r in rows.items()
                                           if r.get("cleanup_outside_package")},
               "package_unchanged": not any(r.get("package_changed") for r in rows.values()),
               "legacy_uuid_substitution": sum(bool(r.get("legacy_uuid_substitution")) for r in rows.values()),
               "rows": [rows[pid] for pid in ids]}
    bconfig.write_json(out / "summary.json", summary)
    print(json.dumps({"skipped_feasibility": len(skipped["feasibility"]),
                      "skipped_old_heading": len(skipped["old_heading"]),
                      **{k: summary[k] for k in ("problems", "passed", "failed")}}))
    if summary["failed"] or not views:
        raise SystemExit(1)


def _check_render(args):
    """Check host dependencies without importing Kit or launching a scene."""
    import ctypes

    errors = []
    for library, package in (("libOpenGL.so.0", "libopengl0"), ("libGLU.so.1", "libglu1-mesa"),
                             ("libvulkan.so.1", "libvulkan1")):
        try:
            ctypes.CDLL(library)
        except OSError as exc:
            errors.append(f"{library} ({package} on Ubuntu): {exc}")
    try:
        devices = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                 timeout=15, check=True).stdout.strip()
        if not any(line.startswith("GPU ") and line[4:].partition(":")[0].isdigit()
                   for line in devices.splitlines()):
            errors.append(f"nvidia-smi listed no GPUs. {devices}")
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"nvidia-smi failed: {exc}")
    if errors:
        raise SystemExit("Render preflight failed. See docs/installation.md\n" + "\n".join(errors))
    print(devices)
    print("Native libraries loaded. Verify rendering with a one-episode smoke test.")


def _check_policy(args):
    """Exercise one synthetic reset, including the response audit and history end."""
    import numpy as np
    from long_horizon_vla.agent.policy import WebsocketPolicyClient
    from long_horizon_vla.runtime.policy_client import PolicySession, REFERENCE_CAMERAS

    try:
        with WebsocketPolicyClient(args.host, args.port, connect_timeout_s=args.timeout,
                                   inference_timeout_s=args.timeout) as client:
            meta = client.metadata
            if not args.allow_custom_cameras:
                from nav2manip_score.protocol import check_paper_cameras
                check_paper_cameras(meta.get("image_keys"))
            steps = args.replan_steps or meta.get("recommended_replan_steps", 5)
            with PolicySession(client, instruction="Pick up the cup", episode_id="smoke",
                               replan_steps=steps, reference_check=True) as session:
                if session.control_dt != 0.05:
                    raise ValueError("The benchmark protocol requires 20 Hz control")
                state = np.zeros(22, np.float32)
                state[3] = 0.15
                images = {key: np.zeros((*(session.image_size or REFERENCE_CAMERAS[key]), 3), np.uint8)
                          for key in session.image_keys}
                action, _ = session.step(state, images)
            print(json.dumps({"action_shape": [meta["action_horizon"], 11], "replan_steps": steps,
                              "first_action": action.tolist(), "initial_audit": "passed"}))
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise SystemExit(f"Policy check failed: {exc}") from exc


def _policy_identity(args):
    values = {key: getattr(args, key, None) for key in ("policy_name", "checkpoint_id", "normalization_id")}
    if any(v is not None and not v.strip() for v in values.values()):
        raise SystemExit("Policy identity fields cannot be blank")
    return {key: value for key, value in values.items() if value is not None}


def _evaluate(args) -> None:
    """Run each pending problem in a fresh worker and summarize saved verdicts."""
    from long_horizon_vla.benchmark import package, policy_eval
    package_root, bundle, out = Path(args.package).resolve(), Path(args.bundle).resolve(), Path(args.out).resolve()
    ids = args.problems or [pid for pid, _ in package.problem_ids(package_root)]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit("Evaluation requires a nonempty list of unique problem IDs")
    config_paths = _benchmark_configs(args.benchmark_config)
    precheck = bool(getattr(args, "self_collision_precheck", False))
    protocol = policy_eval.evaluation_protocol(precheck)
    from long_horizon_vla.benchmark.instructions import cli_source
    instruction_source = cli_source(args)
    instructions = {pid: instruction_source.resolve(package_root, pid) for pid in ids}
    try:
        cached = policy_eval.check_resume_protocol(
            out, ids, instructions=instructions, protocol=protocol,
            policy_identity=_policy_identity(args), package_root=package_root,
            opaque_episode_id=args.opaque_episode_id,
            replan_steps=args.replan_steps, render_profile=args.render_profile,
            ik_validation_profile=args.ik_validation_profile)
    except records.INPUT_ERRORS as exc:
        raise SystemExit(str(exc)) from exc
    digest = next((row["policy_metadata_sha256"] for row in cached.values() if row["status"] == "completed"), None)
    if len(cached) < len(ids):
        _require_isaac_eula()
    out.mkdir(parents=True, exist_ok=True)
    run = {"validation": policy_eval.VALIDATION_STATUS, "package": str(package_root), "bundle": str(bundle),
           "evaluation_protocol": protocol,
           "time_limits_s": dict(policy_eval.TIME_LIMITS_S),
           "policy": {"host": args.host, "port": args.port}, "problems": ids,
           "parameters": {k: getattr(args, k) for k in ("replan_steps", "render_profile", "inference_timeout_s", "ik_validation_profile",
                                                        "connect_timeout_s", "workers")},
           "process_per_problem": True, "code": code_identity(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    run["policy_identity"] = _policy_identity(args)
    run["reused_problems"] = [pid for pid in ids if pid in cached and cached[pid]["status"] == "completed"]
    run["scheduled_problems"] = [pid for pid in ids if pid not in cached]
    run["parameters"]["opaque_episode_id"] = args.opaque_episode_id
    run["parameters"]["stall_timeout_s"] = args.stall_timeout_s
    run['instruction_source'] = instruction_source.identity
    if precheck:  # Opt-in agent protocol only; the default run record is unchanged.
        run["parameters"]["self_collision_precheck"] = True
    bconfig.write_json(out / f"run_{time.strftime('%Y%m%dT%H%M%S')}.json", run)
    configs = [f"--benchmark-config={track}={path}" for track, path in config_paths.items()]
    jobs = []
    for pid in ids:
        if pid in cached:
            continue
        cmd = [sys.executable, "-u", __file__, "evaluate-one", "--package", str(package_root), "--bundle", str(bundle),
               "--out", str(out), "--problem", pid, "--host", args.host, "--render-profile", args.render_profile,
               "--inference-timeout-s", str(args.inference_timeout_s),
               "--connect-timeout-s", str(args.connect_timeout_s),
               "--ik-validation-profile", args.ik_validation_profile, *configs]
        for key, value in run["policy_identity"].items():
            cmd.append(f"--{key.replace('_', '-')}={value}")
        if digest is not None:
            cmd += ["--expected-policy-digest", digest]
        if args.port is not None:
            cmd += ["--port", str(args.port)]
        if args.replan_steps is not None:
            cmd += ["--replan-steps", str(args.replan_steps)]
        if args.opaque_episode_id:
            cmd += ["--opaque-episode-id"]
        if precheck:
            cmd += ["--self-collision-precheck"]
        if instruction_source.identity['source'] == 'manifest':
            item = instruction_source.identity
            cmd += ['--instruction-manifest', item['path'], '--instruction-field', item['field'],
                    '--instruction-version', item['version'], '--instruction-manifest-sha256', item['sha256']]
        else:
            cmd += ["--instructions", "sealed"]
        jobs.append((cmd, out / "logs" / f"evaluate_{pid}.log"))
    _run_pool(jobs, args.workers, one_gpu=True, stall_timeout_s=args.stall_timeout_s)
    try:
        summary = policy_eval.summarize(out, ids, self_collision_precheck=precheck)
    except records.INPUT_ERRORS as exc:
        raise SystemExit(f"Cannot summarize {out}: {exc}") from exc
    print(json.dumps({"problems": len(ids), "complete": summary["complete"], **{
        k: summary["overall"][k] for k in ("pass_rate", "task_success_rate", "violation_rate", "status")}}))
    if not summary["complete"]:
        raise SystemExit(1)


def _benchmark_configs(items: list[str] | None) -> dict[str, Path]:
    configs = {}
    for item in items or []:
        track, _, path = item.partition("=")
        if not track or not path or track in configs:
            raise SystemExit(f"Expected a unique TRACK=collection.json, got {item!r}")
        configs[track] = Path(path).expanduser().resolve()
    return configs


def _evaluate_one(args) -> None:
    from long_horizon_vla.benchmark import policy_eval
    policy_eval.evaluate_problem(Path(args.package).resolve(), args.problem, bundle=Path(args.bundle).resolve(),
                                 out=Path(args.out).resolve(), host=args.host, port=args.port,
                                 replan_steps=args.replan_steps, render_profile_name=args.render_profile,
                                 inference_timeout_s=args.inference_timeout_s,
                                 connect_timeout_s=args.connect_timeout_s,
                                 benchmark_configs=_benchmark_configs(args.benchmark_config),
                                 ik_validation_profile=args.ik_validation_profile,
                                 instruction_manifest=args.instruction_manifest,
                                 instruction_field=args.instruction_field,
                                 instruction_version=args.instruction_version,
                                 instruction_manifest_sha256=args.instruction_manifest_sha256,
                                 opaque_episode_id=args.opaque_episode_id,
                                 expected_policy_digest=args.expected_policy_digest,
                                 policy_identity=_policy_identity(args),
                                 self_collision_precheck=args.self_collision_precheck)
    # Kit teardown can crash after writing the verdict. Release generated files first.
    from long_horizon_vla.common.kit_experience import cleanup_pending
    cleanup_pending()
    sys.stdout.flush()
    os._exit(0)


# Recorded for each replayed render; only names and paths.
RENDER_ENV_PREFIXES = ("MOMANIP_", "LHVLA_", "SYNTHNOVA_")
# A replay render with no new frame for 10 minutes is killed and rendered once more.
REPLAY_RENDER_STALL_S = 600
REPLAY_RENDER_RETRIES = 1


def _replay_render_one(args) -> None:
    """Render one replay view in this process after binding the problem as the evaluator does.

    Bind the assets here so both the renderer and the exporter inherit
    the environment for this problem.
    """
    from long_horizon_vla.benchmark import evalworld, render
    candidate = Path(args.candidate).resolve()
    run_dir = candidate.parents[3]
    prepared = bconfig.read_json(run_dir / "prepared.json")
    record = bconfig.read_json(candidate / "candidate.json")
    evalworld.bind(candidate / "dataset", bundle=Path(prepared["asset_bundle_root"]), runtime=Path(args.runtime),
                   scene=record["scene"], split=prepared.get("split"))
    bconfig.write_json(candidate / "replay_render_env.json", {
        k: v for k, v in sorted(os.environ.items()) if k.startswith(RENDER_ENV_PREFIXES)})
    result = render.render_candidate(PROJECT, run_dir, candidate,
                                     physics_python=args.physics_python or sys.executable,
                                     render_python=args.render_python or sys.executable,
                                     export_python=args.export_python or sys.executable,
                                     stall_s=REPLAY_RENDER_STALL_S, render_retries=REPLAY_RENDER_RETRIES)
    print(json.dumps({k: result.get(k) for k in ("key", "passed", "reason", "render_retry")}), flush=True)
    if not result.get("passed"):
        raise SystemExit(1)


def _render_stage(args) -> None:
    from long_horizon_vla.benchmark import render

    # The parent reads the stage report and scores media and state fidelity separately.
    report = render.run_stage(args.run_dir.resolve(), args.candidate.resolve(),
                              args.attempt.resolve(), args.stage)
    if report.get("traceback"):
        raise SystemExit(1)


def _restore_one(args) -> None:
    from long_horizon_vla.benchmark import certify
    result = certify.restore_packaged(args.package, args.problem, args.dataset_root,
                                      bundle=args.bundle, runtime_root=args.runtime_root, out=args.out)
    if not result.get("passed"):
        raise SystemExit(1)


def _audit_assets(args) -> None:
    from long_horizon_vla.benchmark import asset_audit

    try:
        report = asset_audit.audit(args.bundle, args.packages, args.workers)
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"Asset audit failed: {exc}") from exc
    print(json.dumps(report, indent=2))


def _audit(args) -> None:
    """Read-only re-audit of a finished package (checksums, paths, distribution)."""
    from long_horizon_vla.benchmark import package
    try:
        report = package.static_audit(Path(args.package).resolve())
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"Package audit failed: {exc}") from exc
    print(json.dumps({"passed": report["passed"], "checksums": report["checksums"],
                      "absolute_paths": report["absolute_paths"],
                      "previews_missing": report["previews_missing"],
                      "replay_coverage": {k: v["replay_coverage"] for k, v in report["distribution"].items()}}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


def _status(args) -> None:
    """Report progress for the latest evaluation request without touching its outputs."""
    root = args.run_dir.resolve()
    run = max(root.glob("run_*.json"), default=None)
    if run is None:
        raise SystemExit(f"No evaluation run_*.json in {root}. Supply the --out directory from evaluate.")
    try:
        from long_horizon_vla.benchmark import policy_eval
        request = bconfig.read_json(run)
        ids = request["problems"]
        if not isinstance(ids, list) or not ids or any(
                not isinstance(pid, str) or pid in {"", ".", ".."} or Path(pid).name != pid for pid in ids
        ) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid problem list in {run}")
        cached = policy_eval.check_resume_protocol(
            root, ids, policy_identity=request.get("policy_identity"),
            protocol=request.get("evaluation_protocol", policy_eval.EVALUATION_PROTOCOL))
        counts = Counter(cached[pid]["status"] if pid in cached else "pending" for pid in ids)
    except records.INPUT_ERRORS as exc:
        raise SystemExit(f"Cannot read evaluation status for {run}: {exc}") from exc
    print(json.dumps({"run": run.name, "problems": len(ids), "complete": counts["completed"] == len(ids),
                      "status": counts}, indent=2))


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", title="commands")

    p = sub.add_parser("verify-one", help="verify one prepared expert replay")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--label", choices=("package",), default="package")
    p.set_defaults(func=_verify_one)

    p = sub.add_parser("replay-package", help="verify expert trajectories in an archive")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True, help="the mounted asset package")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--problems", nargs="+", help="problem ids (default: all)")
    p.add_argument("--benchmark-config", action="extend", nargs="+",
                   help="TRACK=collection.json for packages without certificate/benchmark.json")
    p.add_argument("--workers", type=_positive_int, default=4)
    p.add_argument("--verify-workers", type=_positive_int,
                   help="CPU full-verify concurrency (default: --workers); render concurrency stays --workers")
    p.add_argument("--skip-render", action="store_true")
    for flag in ("--physics-python", "--render-python", "--export-python"):
        p.add_argument(flag)
    p.set_defaults(func=_replay_package)

    p = sub.add_parser("check-render", help="check native rendering libraries and GPU discovery without Kit")
    p.set_defaults(func=_check_render)

    p = sub.add_parser("check-policy", help="test one OpenPI inference without assets or a simulator")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=19600)
    p.add_argument("--replan-steps", type=_positive_int)
    p.add_argument("--timeout", type=_positive_int, default=120)
    p.add_argument("--allow-custom-cameras", action="store_true", help="test diagnostic camera sets")
    p.set_defaults(func=_check_policy)

    for name, func in (("evaluate", _evaluate), ("evaluate-one", _evaluate_one)):
        p = sub.add_parser(name, help="closed-loop evaluation of a websocket policy"
                           if name == "evaluate" else "one problem of evaluate, in this process")
        p.add_argument("--package", type=Path, required=True)
        p.add_argument("--bundle", type=Path, required=True, help="the mounted asset package")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--host", default="127.0.0.1", help="policy server host or ws:// URI")
        p.add_argument("--port", type=int)
        p.add_argument("--policy-name", help="Declared policy or experiment name for resume and aggregation")
        p.add_argument("--checkpoint-id", help="Declared model checkpoint identifier or digest")
        p.add_argument("--normalization-id", help="Declared normalization statistics identifier or digest")
        p.add_argument("--replan-steps", type=_positive_int, help="default: metadata recommended_replan_steps, else 5")
        p.add_argument("--render-profile", choices=("v125_exact", "legacy"), default="v125_exact")
        p.add_argument("--inference-timeout-s", type=float, default=120.0)
        p.add_argument("--connect-timeout-s", type=float, default=300.0)
        p.add_argument("--ik-validation-profile", choices=("legacy", "strict"), default="legacy",
                       help="legacy as the formal evaluator's manifest; strict for diagnostics only")
        p.add_argument("--benchmark-config", action="extend", nargs="+",
                       help="TRACK=collection.json for packages without certificate/benchmark.json")
        from long_horizon_vla.benchmark.instructions import add_cli_arguments
        add_cli_arguments(p)
        p.add_argument("--opaque-episode-id", action="store_true",
                       help="send a fresh session ID to the policy; changes ID-dependent policy seeds")
        p.add_argument("--self-collision-precheck", action="store_true",
                       help="opt-in agent protocol (separate evaluation_protocol): reject a command whose "
                            "joint path self-collides, hold the measured pose and send the policy "
                            "robot-only action_feedback; runtime self-collision monitoring is unchanged")
        if name == "evaluate":
            p.add_argument("--problems", nargs="+", help="problem ids (default: all)")
            p.add_argument("--workers", type=_positive_int, default=1)
            p.add_argument("--stall-timeout-s", type=_nonnegative_int, default=900,
                           help="stop a worker after this many seconds without progress (default 900, 0 disables)")
        else:
            p.add_argument("--problem", required=True)
            p.add_argument("--expected-policy-digest", help=argparse.SUPPRESS)
        p.set_defaults(func=func)

    p = sub.add_parser("replay-render-one", help="render one replay view, bound as the evaluator (replay-package)")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True, help="a fresh evaluator asset runtime directory")
    for flag in ("--physics-python", "--render-python", "--export-python"):
        p.add_argument(flag)
    p.set_defaults(func=_replay_render_one)

    p = sub.add_parser("render-stage", help="run one step of a packaged replay render")
    for flag in ("--run-dir", "--candidate", "--attempt"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--stage", choices=("produce", "check"), required=True)
    p.set_defaults(func=_render_stage)

    p = sub.add_parser("restore-one", help="restore and check a task on CPU")
    for flag in ("--package", "--dataset-root", "--bundle", "--runtime-root", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--problem", required=True)
    p.set_defaults(func=_restore_one)

    p = sub.add_parser("audit-assets", help="check assets without launching the simulator")
    p.add_argument("--packages", nargs="+", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--workers", type=_positive_int, default=4)
    p.set_defaults(func=_audit_assets)

    p = sub.add_parser("audit", help="check task files, paths and checksums")
    p.add_argument("--package", type=Path, required=True)
    p.set_defaults(func=_audit)

    p = sub.add_parser("status", help="show progress for the latest evaluate request")
    p.add_argument("--run-dir", type=Path, required=True)
    p.set_defaults(func=_status)

    args = parser.parse_args(argv)
    if args.command in {"evaluate", "evaluate-one"}:
        from long_horizon_vla.benchmark.instructions import select_release
        select_release(args)
    if args.command in {"evaluate-one", "replay-render-one"}:
        _require_isaac_eula()
    args.func(args)


if __name__ == "__main__":
    main()
