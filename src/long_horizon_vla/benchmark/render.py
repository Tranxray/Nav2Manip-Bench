"""Replay a certified problem, render its pre-command snapshots, then verify.

The producer records the evaluator's actual 40 Hz commands and every second
snapshot. Recording must preserve every state in the certificate and rest tail.
An isolated renderer writes four camera streams. A separate exporter publishes
a one-episode dataset, which a fresh evaluator restores for the S0 comparison.

A render passes when its media are faithful: the recorded execution is
bitwise the certificate (``produce``) and the head first frame is readable.
Whether the rendered dataset restores the certificate S0 exactly is recorded
separately (``dataset_exact``); only an exact one replaces the problem dataset
in the package, so the evaluation standard is unchanged.

Every attempt keeps its own directory under ``<candidate>/render/``; ``render.json``
names the attempt that passed. Failures are recorded and never edited into
success. Rendering does not affect solvability: the package falls back to the
unrendered problem dataset and lists the failure in the audit.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark import config as bconfig
from long_horizon_vla.benchmark import evalworld
from long_horizon_vla.benchmark import state_io

# Local recording and export have their own cache version.
RENDER_VERSION = "benchmark_render_v7"
RECORD_DT = 0.05
RENDER_FPS = 20
HEAD_VIDEO_HINTS = ("head", "front_head")


def produce(run_dir: Path, candidate: Path, attempt: Path) -> dict[str, Any]:
    from long_horizon_vla.benchmark import certify as cert_mod
    from long_horizon_vla.env.recording import record_episode

    record = bconfig.read_json(candidate / "candidate.json")
    cert = bconfig.read_json(candidate / "certify.json")
    bench = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")["benchmark"]
    commands = state_io.load_commands(candidate / "certificate")
    reference = state_io.load_trace(candidate / "certificate" / "trace.npz")
    prepared = bconfig.read_json(run_dir / "prepared.json")
    external_root = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json").get("n3_external_assets_root")
    binding = evalworld.bind(candidate / "dataset", bundle=Path(prepared["asset_bundle_root"]),
                             runtime=attempt / "eval_runtime", scene=record["scene"], split=prepared.get("split"),
                             external_n3_assets_root=(Path(external_root) if external_root else None))
    world = evalworld.build(binding, candidate / "dataset", seed=record["seed"],
                            max_steps=cert_mod._steps_limit(bench, len(commands), 0.025))
    sim_root = attempt / "sim"
    result: dict[str, Any] = {"key": record["key"]}
    try:
        evalworld.restore(world, seed=record["seed"])
        initial = cert_mod._initial_record(world)
        result["initial_state_sha256_match"] = initial["state_sha256"] == cert["initial_state_sha256"]
        with record_episode(world, sim_root, record_dt=RECORD_DT) as capture:
            execution = evalworld.execute(
                world, commands, violation_thresholds=bench["violations"],
                cylinder_rules=evalworld.cylinder_rules(bench),
                on_command=capture, **cert_mod.rest_arguments(bench),
            )
        result["replay"] = cert_mod.compare_traces(reference, execution, 0.0)
        result["replay"].update(success=execution.success, steps=execution.steps,
                                violated=execution.violations["violated"])
        result["tail"] = tail_replay(candidate, cert, execution)
        result["sim_run_root"] = str(sim_root)
        result["episode_id"] = str(world.env.episode_id)
    finally:
        world.env.close()
    result["passed"] = bool(result["initial_state_sha256_match"]
                            and result["replay"]["bitwise_identical"] and result["replay"]["success"]
                            and result["tail"]["identical"])
    return result


def tail_replay(candidate: Path, cert: dict[str, Any], execution) -> dict[str, Any]:
    """The rendered tail against the certificate's, bit for bit (none: both empty)."""
    stored = cert.get("tail") or {}
    if not stored.get("trace_sha256"):
        return {"identical": execution.tail is None, "steps": 0 if execution.tail is None
                else execution.tail["steps"]}
    if execution.tail is None:
        return {"identical": False, "steps": 0, "reason": "tail_not_executed"}
    reference = state_io.load_trace(candidate / "certificate" / "tail_trace.npz")
    ran = execution.tail
    identical = bool(reference["qpos"].shape == ran["trace_qpos"].shape
                     and np.array_equal(reference["qpos"], ran["trace_qpos"])
                     and np.array_equal(reference["qvel"], ran["trace_qvel"])
                     and np.array_equal(reference["time"], ran["trace_time"]))
    return {"identical": identical, "steps": ran["steps"], "ok": ran["ok"], "reason": ran["reason"]}


def check(run_dir: Path, candidate: Path, dataset: Path, attempt: Path) -> dict[str, Any]:
    """Evaluator restore from the rendered dataset against the certificate S0."""
    from long_horizon_vla.benchmark import certify as cert_mod

    record = bconfig.read_json(candidate / "candidate.json")
    cert = bconfig.read_json(candidate / "certify.json")
    prepared = bconfig.read_json(run_dir / "prepared.json")
    bench = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")["benchmark"]
    directory = candidate / "certificate"
    stored_state, stored_model, _, _ = state_io.load_state(directory / "initial_state")
    commands = state_io.load_commands(directory)
    external_root = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json").get("n3_external_assets_root")
    binding = evalworld.bind(dataset, bundle=Path(prepared["asset_bundle_root"]),
                             runtime=attempt / "check_runtime", scene=record["scene"], split=prepared.get("split"),
                             external_n3_assets_root=(Path(external_root) if external_root else None))
    world = evalworld.build(binding, dataset, seed=record["seed"],
                            max_steps=cert_mod._steps_limit(bench, len(commands), 0.025))
    try:
        _, _, frame = evalworld.restore(world, seed=record["seed"])
        initial = cert_mod._initial_record(world)
        result: dict[str, Any] = {
            "restore_frame": int(frame),
            "initial_state_sha256_match": initial["state_sha256"] == cert["initial_state_sha256"],
            "initial_state_bitwise": bool(np.array_equal(initial["state"], stored_state)),
            "model_state_match": all(np.array_equal(initial["model_state"][k], v)
                                     for k, v in stored_model.items())}
        result["model_state_diffs"] = model_state_diffs(initial["model_state"], stored_model)
        shapes_ok = (initial["state"].shape == stored_state.shape
                     and all(d.get("max_abs_diff") is not None for d in result["model_state_diffs"].values()))
        accepted = result["initial_state_bitwise"] and result["model_state_match"]
        if not accepted and shapes_ok:
            diff = np.abs(initial["state"] - stored_state)
            result["max_state_abs_diff"] = float(diff.max())
            result["state_diff_indices"] = np.flatnonzero(diff > 0)[:32].tolist()
            # Same acceptance as a fresh-process verify: replay the
            # certificate from what the evaluator restores.
            tolerance = float(bench["certificate"]["replay_joint_tolerance"])
            execution = evalworld.execute(world, commands, violation_thresholds=bench["violations"],
                                          cylinder_rules=evalworld.cylinder_rules(bench))
            replay = cert_mod.compare_traces(
                state_io.load_trace(directory / "trace.npz"), execution, tolerance)
            replay.update(success=execution.success, steps=execution.steps,
                          violated=execution.violations["violated"])
            result["replay"] = replay
            accepted = bool(replay["ok"] and execution.success and not replay["violated"])
    finally:
        world.env.close()
    result["passed"] = bool(accepted)
    return result


def restore_probe(run_dir: Path, candidate: Path, attempt: Path, out_dir: Path) -> dict[str, Any]:
    """Diagnostic for rendered_dataset_restore_mismatch (never read by selection).

    Builds the evaluator world from the problem dataset and from the rendered
    dataset and records, per world, the robot base link body_pos rows left by
    initialize and after two restores (exact hex), plus the integration state.
    Writes ``out_dir/<key>.json``; nothing is written into the candidate.
    """
    from long_horizon_vla.benchmark import certify as cert_mod
    from long_horizon_vla.benchmark import runtime as rt

    record = bconfig.read_json(candidate / "candidate.json")
    prepared = bconfig.read_json(run_dir / "prepared.json")
    bench = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")["benchmark"]
    commands = state_io.load_commands(candidate / "certificate")
    out: dict[str, Any] = {"key": record["key"], "attempt": str(attempt)}
    external_root = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json").get("n3_external_assets_root")
    for label, dataset in (("problem", candidate / "dataset"), ("rendered", attempt / "dataset")):
        binding = evalworld.bind(dataset, bundle=Path(prepared["asset_bundle_root"]),
                                 runtime=out_dir / f"{record['key']}-{label}", scene=record["scene"], split=prepared.get("split"),
                                 external_n3_assets_root=(Path(external_root) if external_root else None))
        world = evalworld.build(binding, dataset, seed=record["seed"],
                                max_steps=cert_mod._steps_limit(bench, len(commands), 0.025))
        try:
            row: dict[str, Any] = {"restores": []}
            for index in range(2):
                evalworld.restore(world, seed=record["seed"])
                # The simulator exists only after the first reset (initialize).
                sim, model, _ = rt._mj(world.env)
                if index == 0:
                    captured = getattr(sim, "_initial_robot_base_offsets", None) or (None, {})
                    ids = sorted(captured[1])
                    row.update(base_body_ids=ids, initialize_rows={
                        i: [float(v).hex() for v in captured[1][i]] for i in ids})
                row["restores"].append({
                    "body_pos": {i: [float(v).hex() for v in model.body_pos[i]] for i in ids},
                    "state_sha256": rt.sha256_array(evalworld.integration_state(world.env)),
                    "body_pos_sha256": rt.sha256_array(model.body_pos)})
            row["metadata"] = state_io.json_safe(evalworld.read_metadata(dataset))
        finally:
            world.env.close()
        out[label] = row
    a, b = out["problem"], out["rendered"]
    out["initialize_rows_equal"] = a["initialize_rows"] == b["initialize_rows"]
    out["restored_body_pos_equal"] = a["restores"][0]["body_pos"] == b["restores"][0]["body_pos"]
    out["state_equal"] = a["restores"][0]["state_sha256"] == b["restores"][0]["state_sha256"]
    out["metadata_diff_keys"] = sorted(k for k in set(a["metadata"]) | set(b["metadata"])
                                       if a["metadata"].get(k) != b["metadata"].get(k))
    bconfig.write_json(out_dir / f"{record['key']}.json", out)
    return out


def model_state_diffs(current: dict[str, np.ndarray], stored: dict[str, np.ndarray]) -> dict[str, Any]:
    """Per model field: max absolute difference and the first differing rows."""
    out: dict[str, Any] = {}
    for name, value in stored.items():
        other = current.get(name)
        if other is None or np.shape(other) != np.shape(value):
            out[name] = {"max_abs_diff": None, "reason": "missing_or_shape"}
            continue
        if np.array_equal(other, value):
            continue
        diff = np.abs(np.asarray(other, dtype=float) - np.asarray(value, dtype=float))
        rows = diff.reshape(diff.shape[0], -1).max(axis=1) if diff.ndim > 1 else diff
        out[name] = {"max_abs_diff": float(diff.max()), "rows": np.flatnonzero(rows > 0)[:16].tolist()}
    return out


def head_videos(dataset: Path) -> tuple[list[Path], list[Path]]:
    """(all videos, head RGB videos) of a dataset, judged by the path inside the dataset only.

    A parent directory name containing "depth" must not hide an RGB video.
    """
    videos = sorted(p for p in (Path(dataset) / "videos").rglob("*.mp4"))
    inside = {p: p.relative_to(dataset).as_posix() for p in videos}
    heads = [p for p in videos if any(h in inside[p] for h in HEAD_VIDEO_HINTS)
             and "depth" not in inside[p] and "seg" not in inside[p]]
    return videos, heads


def head_first_frame(dataset: Path, out: Path) -> dict[str, Any]:
    import cv2

    videos, heads = head_videos(dataset)
    if not heads:
        return {"ok": False, "reason": "no_head_video", "videos": [p.relative_to(dataset).as_posix()
                                                                    for p in videos]}
    capture = cv2.VideoCapture(str(heads[0]))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return {"ok": False, "reason": "unreadable_head_video", "video": heads[0].name}
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    return {"ok": True, "video": heads[0].relative_to(dataset).as_posix(), "shape": list(frame.shape)}


class RenderStalled(RuntimeError):
    """The offline render wrote no new frame for the stall limit."""


def _newest_change(root: Path) -> float:
    """Latest mtime of ``root`` and its directories: a new frame file changes its directory."""
    newest = 0.0
    for directory, _, _ in os.walk(root):
        try:
            newest = max(newest, os.stat(directory).st_mtime)
        except FileNotFoundError:
            pass
    return newest


def _run(argv: list[str], log: Path, timeout: float, *, frames: Path | None = None,
         stall_s: float | None = None, poll_s: float = 15.0) -> None:
    """Stop a render if it fails to produce a frame within the stall timeout."""
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    with log.open("ab") as handle:
        handle.write(f"\n$ {' '.join(map(str, argv))}\n".encode())
        handle.flush()
        if frames is None or stall_s is None:
            subprocess.run([str(a) for a in argv], stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout, env=env)
            return
        process = subprocess.Popen([str(a) for a in argv], stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        started = progressed = time.monotonic()
        seen = _newest_change(frames)
        try:
            while process.poll() is None:
                now = time.monotonic()
                change = _newest_change(frames)
                if change != seen:
                    seen, progressed = change, now
                if now - started > timeout:
                    raise subprocess.TimeoutExpired(argv, timeout)
                if now - progressed > stall_s:
                    raise RenderStalled(f"no new frame for {now - progressed:.0f} s "
                                        f"(limit {stall_s:.0f} s, after {now - started:.0f} s)")
                time.sleep(poll_s)
        except BaseException:
            # The renderer's own children (Kit) go with it.
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv)


def carry_external_n3(source: Path, rendered: Path) -> bool:
    """A problem's external N3 occluder declaration onto its rendered episode; whether there was one.

    Like ``carry_evaluation_cleanup``: a problem without the declaration (or
    without packaged metadata) leaves the rendered episode unchanged."""
    source_meta = Path(source) / "extras" / "episode_000000" / "ep_meta.json"
    external = (json.loads(source_meta.read_text(encoding="utf-8")).get("external_n3")
                if source_meta.is_file() else None)
    if not external:
        return False
    path = Path(rendered) / "extras" / "episode_000000" / "ep_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["external_n3"] = external
    bconfig.write_json(path, meta)
    return True


def carry_evaluation_cleanup(source: Path, rendered: Path) -> bool:
    """Copy the packaged cleanup binding so a rendered episode can be restored."""
    source_meta = Path(source) / "extras" / "episode_000000" / "ep_meta.json"
    cleanup = (json.loads(source_meta.read_text(encoding="utf-8")).get("evaluation_scene_cleanup")
               if source_meta.is_file() else None)
    if not cleanup:
        return False
    path = Path(rendered) / "extras" / "episode_000000" / "ep_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    recorded = (meta.get("episode_init") or {}).get("scene_cleanup") or {}
    if recorded.get("variant_id") != cleanup.get("variant_id"):
        raise ValueError(f"the rendered episode's cleanup variant {recorded.get('variant_id')} "
                         f"is not the packaged {cleanup.get('variant_id')}")
    meta["evaluation_scene_cleanup"] = cleanup
    bconfig.write_json(path, meta)
    return True


def render_verdict(produced: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
    """Media faithfulness (``passed``) and rendered dataset exactness, kept apart."""
    frame = check.get("head_first_frame") or {}
    exact = bool(check.get("initial_state_bitwise") and check.get("model_state_match"))
    verdict: dict[str, Any] = {
        "passed": bool(produced.get("passed") and frame.get("ok")),
        "dataset_exact": exact,
        "dataset_replay_accepted": bool(check.get("passed")),
    }
    if not frame.get("ok"):
        verdict["reason"] = f"head_first_frame: {frame.get('reason') or check.get('reason') or 'missing'}"
    if not exact:
        verdict["dataset_note"] = "rendered_dataset_restore_mismatch"
    return verdict


def certificate_binding(candidate: Path) -> dict[str, Any]:
    cert = bconfig.read_json(Path(candidate) / "certify.json")
    return {"certificate_version": cert.get("certificate_version"),
            "certificate_trace_sha256": cert.get("trace_sha256"),
            "certificate_tail_sha256": (cert.get("tail") or {}).get("trace_sha256")}


def render_current(render: dict[str, Any] | None, binding: dict[str, Any]) -> bool:
    """A render result counts only for this render version and this certificate."""
    return bool(render and render.get("version") == RENDER_VERSION
                and render.get("certificate_version") == binding["certificate_version"]
                and render.get("certificate_trace_sha256") == binding["certificate_trace_sha256"]
                and render.get("certificate_tail_sha256") == binding.get("certificate_tail_sha256"))


def render_candidate(project: Path, run_dir: Path, candidate: Path, *, physics_python: str,
                     render_python: str, export_python: str, timeout: float = 3600,
                     stall_s: float | None = None, render_retries: int = 0) -> dict[str, Any]:
    """Run the three stages for one certified candidate once per render version.

    A recorded result of the current RENDER_VERSION (passed or failed) is final.
    A result from an older render version is kept on disk (its attempt
    directory stays) and a new attempt is made; certificate execution is
    deterministic and its trace is checked bit for bit, so this never turns a
    physical failure into success.

    With ``stall_s``, an offline render that writes no new frame for that long is
    killed and rendered again from the same produced recording, at most
    ``render_retries`` times, each into a fresh shard; the stalled shards stay and
    ``render_stalls`` records them. Physics is not replayed for it.
    """
    final = candidate / "render.json"
    binding = certificate_binding(candidate)
    if final.is_file():
        previous = bconfig.read_json(final)
        if render_current(previous, binding):
            return previous
        # Another render version or another certificate: keep it, render anew.
        tag = (f"{previous.get('version')}-"
               f"{str(previous.get('certificate_trace_sha256') or 'nocert')[:12]}")
        superseded = candidate / "render" / f"superseded-{tag}.json"
        superseded.parent.mkdir(parents=True, exist_ok=True)
        if not superseded.exists():
            bconfig.write_json(superseded, previous)
    attempt = candidate / "render" / f"attempt-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    attempt.mkdir(parents=True)
    log = attempt / "render.log"
    tool = project / "tools" / "momanip_benchmark.py"
    result: dict[str, Any] = {"key": candidate.name, "version": RENDER_VERSION, **binding,
                              "attempt": attempt.relative_to(candidate).as_posix(), "passed": False}
    started = time.monotonic()
    try:
        _run([physics_python, "-u", tool, "render-stage", "--stage", "produce", "--run-dir", run_dir,
              "--candidate", candidate, "--attempt", attempt], log, timeout)
        produced = bconfig.read_json(attempt / "produce.json")
        result["produce"] = produced
        if not produced.get("passed"):
            raise RuntimeError(f"produce failed: {produced.get('reason') or produced.get('replay')}")
        sim_root = Path(produced["sim_run_root"])
        done = attempt / "producer.done"
        done.write_text("0\n")
        for retry in range(render_retries + 1):
            shard = attempt / ("shard" if retry == 0 else f"shard-retry{retry}")
            try:
                _run([render_python, "-m", "long_horizon_vla.app.render.momanip.offline_render_app",
                      "--sim-run-root", sim_root, "--record-fps", str(RENDER_FPS), "--record-depth",
                      "--record-segmentation", "--shard-path", shard, "--producer-done-file", done,
                      "--post-producer-completion-timeout-sec", "5"], log, timeout, frames=shard, stall_s=stall_s)
                break
            except RenderStalled as exc:
                result.setdefault("render_stalls", []).append(
                    {"shard": shard.relative_to(attempt).as_posix(), "reason": str(exc)})
                if retry == render_retries:
                    raise
                result["render_retry"] = retry + 1
        dataset = attempt / "dataset"
        record = bconfig.read_json(candidate / "candidate.json")
        _run([export_python, "-m", "long_horizon_vla.app.datagen.export_episode_native_dataset",
              "--shard-root", shard, "--output-root", dataset, "--sim-run-root", sim_root,
              "--scene-name", record["scene"], "--append", "--require-planner-commands",
              "--standalone-problems"], log, timeout)
        if carry_evaluation_cleanup(candidate / "dataset", dataset):
            result["evaluation_cleanup_carried"] = True
        carry_external_n3(candidate / "dataset", dataset)
        _run([physics_python, "-u", tool, "render-stage", "--stage", "check", "--run-dir", run_dir,
              "--candidate", candidate, "--attempt", attempt], log, timeout)
        result["check"] = bconfig.read_json(attempt / "check.json")
        result["head_first_frame"] = (bconfig.read_json(attempt / "check.json") or {}).get("head_first_frame")
        result["dataset"] = dataset.relative_to(candidate).as_posix()
        result.update(render_verdict(produced, result["check"]))
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"[:800]
        result["traceback"] = traceback.format_exc()
    result["wall_s"] = time.monotonic() - started
    bconfig.write_json(attempt / "result.json", result)
    bconfig.write_json(final, result)
    print(json.dumps({k: result.get(k) for k in ("key", "passed", "reason", "wall_s")}), flush=True)
    return result


def run_stage(run_dir: Path, candidate: Path, attempt: Path, stage: str) -> dict[str, Any]:
    """Body of one fresh process (``render-stage``); writes ``<stage>.json``."""
    try:
        if stage == "produce":
            result = produce(run_dir, candidate, attempt)
        elif stage == "third_person":
            from long_horizon_vla.benchmark import third_person
            result = third_person.render_video(run_dir, candidate, attempt)
        else:
            result = check(run_dir, candidate, attempt / "dataset", attempt)
            result["head_first_frame"] = head_first_frame(attempt / "dataset",
                                                          attempt / "head_first_frame.png")
    except Exception as exc:
        result = {"passed": False, "reason": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
    bconfig.write_json(attempt / f"{stage}.json", result)
    return result
