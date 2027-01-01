"""CPU-only tests of worker startup, protocol errors and local artifact handling."""
import json
from tempfile import TemporaryDirectory
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.dummy_policy.server import metadata
from long_horizon_vla.benchmark import policy_eval
from long_horizon_vla.common import kit_experience
from long_horizon_vla.common.private_cache import private_cache, cache_file
from long_horizon_vla.runtime.policy_client import PolicyError, PolicySession, validate_reference_metadata
from nav2manip_score import cli as scorer
from tools import momanip_benchmark as cli


@pytest.fixture
def private_parent():
    # The system temp directory may be shared and lack a sticky bit.
    with TemporaryDirectory(dir=Path.home()) as folder:
        yield Path(folder)


def test_cache_private_and_reusable(private_parent, monkeypatch):
    tmp_path = private_parent
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = private_cache("test")
    assert root == tmp_path / "nav2manip/test"
    assert root.stat().st_mode & 0o777 == 0o700
    assert private_cache("test") == root
    cache_file(root, "library").write_bytes(b"test")
    assert cache_file(root, "library").read_bytes() == b"test"
    (root / "alias").symlink_to(root / "library")
    with pytest.raises(PermissionError):
        cache_file(root, "alias")
    (root.parent / "link").symlink_to(root)
    with pytest.raises(PermissionError):
        private_cache("link")
    writable = root / "shared"
    writable.mkdir()
    writable.chmod(0o777)
    with pytest.raises(PermissionError):
        private_cache("other", writable / "child")
    root.chmod(0o770)
    with pytest.raises(PermissionError):
        private_cache("test")


def test_remote_urdf_is_only_a_label(tmp_path):
    from long_horizon_vla.utils import momanip_eval_assets as assets

    binding = {"bundle": str(tmp_path), "galbot_asset_profile": "g1_v230_a25"}
    urdf = tmp_path / assets.robot_profile(binding["galbot_asset_profile"]).urdf
    urdf.parent.mkdir(parents=True)
    urdf.write_text("<robot/>")
    meta = dict(metadata(), runtime_urdf_sha256=assets.digest(urdf))
    assets.validate_policy_assets(meta, binding)
    meta["runtime_urdf_path"] = "/remote/robot.urdf"
    policy_eval.check_metadata(meta, 5)
    assets.validate_policy_assets(meta, binding)
    with pytest.raises(ValueError, match="URDF hash"):
        assets.validate_policy_assets(dict(meta, runtime_urdf_sha256="0" * 64), binding)
    del meta["runtime_urdf_sha256"]
    with pytest.raises(policy_eval.PolicyError, match="runtime_urdf_sha256"):
        policy_eval.check_metadata(meta, 5)


@pytest.mark.parametrize("options", [
    {"model_state_schema": ""}, {"image_keys": []}, {"image_keys": ["unavailable"]},
    {"accepts_native_image_size": False, "image_size": None}, {"runtime_urdf_sha256": "x" * 64},
])
def test_preflight_and_evaluator_reject_bad_metadata(options):
    meta = dict(metadata(), **options)
    with pytest.raises(PolicyError):
        validate_reference_metadata(meta, 5)
    with pytest.raises(policy_eval.PolicyError):
        policy_eval.check_metadata(meta, 5)


def test_preflight_requires_initial_audit():
    client = SimpleNamespace(metadata=metadata(), infer=lambda req: {"actions": np.zeros((5, 11))})
    with PolicySession(client, instruction="pick", episode_id="test", reference_check=True) as session:
        with pytest.raises(PolicyError, match="state_audit"):
            session.step(np.zeros(22), {k: np.zeros((2, 3, 3), np.uint8) for k in session.image_keys})


def test_worker_requires_explicit_prompt_and_isaac_consent(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    args = ["--package", str(tmp_path), "--bundle", "assets", "--out", str(tmp_path / "out"),
            "--problems", "p"]
    with pytest.raises(SystemExit, match="--instructions"):
        cli.main(["evaluate", *args])
    cli.bconfig.write_json(tmp_path / "problems/p/problem.json", {"target": {"language_instruction": "pick"}})
    for command in (["evaluate", "--instructions", "sealed"], ["replay-package"]):
        with pytest.raises(SystemExit, match="OMNI_KIT_ACCEPT_EULA"):
            cli.main([*command, *args])
    assert not (tmp_path / "out").exists()


def test_worker_is_noninteractive_and_respects_visible_devices(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    job = [sys.executable, "-c", "import os, sys; print(os.environ['CUDA_VISIBLE_DEVICES'], repr(sys.stdin.read()))"]
    log = tmp_path / "log"
    assert cli._run_pool([(job, log)], 1, one_gpu=True) == [0]
    assert log.read_text().strip() == "3 ''"


def test_kit_cleanup_before_process_exit(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"local")
    monkeypatch.setattr(kit_experience, "distribution", lambda _: SimpleNamespace(locate_file=lambda _: source))
    monkeypatch.setattr(kit_experience, "configure", lambda b: b)
    folder = kit_experience.prepare({"experience": str(kit_experience.DEFAULT)})
    assert Path(folder.name).is_dir()
    kit_experience.cleanup_pending()
    kit_experience.cleanup_pending()
    assert not Path(folder.name).exists()


@pytest.mark.parametrize("case", ["initial", "control_dt", "ik_validation_profile", "render_profile",
                                  "replan_steps", "max_steps", "steps", "reference"])
def test_scorer_checks_protocol_and_certificate(case, example, tmp_path):
    row = example(True)
    if case == "initial":
        row["initial"]["ok"] = False
    elif case == "steps":
        row["steps"] = row["benchmark_metrics"]["completion"]["steps"] = 2401
    elif case != "reference":
        row["protocol"][case] = 0
    path = tmp_path / "result.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        scorer.read_result(path, "p", "seen", "long", row, reference_m=5 if case == "reference" else 4)


def test_evaluate_rejects_invalid_server_before_world_build(tmp_path, monkeypatch):
    from long_horizon_vla.agent import policy
    from long_horizon_vla.benchmark import evalworld

    meta = metadata()
    del meta["model_state_schema"]
    closed = []
    client = SimpleNamespace(metadata=meta, close=lambda: closed.append(True))
    monkeypatch.setattr(policy, "WebsocketPolicyClient", lambda *a, **kw: client)
    monkeypatch.setattr(evalworld, "bind", lambda *a, **kw: pytest.fail("bound assets before handshake"))
    cli.bconfig.write_json(tmp_path / "problems/p/problem.json",
                           {"track": "short", "target": {"language_instruction": "Pick up"}})
    result = policy_eval.evaluate_problem(
        tmp_path, "p", bundle=tmp_path, out=tmp_path / "out", host="localhost", port=1234,
        replan_steps=None, render_profile_name="v125_exact", inference_timeout_s=1,
        connect_timeout_s=1, benchmark_configs={})
    assert result["status"] == "policy_error"
    assert "model_state_schema" in result["error"]
    assert result["environment"]["packages"]["numpy"] == np.__version__
    assert closed == [True]


def test_stalled_evaluation_without_verdict_is_incomplete(tmp_path, monkeypatch, capsys):
    # Exercise the real CLI, pool and heartbeat writer with a CPU stand-in for Kit.
    worker = tmp_path / "worker.py"
    worker.write_text("""
import time
from long_horizon_vla.benchmark import policy_eval
policy_eval.STACK_DUMP_AFTER_S = 0.2
policy_eval.report_progress('rollout', 12, force=True)
time.sleep(12)
""")
    out = tmp_path / "out"
    cli.bconfig.write_json(tmp_path / "problems/p/problem.json", {"target": {"language_instruction": "Pick up"}})
    monkeypatch.setattr(cli, "__file__", str(worker))
    monkeypatch.setattr(cli, "_require_isaac_eula", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PYTHONPATH", str(cli.PROJECT / "src"))
    monkeypatch.delenv(policy_eval.PROGRESS_ENV, raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "--package", str(tmp_path), "--bundle", "assets", "--out", str(out),
                  "--instructions", "sealed", "--problems", "p", "--stall-timeout-s", "2"])
    assert exc.value.code == 1
    assert "stage=rollout step=12" in capsys.readouterr().err
    assert "Evaluation stalled" in (out / "logs/evaluate_p.log").read_text()
    assert "worker.py" in (out / "logs/evaluate_p.progress.json.stacks.txt").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert not summary["complete"] and summary["no_verdict"] == ["p"]
    assert not (out / "problems/p/result.json").exists()


def test_stall_is_per_worker_and_does_not_limit_total_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,4")
    monkeypatch.setenv(policy_eval.PROGRESS_ENV, str(tmp_path / "shared"))
    active = """
import json, os, time, pathlib
f = pathlib.Path(os.environ["MOMANIP_EVAL_PROGRESS_FILE"])
for step in range(16):
    f.write_text(json.dumps(dict(pid=os.getpid(), stage="rollout", step=step)))
    time.sleep(0.12)
print(os.environ['CUDA_VISIBLE_DEVICES'])
"""
    jobs = [([sys.executable, "-c", code], tmp_path / name)
            for code, name in [(active, "active.log"), ("import time; time.sleep(10)", "stuck.log")]]
    assert cli._run_pool(jobs, 2, one_gpu=True, stall_timeout_s=1) == [0, 124]
    assert (tmp_path / "active.log").read_text().strip() in {"2", "4"}
    assert (tmp_path / "active.progress.json").exists() and not (tmp_path / "shared").exists()
    assert "stage=startup" in (tmp_path / "stuck.log").read_text()


def test_watchdog_keeps_result_if_teardown_stalls(tmp_path, monkeypatch):
    progress = tmp_path / "custom.json"
    monkeypatch.setenv(policy_eval.PROGRESS_ENV, str(progress))
    worker = """
import json, os, pathlib, time
p = pathlib.Path(os.environ['MOMANIP_EVAL_PROGRESS_FILE'])
p.write_text(json.dumps(dict(pid=os.getpid(), stage='finishing')))
p.with_name('result.json').write_text('{"status":"completed"}')
time.sleep(10)
"""
    jobs = [([sys.executable, "-c", worker], tmp_path / "worker.log")]
    assert cli._run_pool(jobs, 1, stall_timeout_s=1) == [124]
    assert "stage=finishing" in (tmp_path / "worker.log").read_text()
    assert (tmp_path / "result.json").read_text() == '{"status":"completed"}'


@pytest.mark.parametrize("mode, sig", [("pool", "SIGTERM"), ("pool", "SIGINT"),
                                       ("no_timeout", "SIGTERM"), ("standalone", "SIGTERM"),
                                       ("model", "SIGTERM")])
def test_cancelling_launcher_reaps_workers(tmp_path, mode, sig):
    import os
    import signal
    import subprocess
    import time

    launcher = """
import os, sys, threading
from pathlib import Path
from tools.momanip_benchmark import _run_pool
from long_horizon_vla.utils.momanip_eval_watchdog import run_episode, run_with_watchdog
root, mode = Path(sys.argv[1]), sys.argv[2]
worker = '''import os, sys, time, pathlib
pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(20)
'''
jobs = [([sys.executable, "-c", worker, str(root / f"{i}.pid")], root / f"{i}.log") for i in range(3)]
if mode == "model":
    run_with_watchdog(jobs[0][0], root, startup_timeout_s=900, stall_timeout_s=900)
elif mode == "standalone":
    with jobs[0][1].open("wb") as log:
        run_episode(jobs[0][0], cwd=root, env=os.environ, stream=log, progress=root / "progress",
                    timeout_s=900, cancelled=threading.Event())
else:
    _run_pool(jobs, 2, stall_timeout_s=0 if mode == "no_timeout" else 900)
"""
    count = 1 if mode in ("model", "standalone") else 2
    proc = subprocess.Popen([sys.executable, "-c", launcher, str(tmp_path), mode],
                            start_new_session=True, cwd=cli.PROJECT)
    try:
        paths = [tmp_path / f"{i}.pid" for i in range(count)]
        deadline = time.monotonic() + 15
        while not all(p.exists() and p.stat().st_size for p in paths):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        workers = [int(p.read_text()) for p in paths]
        assert all(os.getpgid(pid) == pid for pid in workers)
        signum = getattr(signal, sig)
        os.killpg(proc.pid, signum)
        assert proc.wait(timeout=4) == 128 + signum
        assert not (tmp_path / "2.pid").exists()
        for pid in workers:
            with pytest.raises(ProcessLookupError):
                os.killpg(pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for path in tmp_path.glob("*.pid"):
            if path.stat().st_size:
                try:
                    os.killpg(int(path.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize("missing", ["libGLU.so.1", "libOpenGL.so.0", "libvulkan.so.1", "GPU", None])
def test_render_preflight_checks_native_libraries_and_real_device_lines(monkeypatch, missing, capsys):
    import ctypes

    def load(name):
        if name == missing:
            raise OSError("library missing")

    monkeypatch.setattr(ctypes, "CDLL", load)
    listing = "init error: no drivers" if missing == "GPU" else "GPU 0: NVIDIA RTX (UUID: GPU-1234)"
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=listing))
    if missing:
        with pytest.raises(SystemExit, match=missing):
            cli.main(["check-render"])
    else:
        cli.main(["check-render"])
        assert "GPU 0:" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [False, True])
def test_extra_and_missing_views_are_diagnostic_only(extra):
    meta = metadata()
    if extra:
        meta["image_keys"].append("observation.rgbs.camera_front_head_right_rgb")
    else:
        meta["image_keys"].pop()
    with pytest.raises(policy_eval.PolicyError, match="wrist RGB"):
        policy_eval.check_metadata(meta, 5)
    policy_eval.check_metadata(meta, 5, paper=False)


def test_opaque_ids_cannot_resume_with_original_ids(example, tmp_path, write_result):
    row = dict(example(True), opaque_episode_id=True, policy_episode_id="session")
    write_result(tmp_path / "problems/p/result.json", row)
    policy_eval.check_resume_protocol(tmp_path, ["p"], opaque_episode_id=True)
    with pytest.raises(ValueError, match="ID mode"):
        policy_eval.check_resume_protocol(tmp_path, ["p"], opaque_episode_id=False)


def test_resume_rejects_changed_server_before_loading_assets(tmp_path, monkeypatch):
    from long_horizon_vla.agent import policy
    from long_horizon_vla.benchmark import evalworld

    client = SimpleNamespace(metadata=metadata(), close=lambda: None)
    monkeypatch.setattr(policy, "WebsocketPolicyClient", lambda *a, **kw: client)
    monkeypatch.setattr(evalworld, "bind", lambda *a, **kw: pytest.fail("bound assets on mismatch"))
    cli.bconfig.write_json(tmp_path / "problems/p/problem.json",
                           {"track": "short", "target": {"language_instruction": "Pick up"}})
    result = policy_eval.evaluate_problem(
        tmp_path, "p", bundle=tmp_path, out=tmp_path / "out", host="localhost", port=1234,
        replan_steps=None, render_profile_name="v125_exact", inference_timeout_s=1,
        connect_timeout_s=1, benchmark_configs={}, expected_policy_digest="d" * 64)
    assert result["status"] == "policy_error"
    assert "Server metadata differs" in result["error"]
