"""Check the boundary between online cameras and the expert render subprocess."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from long_horizon_vla.app.render.momanip import offline_render_app
from long_horizon_vla.benchmark import render
from tools import oss_audit


def test_online_policy_does_not_import_offline_writer():
    # Walk deferred imports too, including the native-background task branch.
    spec = oss_audit.config()
    spec.update(entries=[], dynamic={"long_horizon_vla.benchmark.policy_eval": "policy"})
    reached, _, _ = oss_audit.walk(spec)
    modules = set(reached.values())
    package = offline_render_app.__package__
    assert f"{package}.snapshot_renderer" in modules
    assert f"{package}.camera_projection" in modules
    assert modules.isdisjoint({
        offline_render_app.__name__,
        f"{package}._offline_render_runtime",
        f"{package}.local_video",
    })


def test_offline_render_help_needs_only_stdlib(tmp_path):
    result = subprocess.run(
        [sys.executable, "-S", "-m", offline_render_app.__name__, "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(oss_audit.SRC),
             "MOMANIP_RENDER_DIRECTORY_METADATA_CACHE": "1"},
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert "--sim-run-root" in result.stdout


def test_certificate_render_startup(tmp_path, monkeypatch):
    calls = []
    package = offline_render_app.__package__
    monkeypatch.setitem(
        sys.modules, f"{package}.directory_metadata_cache",
        SimpleNamespace(enable_directory_metadata_cache=lambda: calls.append("cache")),
    )
    monkeypatch.setitem(
        sys.modules, f"{package}._offline_render_runtime", SimpleNamespace(run=calls.append),
    )
    # Exercise the real dispatch and parser without launching physics or Isaac.
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "certify.json").write_text("{}")
    (candidate / "candidate.json").write_text('{"scene": "test"}')

    def fake_stage(argv, log, timeout, **kwargs):
        if argv[0] == "renderer":
            assert argv[1:3] == ["-m", offline_render_app.__name__]
            offline_render_app.main(list(map(str, argv[3:])))
        elif argv[0] == "physics":
            stage = argv[argv.index("--stage") + 1]
            payload = {"passed": True, "sim_run_root": "sim", "head_first_frame": {"ok": True}}
            (log.parent / f"{stage}.json").write_text(json.dumps(payload))

    monkeypatch.setattr(render, "_run", fake_stage)
    result = render.render_candidate(
        tmp_path, tmp_path, candidate, physics_python="physics",
        render_python="renderer", export_python="export",
    )
    assert result["passed"], result.get("traceback")
    assert calls[:-1] == ["cache"]
    args = calls[-1]
    assert args.record_fps == 20 and args.record_depth and args.record_segmentation
    assert args.sim_run_root == "sim" and Path(args.shard_path).name == "shard"
    assert Path(args.producer_done_file).read_text().strip() == "0"

    config_path = Path(offline_render_app.__file__).parent / args.offline_render_config
    config = json.loads(config_path.read_text())
    event_path = oss_audit.SRC / "long_horizon_vla" / "config" / config["event_config_path"]
    assert event_path.is_file(), f"Missing default render event config: {event_path}"


def test_recording_and_export_do_not_import_dataset_services():
    spec = oss_audit.config()
    removed = {"envflow", "galbot_dataset_utils", "lerobot"}
    spec.update(entries=[], watched=list(removed), dynamic={
        offline_render_app.__name__: "local renderer",
        "long_horizon_vla.app.datagen.export_episode_native_dataset": "local export",
        "long_horizon_vla.benchmark.render": "producer",
    })
    _, _, external = oss_audit.walk(spec)
    assert removed.isdisjoint(external)


def test_offline_cli_rejects_remote_shards():
    import pytest

    with pytest.raises(SystemExit):
        offline_render_app._parse_args(["--sim-run-root", "sim", "--shard-path", "test?mode=remote"])
