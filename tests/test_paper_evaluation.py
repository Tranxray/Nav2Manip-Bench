"""Offline checks for the evaluation CLI and paper scores."""
import json
from pathlib import Path

import pytest

from long_horizon_vla.benchmark import certify, package_replay, policy_eval, render
from nav2manip_score import cli as compare
from tools import momanip_benchmark as cli


@pytest.mark.parametrize("stage", ["produce", "check"])
def test_render_stage_dispatch(tmp_path, stage, monkeypatch):
    calls = []
    def run(*args):
        calls.append(args)
        return {"passed": True}
    monkeypatch.setattr(render, "run_stage", run)
    cli.main(["render-stage", "--stage", stage, "--run-dir", str(tmp_path),
              "--candidate", str(tmp_path / "candidate"), "--attempt", str(tmp_path / "attempt")])
    assert calls == [(tmp_path, tmp_path / "candidate", tmp_path / "attempt", stage)]


def test_render_child_uses_checkout(tmp_path, monkeypatch):
    import sys
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "child.log"
    render._run([sys.executable, "-c", "import long_horizon_vla.benchmark.render as r; print(r.__file__)"],
                log, 30)
    assert str(Path(render.__file__).resolve()) in log.read_text()


def test_restore_failure_is_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(certify, "restore_packaged", lambda *a, **kw: {"passed": False})
    with pytest.raises(SystemExit, match="1"):
        cli.main(["restore-one", "--package", "pkg", "--problem", "p", "--dataset-root", "data",
                  "--bundle", "assets", "--runtime-root", "runtime", "--out", str(tmp_path)])


def test_paper_spl_excludes_violations_and_preserves_v1(example):
    rows = [example(True), example(False)]
    summary = policy_eval.metrics_summary(rows)
    assert summary["paper_spl"] == 0.4
    assert summary["spl"] == 0.8
    assert policy_eval.paper_spl({"status": "no_verdict"}) is None
    assert rows[1]["benchmark_metrics"]["spl"]["spl"] == 0.8


def test_replay_dispatches_verify_and_separates_static_cases(tmp_path, monkeypatch):
    root = tmp_path / "package"
    out = tmp_path / "out"
    candidate = out / "runs" / "expert" / "candidates" / "short" / "scene" / "test"
    for pid in ("expert", "static", "rotated"):
        directory = root / "problems" / pid
        (directory / "certificate").mkdir(parents=True)
        cert = {"initial_state_sha256": "new"}
        problem = {"track": "short", "certificate": cert}
        if pid == "static":
            cert.update(certification_type="feasibility", expert_certificate=False)
            (directory / "certificate" / "feasibility.json").write_text("{}")
        else:
            if pid == "rotated":
                problem["heading_variant"] = {"version": "heading_variant_v1", "delta_deg": 180,
                                              "old_initial_state_sha256": "old"}
            (directory / "certificate" / "commands.h5").touch()
            (directory / "certificate" / "certify.json").write_text(
                json.dumps({"initial_state_sha256": "old" if pid == "rotated" else "new"}))
        (directory / "problem.json").write_text(json.dumps(problem))

    calls = []

    def verify(project, run_dir, path, **options):
        calls.append((run_dir, path, options))
        return {"passed": True}

    def dispatch(jobs, workers):
        for argv, log in jobs:
            cli.main(argv[3:])
        return [0] * len(jobs)

    monkeypatch.setattr(certify, "run", verify)
    monkeypatch.setattr(cli, "_run_pool", dispatch)
    monkeypatch.setattr(package_replay, "package_digests", lambda *a: {})
    monkeypatch.setattr(package_replay, "check_binding", lambda *a: {})
    monkeypatch.setattr(package_replay, "view", lambda *a, **kw: candidate)
    monkeypatch.setattr(package_replay, "compare", lambda *a, **kw: {
        "verify_full": True, "verify_passed": True, "verify_differs": {}})
    command = ["replay-package", "--package", str(root), "--bundle", str(tmp_path),
               "--skip-render", "--out"]
    cli.main([*command, str(out), "--problems", "expert", "static", "rotated"])
    assert calls == [(candidate.parents[3], candidate, {"mode": "verify", "label": "package", "replay": True})]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["passed"] == 1 and summary["failed"] == []
    assert summary["skipped_old_heading"] == ["rotated"]
    assert summary["skipped_feasibility"] == ["static"]
    with pytest.raises(SystemExit):
        cli.main([*command, str(tmp_path / "empty"), "--problems", "static"])
    assert len(calls) == 1


def test_audit_includes_installer_dependencies(tmp_path):
    from tools.oss_audit import packaging_issues

    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["simgen-motion-planner[pyroki]", "numpy"]\n'
        '[tool.uv.sources]\nx = {path = "missing"}\n'
    )
    assert packaging_issues(tmp_path, ["simgen_motion_planner"]) == [
        "blocked install dependency: simgen-motion-planner[pyroki]",
        "missing local source for x: missing",
    ]


def test_audit_in_source_archive(tmp_path, monkeypatch):
    from tools import oss_audit

    monkeypatch.setattr(oss_audit, "REPO", tmp_path)
    for name in ("src", "tests", "tools", ".venv"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "entry.py").touch()
    assert oss_audit.tracked_py() == ["src/entry.py", "tests/entry.py", "tools/entry.py"]
    (tmp_path / "pyproject.toml").write_text(
        '[project]\n[tool.uv]\noverride-dependencies = ["envflow==1"]\n'
    )
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "physics-simulator"\n')
    assert oss_audit.packaging_issues(tmp_path, ["envflow", "physics_simulator"]) == [
        "blocked install dependency: envflow==1",
        "blocked install dependency: physics-simulator",
    ]


def test_relative_imports_follow_python_packages(tmp_path):
    from tools.oss_audit import imported

    for name, parts in [("__init__.py", ["pkg", "policy"]),
                        ("client.py", ["pkg", "policy", "client"])]:
        module = tmp_path / name
        module.write_text("from . import codec\nfrom ..shared import utils\n")
        assert {edge[0] for edge in imported(module, parts)} == {
            "pkg.policy", "pkg.policy.codec", "pkg.shared", "pkg.shared.utils"}


def test_websocket_client_and_numpy_codec():
    import numpy as np
    from long_horizon_vla.agent.policy import WebsocketPolicyClient, msgpack_numpy

    assert WebsocketPolicyClient is not None
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    decoded = msgpack_numpy.unpackb(msgpack_numpy.packb({"rgb": image}))
    np.testing.assert_array_equal(decoded["rgb"], image, strict=True)


def test_evaluation_import_closure():
    from tools.oss_audit import config, walk

    reached, _, outside = walk(config())
    for module in ("agent/policy/msgpack_numpy", "app/render/momanip/robot_link_paths",
                   "task/momanip/grasp_insertion", "task/momanip/target_stability",
                   "task/momanip/native_background", "task/momanip/native_pair_fallback"):
        assert f"src/long_horizon_vla/{module}.py" in reached
    assert not {"auro_utils", "simgen_motion_planner"}.intersection(outside)
    assert not any("/motion_planning/" in path or path.endswith("_planner.py") for path in reached)


def test_release_runtime_files(tmp_path):
    from long_horizon_vla.utils.momanip_instruction_taxonomy import reviewed_instruction_classes
    from tools.oss_audit import REPO, config, runtime_issues

    assert len(reviewed_instruction_classes()) == 213
    assert not runtime_issues(REPO, config()["runtime_files"])
    assert runtime_issues(tmp_path, {"file": "bad"}) == ["missing runtime file: file"]
    (tmp_path / "file").write_text("changed")
    assert runtime_issues(tmp_path, {"file": "bad"}) == ["runtime file changed: file"]


def test_audit_catches_missing_relative_module(tmp_path, monkeypatch):
    from tools import oss_audit

    src = tmp_path / "src"
    pkg = src / "long_horizon_vla"
    pkg.mkdir(parents=True)
    (tmp_path / "entry.py").write_text("import long_horizon_vla.client\n")
    (pkg / "client.py").write_text("from . import missing_codec\n")
    monkeypatch.setattr(oss_audit, "REPO", tmp_path)
    monkeypatch.setattr(oss_audit, "SRC", src)
    with pytest.raises(SystemExit, match="missing local module long_horizon_vla.missing_codec"):
        oss_audit.walk({"entries": ["entry.py"], "forbidden": [], "watched": []})

def test_unknown_replay_mismatch_is_an_error(tmp_path):
    from long_horizon_vla.benchmark.package import replay_kind

    files = tmp_path / "certificate"
    files.mkdir()
    (files / "commands.h5").touch()
    (files / "certify.json").write_text('{"initial_state_sha256": "different"}')
    problem = {"certificate": {"initial_state_sha256": "current"},
               "heading_variant": {"version": "heading_variant_v1", "delta_deg": -90,
                                   "old_initial_state_sha256": "old"}}
    with pytest.raises(ValueError, match="unexplained"):
        replay_kind(tmp_path, problem)


def test_compact_bundle_relocation(tmp_path, monkeypatch):
    from long_horizon_vla.utils import momanip_eval_assets as assets

    profile = assets.ROBOT_PROFILES["g1_v230_a25"]
    (tmp_path / "bundle_paths.json").write_text(json.dumps({"root": "/old/location/source"}))
    monkeypatch.setattr(assets, "registry_pin", lambda bundle, profile: "registry")
    registry = {"scenes": [{"id": "room", "family": "astra"}],
                "objects": [{"id": "mug", "split": "train",
                             "files": {"asset_config_path": {"path": "objects/mug.json"}}}]}
    robot = {"urdf_path": f"/momanip-release/assets/source/{profile.urdf}"}
    obj = {"object_id": "mug", "asset_config_path": "/momanip-release/assets/source/objects/mug.json"}
    meta = {"scene": "room", "episode_extra_info": {"render_config": {"scene_config": {"robots": [robot]}}},
            "episode_init": {"objects": [obj],
                             "active_platform": {"asset_config_path": "/old/location/source/platforms/a.json"}}}
    def validate():
        return assets.validate_compact_episodes([meta], registry, profile=profile, scene="room",
                                                bundle=tmp_path, object_split="train", platform_split="train")
    assert validate()["id"] == "room"
    obj["asset_config_path"] = "/momanip-release/assets/source2/objects/mug.json"
    with pytest.raises(ValueError, match="Object was not recorded"):
        validate()
    robot["urdf_path"] = "/momanip-release/assets/source/robots/other.urdf"
    with pytest.raises(ValueError, match="robot of this package"):
        validate()


def test_asset_audit_uses_episode_objects_missing_from_certificate(tmp_path, monkeypatch):
    from long_horizon_vla.benchmark import asset_audit, binding, config
    from long_horizon_vla.utils import momanip_eval_assets as assets

    def record(name, value):
        path = tmp_path / name
        config.write_json(path, value)
        return {"path": name, "sha256": config.file_sha256(path)}

    pools = {
        "object": record("objects.json", {"objects": [{"id": "cup", "split": "train"}]}),
        "platform": record("platforms.json", {"platforms": [
            {"id": "table", "split": "train", "spec": {"prim_path": "/table"}}]}),
    }
    registry = {"scenes": [{"family": "astra", "id": "room", "split": "seen", "files": {}}],
                "objects": [], "platforms": [{"id": "table", "files": {}}], "pools": pools}
    monkeypatch.setattr(assets, "read_bundle", lambda bundle, profile: registry)
    monkeypatch.setattr(assets, "registry_pin", lambda bundle, profile: "registry")
    declared = {"binding_version": binding.BINDING_VERSION, "scene_key": "astra/room",
                "scene_split": "seen", "objects": [], "platforms": ["table"]}
    declared["files"], _ = binding.bound_files(registry, declared)
    record("benchmark.json", {"problems": {"short": 1}, "split": "seen"})
    record("tracks/short/manifest.json", {"track": "short", "problems": [
        {"problem_id": "p", "problem": "../../problems/p/problem.json", "dataset_root": "../../datasets/p"}]})
    record("problems/p/problem.json", {"problem_id": "p", "scene": {"registry_key": "room"},
                                      "track": "short", "dataset": {"root": "../../datasets/p"},
                                      "split": "seen", "asset_binding": declared})
    profile = assets.robot_profile(config.ROBOT_PROFILE)
    record("datasets/p/extras/episode_000000/ep_meta.json", {
        "scene": "room", "episode_extra_info": {"render_config": {"scene_config": {
            "robots": [{"urdf_path": str(tmp_path / profile.urdf)}]}}},
        "episode_init": {
            "objects": [{"object_id": "cup", "asset_config_path": str(tmp_path / "cup.json")}],
            "active_platform": {"prim_path": "/table", "asset_config_path": str(tmp_path / "table.json")}}})
    with pytest.raises(ValueError, match="missing objects entry cup"):
        asset_audit.audit(tmp_path, [tmp_path])
    registry["objects"].append({"id": "cup", "split": "train",
                                "files": {"asset_config_path": record("cup.json", {})}})
    with pytest.raises(FileNotFoundError, match="missing-package"):
        asset_audit.audit(tmp_path, [tmp_path, tmp_path / "missing-package"])
    report = asset_audit.audit(tmp_path, [tmp_path])
    assert report["episode_objects_outside_binding"] == {"p": ["cup"]}
    assert report["distinct_files"] == 3
    (tmp_path / "cup.json").write_text("changed")
    with pytest.raises(ValueError, match="Asset hash mismatch for cup"):
        asset_audit.audit(tmp_path, [tmp_path])


def test_policy_error_leaves_run_incomplete(tmp_path, example):
    path = tmp_path / "problems/p/result.json"
    path.parent.mkdir(parents=True)
    row = dict(example(False), status="policy_error", task_success=False, failure_reason="policy_error")
    path.write_text(json.dumps(row))
    summary = policy_eval.summarize(tmp_path, ["p"])
    assert not summary["complete"] and summary["policy_errors"] == ["p"]
    assert summary["overall"]["problems"] == 1 and summary["overall"]["pass_rate"] == 0
    with pytest.raises(ValueError, match="status"):
        compare.read_result(path, "p", "seen", "long", row)


def test_release_checks_separate_requirements(tmp_path):
    from tools.oss_audit import packaging_issues

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "check"\n')
    directory = tmp_path / "requirements"
    directory.mkdir()
    (directory / "extra.txt").write_text("# Example\nPhysics-Simulator==1.2\n")
    assert packaging_issues(tmp_path, ["physics_simulator"]) == [
        "blocked install dependency: Physics-Simulator==1.2"
    ]


def test_isaac_51_has_its_own_interpreter_and_pinned_solver():
    import tomllib
    from tools.oss_audit import REPO

    folder = REPO / "requirements"
    lines = (folder / "isaacsim-5.1-linux-x86_64.txt").read_text().splitlines()
    assert {"isaacsim==5.1.0.0", "isaacsim-sensor==5.1.0.0", "websockets==12.0",
            "numpy==1.26.0", "mujoco==3.4.0"} <= set(lines)
    assert {f"isaacsim-extscache-{group}==5.1.0.0" for group in ("physics", "kit", "kit-sdk")} <= set(lines)
    project = tomllib.loads((REPO / "pyproject.toml").read_text())
    for spec in project["dependency-groups"]["simulator"]:
        if spec.startswith(("numpy==", "websockets")):
            continue
        if "==" in spec or " @ " in spec:
            assert spec in lines
        else:
            assert any(row.startswith(spec.split(">")[0].lower() + "==") for row in lines)
    pins = (folder / "jaxls-override.txt").read_text().splitlines()
    assert [s for s in pins if s.startswith("jaxls ")] == project["tool"]["uv"]["override-dependencies"]


def test_kit_experience_is_local_and_pinned(monkeypatch, tmp_path):
    from long_horizon_vla.common import kit_experience as kit

    assert not kit.DEFAULT.exists()
    custom = {"experience": "/custom.kit"}
    assert kit.prepare(custom) is None and custom["experience"] == "/custom.kit"
    with pytest.raises(ValueError, match="Unexpected base"):
        kit.configure(b"unknown")
    options = {"experience": str(kit.DEFAULT)}
    source = tmp_path / "base.kit"
    source.write_bytes(b"test input")
    monkeypatch.setattr(kit, "distribution", lambda _: type("Dist", (), {"locate_file": lambda _: source}))
    monkeypatch.setattr(kit, "configure", lambda data: data.upper())
    with kit.prepare(options):
        generated = Path(options["experience"])
        assert generated.read_bytes() == b"TEST INPUT"
    assert not generated.exists()


def test_asset_audit_rejects_stale_instance_digest():
    from long_horizon_vla.benchmark import asset_audit
    from long_horizon_vla.utils.momanip_platform_instances import FORMAT

    row = {"instance_id": "F-1", "prim_path": "/copy", "source_asset_id": "table",
           "source_asset_config_sha256": "expected"}
    meta = {"episode_init": {"objects": [], "platforms": [{"prim_path": "/copy", "role": "context"}],
                            "f_platform_instances": {"format": FORMAT, "enabled": True, "instances": [row]}}}
    platforms = {"table": {"files": {"asset_config_path": {"sha256": "expected"}}}}
    assert asset_audit._check_instances(meta, platforms) == 1
    row["source_asset_config_sha256"] = "old"
    with pytest.raises(ValueError, match="Stale instance"):
        asset_audit._check_instances(meta, platforms)


def test_asset_audit_rechecks_shared_variant_and_its_source_index(tmp_path):
    from long_horizon_vla.benchmark import asset_audit, config

    path = tmp_path / "manifest.json"
    config.write_json(path, {"variant_id": "v", "sources": {"/assets/mesh.usd": "new"}})
    variant = {"variant_id": "v", "manifest_sha256": config.file_sha256(path), "package_path": path.name}
    cache, required = {}, {}

    def check():
        asset_audit._cleanup_sources(tmp_path, variant, "/assets", cache, required)

    check()
    assert required == {"mesh.usd": "new"}
    variant["manifest_sha256"] = "stale"
    with pytest.raises(ValueError, match="manifest changed"):
        check()
    index = tmp_path / "checksums.jsonl"
    index.write_text('{"path":"mesh.usd","sha256":"old"}\n')
    with pytest.raises(ValueError, match="source index mismatch"):
        asset_audit._check_cleanup_index(tmp_path, required)
    index.write_text("")
    with pytest.raises(ValueError, match="Missing cleanup source"):
        asset_audit._check_cleanup_index(tmp_path, required)
    index.write_text('{"path":"mesh.usd","sha256":"new"}\n')
    asset_audit._check_cleanup_index(tmp_path, required)


def test_platform_catalog_omission_is_explicit_and_checked(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from long_horizon_vla.common import asset_bundle
    from long_horizon_vla.utils import momanip_asset_pools as pools

    row = {"id": "table", "split": "train", "spec": {}}
    registry = {"platforms": [], "omitted_platform_ids": ["table"]}
    bundle = SimpleNamespace(registry=registry, path=lambda p: tmp_path / p)
    monkeypatch.setattr(asset_bundle, "configured_bundle", lambda: bundle)
    monkeypatch.setattr(pools, "read_pool", lambda *args: {"platforms": [row]})

    def load():
        return pools.load_platform_specs(
            {"path": "pool.json", "sha256": "digest", "split": "train"},
            project_root=tmp_path, storage_root=tmp_path)

    assert load() == []
    registry["platforms"].append(row)
    with pytest.raises(ValueError, match="Inconsistent omitted"):
        load()
    registry["omitted_platform_ids"] = ["not-in-pool"]
    with pytest.raises(ValueError, match="Inconsistent omitted"):
        load()
    registry["omitted_platform_ids"] = []
    bundle.file = lambda *_: tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        load()


def test_release_rewriter_handles_explicit_python_root(tmp_path):
    from long_horizon_vla.benchmark.portable import Rewriter
    env = tmp_path / "my-env"
    rewrite = Rewriter(assets=[], python_env=env)
    assert rewrite.text(str(env / "bin/python")) == "/momanip-release/python/bin/python"
    assert rewrite.text(str(env) + "-old") == str(env) + "-old"
    with pytest.raises(ValueError, match="absolute"):
        Rewriter(assets=[], python_env="relative")


def test_evaluation_only_reference_without_path(tmp_path):
    from tools import check_policy_traces

    directory = tmp_path / "problems" / "test"
    directory.mkdir(parents=True)
    task = {"certificate": {"certification_type": "evaluation_only", "reference_path_m": 3.125}}
    (directory / "problem.json").write_text(json.dumps(task))
    assert policy_eval.reference_length(directory, task) == compare.certificate_length(tmp_path, "test") == 3.125
    assert check_policy_traces.reference(task, None, None, pytest.fail) == {
        "kind": "evaluation_only", "reference_path_m": 3.125}


@pytest.mark.parametrize("length", [None, 0, True, -1, "3", float("inf"), float("nan")])
def test_evaluation_only_invalid_scalar_never_falls_back_to_path(tmp_path, length):
    task = {"certificate": {"certification_type": "evaluation_only", "reference_path_m": length}}
    with pytest.raises(ValueError, match="reference_path_m"):
        policy_eval.reference_length(tmp_path, task)


def test_public_expert_replay_exits_before_isaac(tmp_path):
    (tmp_path / "benchmark.json").write_text('{"distribution": "evaluation_only"}')
    with pytest.raises(SystemExit, match="restore-one or evaluate"):
        cli.main(["replay-package", "--package", str(tmp_path), "--bundle", "assets",
                  "--out", str(tmp_path / "out"), "--problems", "test"])


def test_public_restore_only_accepts_small_derived_geometry_errors():
    import math

    first = 0.3
    second = math.nextafter(first, 1.0)
    stored = {"target_support_z": first, "active_platform_aabb_max": [first, 2.0], "target_id": "a"}
    restored = dict(stored, target_support_z=second, active_platform_aabb_max=[second, 2.0])
    corrected, errors = certify._evaluation_geometry(stored, restored)
    assert corrected == restored and stored["target_support_z"] == first
    assert errors == {"target_support_z": second - first, "active_platform_aabb_max": second - first}
    for changes in ({"target_support_z": first + 1e-10}, {"target_id": "b"},
                    {"active_platform_aabb_max": [first]}, {"target_support_z": float("inf")}):
        actual = dict(restored, **changes)
        corrected, _ = certify._evaluation_geometry(stored, actual)
        with pytest.raises(ValueError, match="restored task info"):
            certify.packaged_dataset_record(corrected, actual, None)


@pytest.mark.parametrize("name,value", [
    ("replan_steps", 2), ("render_profile", "legacy"), ("ik_validation_profile", "strict"),
])
def test_resume_rejects_changed_options(tmp_path, example, name, value, write_result):
    path = tmp_path / "problems/p/result.json"
    path.parent.mkdir(parents=True)
    row = example(True)
    write_result(path, row)
    policy_eval.check_resume_protocol(tmp_path, ["p"], **{name: row["protocol"][name]})
    with pytest.raises(ValueError, match=name):
        policy_eval.check_resume_protocol(tmp_path, ["p"], **{name: value})


@pytest.mark.parametrize("name,value", [
    ("control_dt", 0.1), ("replan_steps", 2), ("render_profile", "legacy"),
    ("ik_validation_profile", "strict"),
])
def test_summary_rejects_mixed_server_defaults(tmp_path, example, name, value, write_result):
    for pid in ("p", "q"):
        path = tmp_path / "problems" / pid / "result.json"
        path.parent.mkdir(parents=True)
        row = dict(example(True), problem_id=pid)
        if pid == "q":
            row["protocol"][name] = value
        write_result(path, row)
    with pytest.raises(ValueError, match=name):
        policy_eval.summarize(tmp_path, ["p", "q"])
    assert not (tmp_path / "summary.json").exists()


def test_status_is_read_only_and_follows_latest_request(tmp_path, capsys, example, write_result):
    args = ["status", "--run-dir", str(tmp_path)]
    with pytest.raises(SystemExit, match="--out"):
        cli.main(args)
    (tmp_path / "run_20260101T000000.json").write_text('{"problems":["old"]}')
    (tmp_path / "run_20260102T000000.json").write_text('{"problems":["a","b","c","d"]}')
    for pid, status in [("a", "completed"), ("b", "policy_error"), ("c", "no_verdict"), ("old", "completed")]:
        path = tmp_path / "problems" / pid / "result.json"
        path.parent.mkdir(parents=True)
        write_result(path, dict(example(True), problem_id=pid, status=status))
    cli.main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["problems"] == 4 and not report["complete"]
    assert report["status"] == {"completed": 1, "pending": 1, "policy_error": 1, "no_verdict": 1}
    assert not (tmp_path / "summary.json").exists()
    path = tmp_path / "problems/a/result.json"
    path.write_text('{"problem_id":"wrong","status":"completed"}')
    with pytest.raises(SystemExit, match="Invalid episode"):
        cli.main(args)


@pytest.mark.parametrize("old", [
    "momanip_policy_eval_server_history_short60_long120_selfcollision_record_v2",
    "momanip_policy_eval_server_history_short60_long120_selfcollision_record_gripper_contact_v3",
    "momanip_policy_eval_server_history_short60_long120_selfcollision_record_gripper_contact_v4",
])
def test_resume_rejects_previous_evaluation_protocols(tmp_path, example, old):
    path = tmp_path / "problems/p/result.json"
    path.parent.mkdir(parents=True)
    row = example(True)
    row["evaluation_protocol"] = row["protocol"]["evaluation_protocol"] = old
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="evaluation protocol differs"):
        policy_eval.check_resume_protocol(tmp_path, ["p"])


def test_final_grasp_metric_excludes_release_grace():
    metrics = policy_eval.AuxiliaryMetrics([0., 0.])
    info = {"grasped": True, "final_grasp_stable": False}
    assert metrics.result(info)["final_grasped"] is False


@pytest.mark.parametrize("issue", ["missing", "corrupt", "mixed", "no_digest", "verdict"])
def test_invalid_cache_is_not_reused_or_reported_complete(tmp_path, example, write_result, issue):
    paths = [tmp_path / "problems" / pid / "result.json" for pid in ("p", "q")]
    (tmp_path / "run_1.json").write_text(json.dumps({"problems": ["p", "q"]}))
    write_result(paths[0], example(True))
    row = dict(example(True), problem_id="q")
    if issue == "mixed":
        row["policy_metadata_sha256"] = "c" * 64
    if issue == "no_digest":
        del row["policy_metadata_sha256"]
    if issue == "verdict":
        row["violations"]["moved"] = ["cup"]
    write_result(paths[1], row)
    trace = paths[1].with_name("trace.npz")
    if issue == "missing":
        trace.unlink()
    if issue == "corrupt":
        trace.write_bytes(b"truncated")
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    for operation in (policy_eval.check_resume_protocol, policy_eval.summarize):
        with pytest.raises(ValueError, match="trace|policy metadata|moved"):
            operation(tmp_path, ["p", "q"])
    with pytest.raises(SystemExit, match="trace|policy metadata|moved"):
        cli.main(["status", "--run-dir", str(tmp_path)])
    assert before == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}


def test_completed_failure_is_reusable(tmp_path, example, write_result):
    row = dict(example(False), task_success=False, failure_reason="time_limit",
               final_info={"success": False}, truncated=True, steps=2400, final_grasped=False)
    row["benchmark_metrics"]["completion"].update(task_success=False, steps=None, time_s=None)
    row["benchmark_metrics"]["spl"].update(success=False, spl=0.)
    write_result(tmp_path / "problems/p/result.json", row)
    summary = policy_eval.summarize(tmp_path, ["p"])
    assert summary["complete"] and summary["overall"]["pass_rate"] == 0


@pytest.mark.parametrize("key", ["runtime_min_distance", "exact_query_min_distance"])
@pytest.mark.parametrize("margin", [0., .002, .005, .05])
def test_restore_roundoff_never_changes_side_of_margin(key, margin):
    import math

    def info(value):
        return {"self_collision_safety": {key: value, "hard_margin": .005,
                "shoulder_housing_margin": .002, "preferred_margin": .05}}

    for left, right in [(margin - 1e-16, margin + 1e-16), (margin, math.nextafter(margin, 1.0))]:
        original = info(left)
        adjusted, errors = certify._evaluation_geometry(original, info(right))
        assert adjusted == original and not errors
    original = info(.01199565529785893)
    restored = info(.011995655297858903)
    adjusted, errors = certify._evaluation_geometry(original, restored)
    assert adjusted == restored and adjusted != original
    assert errors[f"self_collision_safety.{key}"] < 1e-16
