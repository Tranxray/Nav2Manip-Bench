"""Offline manifest and subprocess argument checks."""
import pytest

from long_horizon_vla.benchmark import config, package, policy_eval
from tools import momanip_benchmark as cli


def test_empty_package_cannot_pass_static_audit(tmp_path):
    config.write_json(tmp_path / "benchmark.json", {"split": "seen", "problems": {"short": 400, "long": 400}})
    config.write_json(tmp_path / "evaluation_package.json", {"source_bundle": "/momanip-release/assets"})
    with pytest.raises(ValueError, match="track manifests"):
        package.static_audit(tmp_path, with_checksums=False)


def test_audit_checks_manifest_against_problem_and_dataset(tmp_path):
    manifest = tmp_path / "tracks/short/manifest.json"
    row = {"problem_id": "p", "problem": "../../problems/p/problem.json", "dataset_root": "../../datasets/p"}
    info = {"split": "seen", "problems": {"short": 2}}
    config.write_json(tmp_path / "benchmark.json", info)
    config.write_json(manifest, {"track": "short", "problems": [row]})
    with pytest.raises(ValueError, match="expected 2 problems"):
        package.audit_entries(tmp_path)
    (tmp_path / "datasets/p").mkdir(parents=True)
    config.write_json(manifest, {"track": "short", "problems": [row, row]})
    with pytest.raises(ValueError, match="duplicate"):
        package.audit_entries(tmp_path)
    info["problems"]["short"] = 1
    config.write_json(tmp_path / "benchmark.json", info)
    config.write_json(manifest, {"track": "short", "problems": [row]})
    problem = {"problem_id": "p", "track": "short", "split": "seen", "dataset": {"root": "../../datasets/q"}}
    problem_path = tmp_path / "problems/p/problem.json"
    config.write_json(problem_path, problem)
    entry, = package.audit_entries(tmp_path)
    assert entry.report_key == "short"
    config.write_json(manifest, {"track": "short", "split": "seen", "problems": [row]})
    entry, = package.audit_entries(tmp_path)
    assert entry.report_key == "seen/short"
    with pytest.raises(ValueError, match="dataset roots"):
        entry.read_problem()
    problem["dataset"]["root"] = row["dataset_root"]
    config.write_json(problem_path, problem)
    assert entry.read_problem() == problem
    config.write_json(problem_path, {**problem, "split": "unseen"})
    with pytest.raises(ValueError, match="split differs"):
        entry.read_problem()


@pytest.mark.parametrize("command", ["evaluate", "replay-package"])
@pytest.mark.parametrize("flag", ["--problems", "--benchmark-config"])
def test_empty_selection_rejected(command, flag, monkeypatch):
    def unexpected(args):
        pytest.fail("An empty selection must not run a full package")

    monkeypatch.setattr(cli, "_evaluate", unexpected)
    monkeypatch.setattr(cli, "_replay_package", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--package", "pkg", "--bundle", "bundle", "--out", "out", flag])
    assert error.value.code == 2


def test_evaluate_forwards_both_track_configs_from_invoking_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config.write_json(tmp_path / "pkg/problems/p/problem.json", {"target": {"language_instruction": "Pick up"}})
    received = []

    def dispatch(jobs, workers, *, one_gpu, stall_timeout_s):
        assert stall_timeout_s == 900
        assert one_gpu
        monkeypatch.chdir(cli.PROJECT)
        for argv, log in jobs:
            cli.main(argv[3:])

    monkeypatch.setattr(cli, "_run_pool", dispatch)
    monkeypatch.setattr(cli, "_evaluate_one", lambda args: received.append(cli._benchmark_configs(args.benchmark_config)))
    monkeypatch.setattr(cli, "code_identity", lambda: {})
    monkeypatch.setattr(policy_eval, "summarize", lambda *a, **kw: {
        "complete": True, "overall": {"pass_rate": 1, "task_success_rate": 1, "violation_rate": 0, "status": {}}})
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    cli.main(["evaluate", "--instructions", "sealed", "--package", "pkg", "--bundle", "bundle",
              "--out", "out", "--problems", "p", "--benchmark-config", "short=s.json", "--benchmark-config", "long=l.json"])
    assert received == [{"short": tmp_path / "s.json", "long": tmp_path / "l.json"}]


def test_manifest_and_problem_must_match_evaluation_budget(tmp_path):
    from nav2manip_score.instructions import TASK_VERSION
    config.write_json(tmp_path / "benchmark.json", dict(split="seen", problems={"long": 1}, version=TASK_VERSION))
    manifest = tmp_path / "tracks/long/manifest.json"
    (tmp_path / "datasets/p").mkdir(parents=True)
    row = dict(problem_id="p", problem="../../problems/p/problem.json", dataset_root="../../datasets/p")
    config.write_json(manifest, dict(track="long", problems=[dict(row, time_limit_s=60)]))
    with pytest.raises(ValueError, match="manifest time_limit_s"):
        package.audit_entries(tmp_path)
    config.write_json(manifest, dict(track="long", problems=[dict(row, time_limit_s=120)]))
    config.write_json(tmp_path / "problems/p/problem.json",
                      dict(problem_id="p", split="seen", track="long", time_limit_s=60,
                           dataset={"root": row["dataset_root"]}))
    entry, = package.audit_entries(tmp_path)
    with pytest.raises(ValueError, match="problem time_limit_s"):
        entry.read_problem()


@pytest.mark.parametrize("bad", ["support", "episode", "context", "hold", "limit", None])
def test_evaluation_metadata_follows_frozen_state(tmp_path, bad):
    from nav2manip_score.protocol import evaluation_success
    from long_horizon_vla.runtime.pick_success import PickThresholds

    folder = tmp_path / "problems/example"
    meta = tmp_path / "datasets/example/extras/episode_000000/ep_meta.json"
    annotation = dict(target_object_id=1, support_platform_prim_path="floor", platform_name="floor",
                      instruction="Pick up the cup on the floor.")
    episode = dict(robot_initial_distance_to_target=7 if bad == "episode" else 5,
                   pick_instruction=annotation["instruction"], instruction_annotation=annotation)
    config.write_json(meta, {"episode_init": episode})
    info = dict(target_prim_path="cup", target_placement_mode="floor", instruction_annotation=annotation,
                robot_initial_distance_to_target=7 if bad == "context" else 5)
    state = {"joints": {"/World/robot/base_x_joint": [1], "/World/robot/base_y_joint": [2]},
             "free_bodies": {"cup": [4, 6, 1]}}
    config.write_json(folder / "initial_context.json", dict(task_info=info, named_state=state))
    problem = dict(split="seen", track="long", dataset={"ep_meta_sha256": config.file_sha256(meta)},
                   target=dict(object_id=1, prim_path="cup", support_platform_prim_path="floor",
                               support="platform" if bad == "support" else "floor"),
                   success={"evaluator_arguments": {"max_steps": 4801 if bad == "limit" else 2400}})
    success = evaluation_success()
    assert success["hold_steps"] == PickThresholds().lift_success_hold_steps
    assert success["lift_height_m"] == PickThresholds().lift_success_height
    assert success["hold_seconds"] == 0.25
    if bad == "hold":
        success["hold_seconds"] = 1
    config.write_json(folder / "certificate/benchmark.json",
                      dict(split="seen", track="long", success=success, time_limit_s=120, control_hz=20))
    if bad:
        with pytest.raises(ValueError, match="inconsistent"):
            package.check_evaluation_metadata(folder, problem)
    else:
        package.check_evaluation_metadata(folder, problem)


@pytest.mark.parametrize("bad", ["path", "name", "target", "copy", "pick", "zh", "status", None])
def test_auxiliary_annotation_is_consistent(bad):
    target = dict(object_id=1, support="floor", support_platform_prim_path="floor")
    annotation = dict(target_object_id=2 if bad == "target" else 1,
                      support_platform_prim_path="/World/table" if bad == "path" else "floor",
                      platform_name="table" if bad == "name" else "floor",
                      instruction="Pick up the cup.", instruction_zh="占位" if bad == "zh" else None)
    if bad == "status":
        target["instruction_status"] = "placeholder"
    info = dict(instruction_annotation=annotation)
    episode = dict(instruction_annotation={} if bad == "copy" else annotation.copy(),
                   pick_instruction="" if bad == "pick" else annotation["instruction"])
    if bad:
        with pytest.raises(ValueError, match="instruction annotation"):
            package.check_instruction_annotation("example", target, info, episode)
    else:
        package.check_instruction_annotation("example", target, info, episode)


@pytest.mark.parametrize("field", ["candidate_object_ids", "matching_object_ids",
                                   "scene_matching_object_ids", "strategy", "unique"])
def test_frozen_annotation_recomputed_even_when_both_copies_agree(tmp_path, field):
    from long_horizon_vla.utils.momanip_instruction_grounding import frozen_grounding
    from nav2manip_score.protocol import evaluation_success

    folder = tmp_path / "problems/test"
    meta = tmp_path / "datasets/test/extras/episode_000000/ep_meta.json"
    objects = [dict(object_id=i, is_target=i == "target", support_platform_prim_path="floor",
                    instruction_class="can") for i in ["target", "second"]]
    info = dict(objects=objects, platforms=[], target_prim_path="target", target_placement_mode="floor",
                robot_initial_distance_to_target=5.)
    annotation = dict(frozen_grounding(info, "target"), target_object_id="target", instruction="Pick up the can")
    assert not annotation["unique"] and annotation["matching_object_ids"] == ["target", "second"]
    info["instruction_annotation"] = annotation
    state = {"joints": {"/World/robot/base_x_joint": [0], "/World/robot/base_y_joint": [0]},
             "free_bodies": {"target": [3, 4, 1]}}
    target = dict(object_id="target", prim_path="target", support_platform_prim_path="floor", support="floor")
    config.write_json(folder / "certificate/benchmark.json",
                      dict(split="seen", track="short", success=evaluation_success(), time_limit_s=60, control_hz=20))

    def audit():
        config.write_json(folder / "initial_context.json", dict(task_info=info, named_state=state))
        config.write_json(meta, {"episode_init": dict(instruction_annotation=annotation,
                          robot_initial_distance_to_target=5., pick_instruction=annotation["instruction"])})
        problem = dict(split="seen", track="short", dataset={"ep_meta_sha256": config.file_sha256(meta)},
                       target=target, success={"evaluator_arguments": {"max_steps": 1200}})
        package.check_evaluation_metadata(folder, problem, check_grounding=True)

    audit()
    annotation[field] = {"unique": True, "strategy": "class_and_platform_unique_in_scene"}.get(field, ["target"])
    with pytest.raises(ValueError, match=field):
        audit()
