"""Checks for the independent Nav2Manip scorer."""
import argparse
import json

import pytest

from nav2manip_score import cli as compare, instructions, protocol


@pytest.mark.parametrize("style", ["fine", "coarse"])
def test_paper_shortcut_expands_to_pinned_manifest(tmp_path, style):
    parser = argparse.ArgumentParser()
    instructions.add_cli_arguments(parser)
    args = parser.parse_args(["--instructions", style])
    args.package = tmp_path
    instructions.select_release(args)
    version, digest = instructions.PAPER_RELEASES[style]
    assert args.instruction_manifest == tmp_path / "instructions" / version / "annotations.jsonl"
    assert args.instruction_version == version
    assert args.instruction_manifest_sha256 == digest
    args.instruction_manifest.parent.mkdir(parents=True)
    args.instruction_manifest.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        instructions.cli_source(args)


def test_no_custom_override_of_paper_prompts():
    parser = argparse.ArgumentParser()
    instructions.add_cli_arguments(parser)
    args = parser.parse_args(["--instructions", "fine", "--instruction-field", "other"])
    with pytest.raises(SystemExit, match="custom"):
        instructions.select_release(args)


def test_comparison_checks_prompts_and_verdict(tmp_path, example, write_result):
    path = tmp_path / "result.json"
    prompt = {"instruction": "Pick up the cup", "instruction_sha256": "digest"}
    rows = []
    for passed in (True, False):
        write_result(path, example(passed))
        rows.append(compare.read_result(path, "p", "seen", "long", prompt))
    cell = compare.summarize(rows)["all"]
    assert (cell["SR"], cell["CR"], cell["SPL"]) == (0.5, 1, 0.4)
    for key, value in [("instruction", "changed"), ("status", "no_verdict"), ("task_success", False),
                       ("evaluation_protocol", "other"), ("trace_sha256", None), ("time_limit_s", 60)]:
        path.write_text(json.dumps({**example(True), key: value}))
        with pytest.raises(ValueError):
            compare.read_result(path, "p", "seen", "long", prompt)


def test_comparison_distinguishes_two_failed_rollouts(tmp_path, example, write_result):
    row = dict(example(False), steps=2400, task_success=False, violations={"violated": True})
    row["benchmark_metrics"].update(spl=protocol.spl_metrics(False, 5, 4),
                                    completion={"task_success": False, "steps": None, "time_s": None})
    path = tmp_path / "result.json"
    prompt = {"instruction": row["instruction"], "instruction_sha256": row["instruction_sha256"]}
    parsed = []
    for reason in ("time_limit", "wrong_object_lifted"):
        write_result(path, dict(row, final_info={}, final_grasped=False, failure_reason=reason))
        parsed.append(compare.read_result(path, "p", "seen", "long", prompt))
    assert {key for key in parsed[0] if parsed[0][key] != parsed[1][key]} == {"failure_reason"}


@pytest.mark.parametrize("section,key,value", [
    ("completion", "task_success", False), ("completion", "steps", 41),
    ("spl", "success", False), ("spl", "spl", 1.0), ("spl", "reference_path_m", 0),
    ("spl", "path_length_m", -1), ("spl", "reference", "other"), ("spl", "spl", float("nan")),
])
def test_score_rejects_inconsistent_metrics(tmp_path, example, section, key, value):
    row = example(True)
    row["benchmark_metrics"][section][key] = value
    path = tmp_path / "result.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        compare.read_result(path, "p", "seen", "long", row)


def test_each_results_directory_must_exist(tmp_path):
    path = tmp_path / "problems/p/result.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="No results"):
        compare.results_index([tmp_path, tmp_path / "absent"])


@pytest.mark.parametrize("style", ["fine", "coarse"])
@pytest.mark.parametrize("preview", [False, True])
def test_relocated_manifest_is_pinned_and_cannot_mix_releases(tmp_path, monkeypatch, style, preview):
    (tmp_path / "benchmark.json").write_text(json.dumps({"version": instructions.ARCHIVE_VERSION}))
    version, _ = instructions.ARCHIVE_RELEASES[style]
    row = {"split": "seen", "problem_id": "p", "instruction": "Take the cup"}
    original = json.dumps(row).encode()
    portable = json.dumps(dict(row, problem_sha256="relocated")).encode()
    monkeypatch.setitem(instructions.ARCHIVE_RELEASES, style, (version, instructions.sha256(original)))
    if preview:
        monkeypatch.setitem(instructions.PAPER_RELEASES, style, (style, instructions.sha256(portable)))
    else:
        monkeypatch.setitem(instructions.PORTABLE_DIGESTS, style, instructions.sha256(portable))
    parser = argparse.ArgumentParser()
    instructions.add_cli_arguments(parser)
    args = parser.parse_args(["--instructions", style])
    args.package = tmp_path
    path = tmp_path / "instructions" / version / "annotations.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(portable)
    instructions.select_release(args)
    source = instructions.cli_source(args)
    assert source.identity["sha256"] == instructions.sha256(portable)
    batch = instructions.PaperManifests()
    assert batch.load(tmp_path, style).identity == source.identity
    public = tmp_path / "public"
    (public / "instructions" / style).mkdir(parents=True)
    (public / "benchmark.json").write_text(json.dumps({"version": instructions.TASK_VERSION}))
    monkeypatch.setitem(instructions.PAPER_RELEASES, style, (style, instructions.sha256(portable)))
    (public / "instructions" / style / "annotations.jsonl").write_bytes(portable)
    assert instructions.is_paper_version(style) and instructions.is_paper_version(version)
    with pytest.raises(ValueError, match="mix"):
        batch.load(public, style)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="changed"):
        instructions.cli_source(args)
    with pytest.raises(ValueError, match="mix"):
        batch.load(tmp_path, style)
    path.write_bytes(portable + b" ")
    with pytest.raises(ValueError, match="changed"):
        instructions.PaperManifests().load(tmp_path, style)


@pytest.mark.parametrize("elapsed,reason", [(None, None), (99, None), (2.1, "wrong_object_lifted")])
def test_score_rejects_contradictory_completion(tmp_path, example, elapsed, reason):
    row = dict(example(True), failure_reason=reason)
    row["benchmark_metrics"]["completion"]["time_s"] = elapsed
    path = tmp_path / "result.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="completion time"):
        compare.read_result(path, "p", "seen", "long", row)


@pytest.mark.parametrize("bad", ["zero", "short", "no_grasp", "unstable", "hold", "missing",
                                 "digest", "length", "invalid_npz", "policy", "reach", "contact"])
def test_rejects_inconsistent_evidence(tmp_path, example, write_result, bad):
    path = tmp_path / "result.json"
    row = example(True)
    if bad in ("zero", "short"):
        n = 0 if bad == "zero" else 4
        row["steps"] = n
        row["benchmark_metrics"]["completion"].update(steps=n, time_s=n / 20)
    if bad == "reach":
        row["navigation_entered_target_3m"] = False
    if bad == "contact":
        del row["final_info"]["right_gripper_target_contact"]
    if bad == "no_grasp":
        row["final_grasped"] = False
    if bad == "unstable":
        row["final_info"]["final_grasp_stable"] = False
    if bad == "hold":
        row["final_info"]["lift_success_steps"] = 4
    if bad == "policy":
        del row["policy_metadata_sha256"]
    write_result(path, row)
    trace = path.with_name("trace.npz")
    if bad == "missing":
        trace.unlink()
    if bad == "digest":
        row["trace_sha256"] = "0" * 64
    if bad == "invalid_npz":
        trace.write_bytes(b"not a trace")
        row["trace_sha256"] = instructions.sha256(trace.read_bytes())
    if bad == "length":
        row["steps"] = 43
        row["duration_s"] = 43 / 20
        row["benchmark_metrics"]["completion"].update(steps=43, time_s=43 / 20)
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="completion requires|final grasp|trace|policy metadata|navigation"):
        compare.read_result(path, "p", "seen", "long", row)


def test_previous_package_has_its_own_pinned_prompts(tmp_path, monkeypatch):
    manifests = instructions.PaperManifests()
    for version, pins in [(instructions.PREVIOUS_VERSION, instructions.PREVIOUS_RELEASES),
                          (instructions.BUDGET_VERSION, instructions.BUDGET_RELEASES),
                          (instructions.CONTEXT_VERSION, instructions.CONTEXT_RELEASES),
                          (instructions.ANNOTATION_VERSION, instructions.ANNOTATION_RELEASES),
                          (instructions.TASK_VERSION, instructions.PAPER_RELEASES)]:
        root = tmp_path / version
        path = root / "instructions/fine/annotations.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(split="seen", problem_id="p", instruction=version)))
        (root / "benchmark.json").write_text(json.dumps({"version": version}))
        monkeypatch.setitem(pins, "fine", ("fine", instructions.sha256(path.read_bytes())))
        assert instructions.paper_manifest(root, "fine") == (path, *pins["fine"])
        if version == instructions.PREVIOUS_VERSION:
            manifests.load(root, "fine")
        else:
            with pytest.raises(ValueError, match="Cannot mix"):
                manifests.load(root, "fine")


@pytest.mark.parametrize("bad", ["missing", "extra", "failed", "duplicate"])
def test_camera_contract_is_required_on_saved_runs(example, tmp_path, write_result, bad):
    row = example(True)
    audit = row["camera_contract_audit"]
    if bad == "missing":
        del row["camera_contract_audit"]
    elif bad == "extra":
        audit["policy_camera_names"].append("camera_front_head_right_rgb")
    elif bad == "failed":
        audit["status"] = "failed"
    else:
        audit["policy_camera_names"][1] = audit["policy_camera_names"][0]
    path = tmp_path / "result.json"
    write_result(path, row)
    with pytest.raises(ValueError, match="camera"):
        compare.read_result(path, "p", "seen", "long", row)


@pytest.mark.parametrize("field,bad", [
    ("violations.self_collision_detected", True), ("violations.moved", ["/cup"]),
    ("violations.robot_contact_violations", ["arm|table"]), ("violations.unresolved_watched", ["cup"]),
    ("violations.cylinder_violations", ["cylinder_switch_overlap"]),
    ("violations.self_collision_safety", {"failure": {"reason": "collision"}}),
    ("benchmark_metrics.collisions.kinds.self_collision", True),
    ("benchmark_metrics.collisions.kinds.cylinder_switch_overlap", True),
    ("benchmark_metrics.collisions.kinds.cylinder_movable_overlap", True),
    ("benchmark_metrics.collisions.kinds.scene_contact_over_threshold", True),
    ("benchmark_metrics.collisions.kinds.pushed_object", True),
    ("final_info.failure_reason", "wrong_object_lifted"),
    ("truncated", True), ("terminated", False), ("duration_s", 50), ("protocol", "v4"),
])
def test_verdict_must_match_details(example, field, bad):
    row = dict(example(True), duration_s=2.1)
    obj = row
    *keys, name = field.split(".")
    for key in keys:
        obj = obj[key]
    obj[name] = bad
    with pytest.raises(ValueError):
        compare.validate_result(row, "p", "seen", "long", row)


def test_light_contact_is_not_a_violation(example):
    row = dict(example(True), duration_s=2.1)
    collisions = row["benchmark_metrics"]["collisions"]
    collisions["any"] = collisions["kinds"]["scene_contact"] = True
    row["violations"]["robot_contact_violations"] = []
    assert compare.validate_result(row, "p", "seen", "long", row)["pass"]


def test_nonfinite_trace_with_matching_digest_is_invalid(tmp_path, example, write_result):
    import numpy as np

    path = tmp_path / "result.json"
    row = example(True)
    write_result(path, row)
    trace = path.with_name("trace.npz")
    with np.load(trace) as archive:
        arrays = dict(archive)
    arrays["qpos"][2, 1] = np.nan
    np.savez_compressed(trace, **arrays)
    row["trace_sha256"] = instructions.sha256(trace.read_bytes())
    with pytest.raises(ValueError, match="non-finite"):
        compare.read_result(path, "p", "seen", "long", row, data=row)


def test_malformed_protocol_is_an_input_error(monkeypatch, tmp_path, example, capsys):
    import sys

    def load(_args):
        row = dict(example(True), protocol="v4")
        return compare.validate_result(row, "p", "seen", "long", row)

    monkeypatch.setattr(compare, "compare", load)
    monkeypatch.setattr(sys, "argv", ["nav2manip-score", "--packages", "seen", "unseen",
                                     "--instructions", "fine", "--results", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        compare.main()
    assert exc.value.code == 2
    assert "protocol must be an object" in capsys.readouterr().err


@pytest.mark.parametrize("field,value", [
    ("bilateral_gripper_target_contact", False), ("bilateral_gripper_target_contact", None),
    ("object_tcp_rel_pos_window_spread", .020001), ("object_tcp_rel_pos_window_spread", -1),
    ("object_tcp_rel_rot_window_spread_rad", .262), ("object_tcp_rel_rot_window_spread_rad", None),
    ("object_tcp_rel_rot_window_spread_rad", float("nan")),
])
def test_v5_score_and_resume_require_bilateral_stable_window(tmp_path, example, write_result, field, value):
    from long_horizon_vla.benchmark import policy_eval

    path = tmp_path / "problems/p/result.json"
    row = example(True)
    if value is None:
        del row["final_info"][field]
    else:
        row["final_info"][field] = value
    write_result(path, row)
    with pytest.raises(ValueError, match="final grasp"):
        compare.read_result(path, "p", "seen", "long", row)
    with pytest.raises(ValueError, match="final grasp"):
        policy_eval.check_resume_protocol(tmp_path, ["p"])


@pytest.mark.parametrize("field,bad", [
    ("grasp_contact", "none"), ("max_grasp_translation_m", 1.0),
    ("max_grasp_rotation_rad", 15), ("max_grasp_rotation_rad", "0.2617993877991494"),
    ("distractor_lift_reference", "settled"), ("distractor_lift_m", 0.0),
    ("monitor_self_collision", 1), ("fail_on_self_collision", 0),
    ("self_collision_policy", "ignore"), ("step_counted_thresholds", []),
    ("step_counted_thresholds.lift_success_hold_steps", 5.0),
    ("step_counted_thresholds.closed_loop_grasp_stability_window_steps", 1),
    ("step_counted_thresholds.closed_loop_grasp_release_hold_steps", True),
])
@pytest.mark.parametrize("missing", [False, True])
def test_v5_requires_consistent_rules(tmp_path, example, write_result, field, bad, missing):
    from long_horizon_vla.benchmark import policy_eval

    write_result(tmp_path / "problems/p/result.json", example(True))
    path = tmp_path / "problems/q/result.json"
    row = dict(example(True), problem_id="q")
    spec = row["protocol"]
    *parents, key = field.split(".")
    for parent in parents:
        spec = spec[parent]
    if missing:
        del spec[key]
    else:
        spec[key] = bad
    write_result(path, row)
    with pytest.raises(ValueError, match="protocol." + field):
        compare.read_result(path, "q", "seen", "long", row)
    with pytest.raises(ValueError, match="protocol." + field):
        policy_eval.check_resume_protocol(tmp_path, ["p", "q"])


def test_v5_score_matches_runtime_limits():
    from long_horizon_vla.runtime import pick_success
    assert protocol.DISTRACTOR_LIFT_M == pick_success.DISTRACTOR_LIFT_M
    for name, steps in protocol.GRASP_STEPS.items():
        assert getattr(pick_success.PickThresholds, name) == steps
    assert protocol.MAX_GRASP_TRANSLATION_M == pick_success.MAX_GRASP_TRANSLATION_M
    assert protocol.MAX_GRASP_ROTATION_RAD == pytest.approx(pick_success.MAX_GRASP_ROTATION_RAD)


@pytest.mark.parametrize("prefix,switch,valid", [
    (0, 0, True), (37, 37, True), (38, 38, False), (42, None, False),
    (0, None, False), (37, 36, False), (False, 0, False), (0, False, False),
])
def test_switch_precedes_complete_hold(tmp_path, example, write_result, prefix, switch, valid):
    from long_horizon_vla.benchmark import policy_eval

    path = tmp_path / "problems/p/result.json"
    row = example(False)  # A violation changes SR but does not waive the grasp requirement.
    row["cylinder"] = {"steps": prefix, "switched_at": switch}
    write_result(path, row)
    for read in (lambda: compare.read_result(path, "p", "seen", "long", row),
                 lambda: policy_eval.check_resume_protocol(tmp_path, ["p"])):
        if valid:
            assert read()
        else:
            with pytest.raises(ValueError, match="cylinder"):
                read()


@pytest.mark.parametrize("change", ["grasp", "audit", "budget", "camera", "initial", "text", "stuck"])
def test_score_and_resume_reject_inconsistent_records(tmp_path, example, write_result, change):
    from long_horizon_vla.benchmark import policy_eval

    row = example(True)
    prompt = {k: row[k] for k in ("instruction", "instruction_sha256")}
    prompt["instruction_source"] = {"source": "package", "version": "sealed_problem_v1"}
    if change == "grasp":
        row.update(task_success=False, failure_reason="wrong_object_lifted",
                   final_info={"final_grasp_stable": False}, **{"pass": False})
        row["benchmark_metrics"].update(spl=protocol.spl_metrics(False, 5, 4),
                                        completion=dict(task_success=False, steps=None, time_s=None))
    elif change == "audit":
        row["initial_state_audit"] = {"status": "failed"}
    elif change == "budget":
        row["protocol"]["max_steps"] = 200
    elif change == "camera":
        row["camera_contract_audit"]["status"] = "failed"
    elif change == "initial":
        row["initial"]["ok"] = False
    elif change == "text":
        row["instruction"] += " changed"
    else:
        row["benchmark_metrics"]["navigation_stuck"] = {"switched_at": None, "cylinder_steps": 42}
    path = tmp_path / "problems/p/result.json"
    write_result(path, row)
    with pytest.raises(ValueError):
        compare.read_result(path, "p", "seen", "long", prompt)
    with pytest.raises(ValueError):
        policy_eval.check_resume_protocol(tmp_path, ["p"], instructions={"p": prompt})


@pytest.mark.parametrize("field", ["checkpoint_id", "policy_name", "normalization_id"])
def test_experiment_identity_is_checked_independently_of_handshake(tmp_path, example, write_result, field):
    from long_horizon_vla.benchmark import policy_eval

    row = dict(example(True), policy_identity={field: "a"})
    write_result(tmp_path / "problems/p/result.json", row)
    assert policy_eval.check_resume_protocol(tmp_path, ["p"], policy_identity={field: "a"})
    for other in ({}, {field: "b"}):
        with pytest.raises(ValueError, match="policy identity"):
            policy_eval.check_resume_protocol(tmp_path, ["p"], policy_identity=other)
        with pytest.raises(ValueError, match="Mixed policy"):
            compare.check_policy([row, dict(row, policy_identity=other)])


def test_zero_step_rejected_handoff_is_a_valid_failure(tmp_path, example, write_result):
    row = example(False)
    row.update(steps=0, cylinder={"steps": 0, "switched_at": 0}, final_info={}, final_grasped=None,
               failure_reason="cylinder_switch_overlap", task_success=False)
    metrics = row["benchmark_metrics"]
    metrics["collisions"]["kinds"].update(self_collision=False, cylinder_switch_overlap=True)
    metrics.update(spl=protocol.spl_metrics(False, 0, 4),
                   completion=dict(task_success=False, steps=None, time_s=None))
    path = tmp_path / "result.json"
    write_result(path, row)
    assert compare.read_result(path, "p", "seen", "long", row)["pass"] is False
