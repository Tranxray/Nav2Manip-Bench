"""Offline tests for paired paper metrics and exact benchmark coverage."""
import json

import pytest

from nav2manip_score import instructions, protocol
from tools import report_paper_metrics as paper


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def experiment(tmp_path, monkeypatch, example, write_result):
    # One episode per split/track keeps the filesystem fixture small.
    monkeypatch.setattr(paper, "TRACK_SIZE", 1)
    packages = [tmp_path / split for split in ("seen", "unseen")]
    entries = {style: [] for style in paper.STYLES}
    for i, package in enumerate(packages):
        split = package.name
        write(package / "benchmark.json", {"version": instructions.TASK_VERSION, "split": split})
        for j, track in enumerate(("short", "long")):
            pid = f"{split}_{track}"
            labels = ([], ["C2", "N2"], ["C3"], ["C4"])[2 * i + j]
            write(package / "tracks" / track / "manifest.json",
                  {"problems": [{"problem_id": pid, "case_labels": labels}]})
            identity = dict(problem_id=pid, split=split, track=track)
            path = package / "problems" / pid / "problem.json"
            write(path, dict(identity, case_labels={"labels": labels},
                             target={"language_instruction": "sealed"}))
            write(path.parent / "certificate/certify.json",
                  {"base_path": {"x_y_yaw": [[0, 0, 0], [3, 0, 0]], "final": [3, 1, 0]}})
            for style in paper.STYLES:
                text = f"{style} {pid}"
                prompt = dict(instruction=text, instruction_sha256=instructions.sha256(text.encode()))
                entries[style].append(dict(identity, **prompt, problem_sha256=instructions.sha256(path.read_bytes())))
                overlap = pid == "unseen_long" and style == "coarse"
                collision = pid == "seen_long"
                completed = pid != "unseen_short" and not overlap
                reason = "cylinder_switch_overlap" if overlap else "time_limit" if not completed else None
                steps = 20 * (1 + 2 * i + j)
                if reason == "time_limit":
                    steps = 1200
                row = example(completed and not collision)
                row["protocol"]["max_steps"] = int(protocol.TIME_LIMITS_S[track] * 20)
                row.update(identity, **prompt, time_limit_s=protocol.TIME_LIMITS_S[track],
                           task_success=completed, failure_reason=reason, case_labels=labels,
                           violations={"violated": collision or overlap}, steps=steps,
                           navigation_entered_target_3m=True, final_grasped=completed)
                kinds = dict.fromkeys(paper.VIOLATIONS, False)
                kinds.update(self_collision=collision, cylinder_switch_overlap=overlap)
                row["benchmark_metrics"].update(
                    spl=protocol.spl_metrics(completed, 5, 4), collisions={"kinds": kinds},
                    completion=dict(task_success=completed, steps=steps if completed else None,
                                    time_s=steps / 20 if completed else None))
                if overlap:
                    row["cylinder"] = {"steps": steps, "switched_at": steps}
                if not completed:
                    row["final_info"] = {}
                write_result(tmp_path / style / "problems" / pid / "result.json", row)
    for style, rows in entries.items():
        content = "\n".join(map(json.dumps, rows)).encode()
        monkeypatch.setitem(instructions.PAPER_RELEASES, style, (style, instructions.sha256(content)))
        for path in (tmp_path / style / "problems").glob("*/result.json"):
            row = json.loads(path.read_text())
            row["instruction_source"] = {"source": "manifest", "sha256": instructions.sha256(content)}
            write(path, row)
        for package in packages:
            path = package / "instructions" / style / "annotations.jsonl"
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
    return ["--packages", *map(str, packages), "--fine", str(tmp_path / "fine"),
            "--coarse", str(tmp_path / "coarse")]


def test_paired_tables(experiment, capsys):
    paper.main(experiment)
    report = json.loads(capsys.readouterr().out)
    assert report["table_1"]["fine"]["all"] == 50
    assert report["table_1"]["coarse"]["unseen_long"] == 0
    assert report["table_3"] == {"fine": 100, "coarse": 0, "average_SR": 50}
    assert report["table_10"]["fine"] == {
        "n": 4, "SR": 50, "CR": 75, "SPL": 40, "median_completion_s": 2,
        "reach_3m": 100, "final_grasp": 75, "violated": 25, "self_collision": 25, "switch_overlap": 0,
    }
    assert report["table_10"]["coarse"]["switch_overlap"] == 25
    groups = report["table_11"]["fine"]
    assert groups["obstacle_aware_manipulation"] == {"n": 2, "SR": 50, "CR": 100}
    assert groups["disambiguation"] == {"n": 1, "SR": 0, "CR": 100}
    assert groups["regular"]["SR"] == 100
    assert groups["manipulation_aware_navigation"]["CR"] == 0
    outcomes = report["table_12"]["fine"]
    assert outcomes["time_limit"] == outcomes["completed_with_violation"] == 25
    assert sum(outcomes.values()) == 100


def test_unseen_long_requires_exact_subset(experiment, tmp_path, capsys):
    argv = [*experiment, "--scope", "unseen-long"]
    with pytest.raises(SystemExit):
        paper.main(argv)
    captured = capsys.readouterr()
    assert "extra results" in captured.err and not captured.out
    for style in paper.STYLES:
        for path in (tmp_path / style / "problems").glob("*/result.json"):
            if path.parent.name != "unseen_long":
                path.unlink()
    paper.main(argv)
    report = json.loads(capsys.readouterr().out)
    assert report["n_per_instruction"] == 1
    assert report["table_3"] == {"fine": 100, "coarse": 0, "average_SR": 50}
    assert "table_1" not in report and "table_10" not in report


@pytest.mark.parametrize("bad", ["missing", "duplicate", "prompt", "release", "problem", "labels",
                                 "protocol", "incomplete", "time", "failure", "flag", "violation"])
def test_invalid_experiment_emits_no_scores(experiment, tmp_path, capsys, bad):
    path = tmp_path / "coarse/problems/seen_short/result.json"
    if bad == "missing":
        path.unlink()
    elif bad == "duplicate":
        experiment.append(str(tmp_path / "coarse"))
    elif bad == "release":
        (tmp_path / "seen/instructions/fine/annotations.jsonl").write_bytes(b"")
    elif bad == "problem":
        target = tmp_path / "seen/problems/seen_short/problem.json"
        target.write_bytes(target.read_bytes() + b" ")
    else:
        row = json.loads(path.read_text())
        if bad == "time":
            row["benchmark_metrics"]["completion"]["time_s"] = 99
        elif bad == "violation":
            row["benchmark_metrics"]["collisions"]["kinds"]["pushed_object"] = True
        else:
            row.update({
                "prompt": {"instruction": "incorrect"},
                "protocol": {"evaluation_protocol": "different"},
                "incomplete": {"status": "policy_error"},
                "labels": {"case_labels": ["N2"]},
                "failure": {"failure_reason": "time_limit"},
                "flag": {"final_grasped": "False"},
            }[bad])
        write(path, row)
    with pytest.raises(SystemExit) as exc:
        paper.main(experiment)
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_disjoint_shards_and_no_completions(experiment, tmp_path, capsys, write_result):
    # Split the Coarse run over two roots and give every Coarse task a timeout.
    shard = tmp_path / "shard"
    for path in (tmp_path / "coarse/problems").glob("*/result.json"):
        row = json.loads(path.read_text())
        row.update({"pass": False, "task_success": False, "failure_reason": "time_limit",
                    "steps": int(20 * row["time_limit_s"]), "duration_s": row["time_limit_s"],
                    "violations": {"violated": False},
                    "final_grasped": False, "final_info": {}})
        row["benchmark_metrics"].update(
            spl=protocol.spl_metrics(False, 5, 4),
            collisions={"kinds": dict.fromkeys(paper.VIOLATIONS, False)},
            completion=dict(task_success=False, steps=None, time_s=None))
        if row["split"] == "seen":
            path.unlink()
            path = shard / "problems" / row["problem_id"] / "result.json"
        row["final_info"] = {}
        write_result(path, row)
    paper.main([*experiment, "--coarse", str(shard)])
    report = json.loads(capsys.readouterr().out)
    assert report["table_10"]["coarse"]["median_completion_s"] is None
    assert report["table_10"]["coarse"]["SPL"] == 0


@pytest.mark.parametrize("bad", ["size", "split", "version", "labels", "track", "timeout"])
def test_rejects_incorrect_scope_or_package(experiment, tmp_path, capsys, bad):
    if bad == "version":
        write(tmp_path / "seen/benchmark.json", {"split": "seen", "version": "0.1.3"})
    elif bad == "split":
        experiment[2] = experiment[1]
    elif bad == "timeout":
        path = tmp_path / "fine/problems/unseen_short/result.json"
        write(path, dict(json.loads(path.read_text()), steps=1))
    else:
        path = tmp_path / "seen/tracks/short/manifest.json"
        manifest = json.loads(path.read_text())
        if bad == "size":
            manifest["problems"].clear()
        elif bad == "track":
            manifest["problems"][0]["problem_id"] = "seen_long"
        else:
            manifest["problems"][0]["case_labels"] = ["C2"]
        write(path, manifest)
    with pytest.raises(SystemExit) as exc:
        paper.main(experiment)
    assert exc.value.code == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("change", ["interval", "certificate"])
def test_paper_protocol_uses_archived_interval_and_reference(experiment, tmp_path, change):
    if change == "interval":
        path = tmp_path / "fine/problems/seen_short/result.json"
        row = json.loads(path.read_text())
        row["protocol"]["replan_steps"] = 25
        write(path, row)
    else:
        write(tmp_path / "seen/problems/seen_short/certificate/certify.json",
              {"base_path": {"x_y_yaw": [[0, 0, 0], [1, 0, 0]], "final": None}})
    with pytest.raises(SystemExit) as error:
        paper.main(experiment)
    assert error.value.code == 2


@pytest.mark.parametrize("change", ["metadata", "trace", "grasp"])
def test_paper_tables_require_consistent_evidence(experiment, tmp_path, capsys, change):
    path = tmp_path / "coarse/problems/seen_short/result.json"
    if change == "trace":
        path.with_name("trace.npz").unlink()
    elif change == "metadata":
        for item in (tmp_path / "coarse/problems").glob("*/result.json"):
            write(item, dict(json.loads(item.read_text()), policy_metadata_sha256="c" * 64))
    else:
        write(path, dict(json.loads(path.read_text()), final_grasped=False))
    with pytest.raises(SystemExit) as error:
        paper.main(experiment)
    assert error.value.code == 2 and not capsys.readouterr().out
