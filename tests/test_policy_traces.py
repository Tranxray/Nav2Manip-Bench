"""Synthetic tests for archived policy and certificate evidence, without simulation."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest

from tools import check_policy_traces as audit


def series(ticks, x, vx=None):
    q = np.zeros((len(x), 36))
    q[:, 0] = x
    v = np.zeros_like(q)
    if vx is not None:
        v[:, 0] = vx
    # Accumulate independently of the checker's precomputed clock.
    t = [0.]
    for _ in x[1:]:
        value = t[-1]
        for _ in range(ticks):
            value += 0.0005
        t.append(value)
    return dict(qpos=q, qvel=v, time=np.array(t))


def archive(**arrays):
    stream = BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def initial(state):
    return np.r_[0., state["qpos"][0], state["qvel"][0]]


@pytest.fixture
def episode(v5_rules):
    states = series(100, [0., 1.001, 2.001], [9., 2., 2.])
    raw = archive(**states)
    clock = float(states["time"][-1])
    row = {
        "trace_sha256": sha256(raw).hexdigest(), "status": "completed", "track": "short",
        "evaluation_protocol": audit.protocol.EVALUATION_PROTOCOL,
        "time_limit_s": 60., "steps": 2, "policy_stats": {"steps": 2}, "duration_s": .1,
        "physics_duration_s": clock, "failure_reason": None, "time_limit_reached": False,
        "protocol": dict(**v5_rules, control_dt=.05, physics_steps_per_action=100, max_steps=1200,
                         time_limit_s=60., judgement_hz=20.),
        "task_success": True, "pass": False, "violations": {"violated": True},
        "benchmark_metrics": {
            "version": audit.protocol.BENCHMARK_METRICS_VERSION,
            "completion": dict(task_success=True, steps=2, time_s=.1, physics_time_s=clock),
            "spl": dict(reference="certificate_base_path", reference_path_m=1.,
                        path_length_m=2., success=True, spl=.5),
        },
    }
    return row, raw, initial(states), 36, {"kind": "expert", "reference_path_m": 1.}


def test_base_pose_before_integration_and_violation_gate(episode):
    result = audit.check_policy(*episode)
    assert result["qpos_path_error_m"] == pytest.approx(.001)
    assert result["path_length_m"] == 2.
    assert result["completion_spl"] == .5 and result["paper_spl"] == 0
    assert result["duration_s"] != result["physics_duration_s"]


@pytest.mark.parametrize(("field", "bad"), [
    ("protocol.grasp_contact", "none"), ("protocol.max_grasp_translation_m", 1.0),
    ("steps", 3), ("trace_sha256", "bad"), ("duration_s", .11), ("physics_duration_s", .1),
    ("pass", True), ("time_limit_reached", True),
    ("benchmark_metrics.spl.path_length_m", 2.001), ("benchmark_metrics.spl.spl", .5000001),
    ("benchmark_metrics.spl.reference_path_m", 1.01), ("benchmark_metrics.spl.success", 1),
    ("benchmark_metrics.completion.physics_time_s", .1), ("protocol.physics_steps_per_action", 99),
])
def test_reject_inconsistent_result(episode, field, bad):
    obj = episode[0]
    *keys, name = field.split(".")
    for key in keys:
        obj = obj[key]
    obj[name] = bad
    with pytest.raises(ValueError, match=name if name != "spl" else "SPL"):
        audit.check_policy(*episode)


def test_rejected_handoff_is_a_request_without_a_step(episode):
    row = episode[0]
    row.update(failure_reason="cylinder_switch_overlap", task_success=False)
    metrics = row["benchmark_metrics"]
    metrics["completion"] = dict(task_success=False, steps=None, time_s=None, physics_time_s=None)
    metrics["spl"].update(success=False, spl=0.)
    with pytest.raises(ValueError, match="policy_stats.steps"):
        audit.check_policy(*episode)
    row["policy_stats"]["steps"] = 3
    assert audit.check_policy(*episode)["steps"] == 2


def test_clock_checks_every_sample_and_validates_dimensions():
    states = series(100, [0., 1., 2.])
    with pytest.raises(ValueError, match="velocity dimension"):
        audit._trace(archive(**states), 100, 42)
    states["time"][1] = .05
    with pytest.raises(ValueError, match=r"time\[1\]"):
        audit._trace(archive(**states), 100, 36)
    states["qvel"][1, 4] = np.nan
    with pytest.raises(ValueError, match="qvel"):
        audit._trace(archive(**states), 100, 36)


def test_expert_stride_final_and_exact_heading_exception():
    states = series(50, [0., 5., 3., 2., 1., 3.])
    s0 = initial(states)
    s0[3] = .5
    raw = archive(**states)
    summary = dict(steps=5, duration_s=.125, initial_state_sha256="new", control_hz=40.)
    problem = dict(certificate=summary)
    cert = dict(summary, initial_state_sha256="old", trace_sha256=sha256(raw).hexdigest(),
                trace_base_qpos_adr=audit.BASE, status="certified",
                base_path=dict(stride=4, x_y_yaw=[[0., 0., 0.], [1., 0., 0.]], final=[3., 0., 0.]))
    files = {"certificate/certify.json": json.dumps(cert), "certificate/trace.npz": raw}
    with pytest.raises(ValueError, match="Unexplained"):
        audit.reference(problem, s0, 36, files.__getitem__)
    problem["heading_variant"] = dict(version="heading_variant_v1", delta_deg=28.65,
                                      old_initial_state_sha256="old", old_yaw=0., new_yaw=.5)
    report = audit.reference(problem, s0, 36, files.__getitem__)
    assert report["reference_path_m"] == 3. and report["kind"] == "old_heading"
    s0[1] += .001
    with pytest.raises(ValueError, match="S0"):
        audit.reference(problem, s0, 36, files.__getitem__)


def test_reference_only_uses_navigation_witness():
    problem = dict(certificate=dict(certification_type="feasibility", expert_certificate=False))
    cert = dict(status="reference_only", reference_path_m=5.,
                base_path=dict(x_y_yaw=[[0., 0., 0.], [3., 4., 0.]], final=None))
    nav = dict(path_xy=[[0., 0.], [3., 4.]], path_length_m=5.)

    def read(key):
        return json.dumps({"certificate/feasibility.json": {"witness": {"navigation": nav}},
                           "certificate/certify.json": cert}[key])

    assert audit.reference(problem, None, 36, read) == {"kind": "feasibility", "reference_path_m": 5.}
    nav["path_xy"][1].reverse()
    with pytest.raises(ValueError, match="witness"):
        audit.reference(problem, None, 36, read)


def test_worker_artifacts_require_opt_in_and_a_matching_problem(tmp_path):
    path = tmp_path / "output/problems/p/result.json"
    worker = tmp_path / "worker/p"
    worker.mkdir(parents=True)
    (worker / "trace.npz").write_bytes(b"trace")
    row = {"problem_id": "p", "artifacts_dir": str(worker)}
    with pytest.raises(FileNotFoundError):
        audit._policy_file(path, row, None)
    with pytest.raises(ValueError, match="outside"):
        audit._policy_file(path, row, tmp_path / "output")
    assert audit._policy_file(path, row, tmp_path) == b"trace"
    row["problem_id"] = "other"
    with pytest.raises(ValueError, match="wrong problem"):
        audit._policy_file(path, row, tmp_path)


def test_missing_episode_is_localized_and_suppresses_score(tmp_path, monkeypatch):
    (tmp_path / "problems").mkdir()
    report = tmp_path / "report.json"
    monkeypatch.setattr(audit, "cases", lambda *_: {"missing": (None,) * 5})
    assert audit.main(["--packages", str(tmp_path), "--instructions", "fine", "--results", str(tmp_path),
                       "--output", str(report)]) == 1
    result = json.loads(report.read_bytes())
    assert "Missing result.json" in result["problems"]["missing"]["error"]
    assert result["summary"]["errors"] == 1 and "paper_spl" not in result["summary"]


def test_cli_checks_sealed_inputs_and_reports_original_prompt_version(tmp_path, episode, example, monkeypatch):
    row, trace, s0, nv, _ = episode
    root, result = tmp_path / "release", tmp_path / "output"
    folder = result / "problems/short0"
    folder.mkdir(parents=True)
    row.update(split="seen", problem_id="short0", instruction="Pick up the cup",
               instruction_source={"version": "historical"})
    row["instruction_sha256"] = sha256(row["instruction"].encode()).hexdigest()
    # The short trace represents a failed pick. A successful pick needs five hold steps.
    template = example(False)
    for key in ("initial", "camera_contract_audit", "policy_metadata_sha256",
                "navigation_entered_target_3m", "navigation_entered_target_3m_step",
                "navigation_minimum_target_distance_m", "navigation_entered_target_3m_distance_m", "cylinder"):
        row[key] = template[key]
    row["protocol"] = {**template["protocol"], **row["protocol"]}
    row.update(task_success=False, failure_reason="wrong_object_lifted")
    row["benchmark_metrics"]["collisions"] = template["benchmark_metrics"]["collisions"]
    row["benchmark_metrics"]["completion"].update(task_success=False, steps=None, time_s=None, physics_time_s=None)
    row["benchmark_metrics"]["spl"].update(success=False, spl=0.)
    (folder / "trace.npz").write_bytes(trace)
    checksums = []

    def write(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        checksums.append(json.dumps({"path": name, "sha256": digest}))
        return digest

    write("benchmark.json", dict(split="seen", version=audit.instructions.TASK_VERSION))
    for track in ("short", "long"):
        write(f"tracks/{track}/manifest.json",
              dict(track=track, problems=[dict(problem_id=f"{track}{i}") for i in range(400)]))
    summary = dict(initial_state_sha256=sha256(s0.tobytes()).hexdigest(),
                   certification_type="feasibility", expert_certificate=False)
    problem = dict(split="seen", problem_id="short0", track="short", certificate=summary,
                   target=dict(language_instruction="Grab the cup"))
    pid_hash = write("problems/short0/problem.json", problem)
    prompt_hash = write("instructions/sample/annotations.jsonl",
                        dict(split="seen", problem_id="short0", track="short",
                             problem_sha256=pid_hash, instruction=row["instruction"]))
    row["instruction_source"]["sha256"] = prompt_hash
    (folder / "result.json").write_text(json.dumps(row))
    monkeypatch.setitem(audit.instructions.PAPER_RELEASES, "fine", ("sample", prompt_hash))
    write("problems/short0/initial_state.npz",
          archive(integration_state=s0, model__dof_damping=np.ones(nv)))
    cert = "problems/short0/certificate/"
    write(cert + "certify.json", dict(status="reference_only", reference_path_m=1.,
                                     base_path=dict(x_y_yaw=[[0, 0, 0], [1, 0, 0]], final=None)))
    write(cert + "feasibility.json",
          dict(witness=dict(navigation=dict(path_xy=[[0, 0], [1, 0]], path_length_m=1.))))
    (root / "checksums.jsonl").write_text("\n".join(checksums))
    report = tmp_path / "report.json"
    command = ["--packages", str(root), "--results", str(result), "--instructions", "fine",
               "--problems", "short0", "--output", str(report)]
    assert audit.main(command) == 0
    assert json.loads(report.read_bytes())["summary"]["instruction_versions"] == {"historical": 1}
    for key in ("grasp_contact", "max_grasp_translation_m"):
        saved = row["protocol"].pop(key)
        (folder / "result.json").write_text(json.dumps(row))
        assert audit.main(command) == 1
        assert f"protocol.{key}" in json.loads(report.read_bytes())["problems"]["short0"]["error"]
        row["protocol"][key] = saved
    (folder / "result.json").write_text(json.dumps(row))
    (root / cert / "certify.json").write_text("{}")
    assert audit.main(command) == 1
    assert "Package checksum" in json.loads(report.read_bytes())["problems"]["short0"]["error"]


@pytest.mark.parametrize("mutation", ["step", "distance", "minimum", "target", "miss", None])
def test_reach_recomputed_at_first_entry_even_if_robot_leaves(mutation):
    from nav2manip_score import records

    row = dict(problem_id="p", steps=3, navigation_target_world_xy=[4., 0.],
               navigation_entered_target_3m=True, navigation_entered_target_3m_step=1,
               navigation_entered_target_3m_distance_m=3., navigation_minimum_target_distance_m=2.)
    xy = [(0., 0.), (1., 0.), (2., 0.), (0., 0.)]
    if mutation == "step":
        row.update(navigation_entered_target_3m_step=2, navigation_entered_target_3m_distance_m=2.)
    elif mutation == "distance":
        row.update(navigation_entered_target_3m_distance_m=2.5)
    elif mutation == "minimum":
        row.update(navigation_minimum_target_distance_m=1.5)
    elif mutation == "target":
        row.update(navigation_target_world_xy=[4., 1.])
    elif mutation == "miss":
        row.update(navigation_entered_target_3m=False, navigation_entered_target_3m_step=None,
                   navigation_entered_target_3m_distance_m=None, navigation_minimum_target_distance_m=4.)
    records.check_navigation("p", row)
    if mutation is None:
        records.check_reach_samples(row, xy, [4., 0.])
    else:
        with pytest.raises(ValueError):
            records.check_reach_samples(row, xy, [4., 0.])


@pytest.mark.parametrize("change", [None, "clock", "position", "width", "missed_entry"])
def test_scorer_checks_observed_path_and_clock(tmp_path, change):
    from nav2manip_score import records

    state = series(100, [0., 1.001, 2.001], [9., 2., 2.])
    row = dict(problem_id="p", steps=2, navigation_target_world_xy=[4., 0.],
               navigation_entered_target_3m=True, navigation_entered_target_3m_step=1,
               navigation_entered_target_3m_distance_m=3., navigation_minimum_target_distance_m=2.,
               benchmark_metrics={"spl": {"path_length_m": 2.}})
    if change == "clock":
        state["time"][1] += .007
    elif change == "position":
        state["qpos"][1, 1] += .3
    elif change == "width":
        state["qvel"] = state["qvel"][:, :1].copy()
    elif change == "missed_entry":
        row.update(navigation_entered_target_3m_step=2, navigation_entered_target_3m_distance_m=2.)
    raw = archive(**state)
    (tmp_path / "trace.npz").write_bytes(raw)

    def verify():
        records.verify_trace(tmp_path / "result.json", "p", sha256(raw).hexdigest(), 2,
                             row=row, start=([4., 0.], [0., 0.]))

    if change is None:
        verify()
    else:
        with pytest.raises(ValueError):
            verify()
