"""Record inspection validates archived data without importing the live backends."""
import json
from types import SimpleNamespace

import pytest

from long_horizon_vla.benchmark import records, state_io
from long_horizon_vla.benchmark.config import write_json


@pytest.fixture
def problem(tmp_path, monkeypatch):
    root = tmp_path / "certificate"
    root.mkdir()
    info = {"problem_id": "p", "track": "short", "split": "seen",
            "certificate": {"initial_state_sha256": "state"}}
    write_json(tmp_path / "problem.json", info)
    snapshot = SimpleNamespace(current_joint_states=[SimpleNamespace(names=["elbow"])],
                               rigid_body_state_index=SimpleNamespace(prim_paths=["/cup"]))
    monkeypatch.setattr(state_io, "load_state", lambda path: (
        None, {"geom": []}, snapshot, {"integration_state_sha256": "state"}))
    return root, info


def test_inspect_expert_and_tail(problem, monkeypatch):
    root, _ = problem
    (root / "commands.h5").touch()
    monkeypatch.setattr(state_io, "load_commands", lambda directory: [None, None, None])
    meta = {"command_count": 3}
    write_json(root / "commands.meta.json", meta)

    def trace(name, count):
        return state_io.save_trace(root / name, qpos=[[0.]] * count, qvel=[[0.]] * count,
                                   time=list(range(count)))

    cert = {"initial_state_sha256": "state", "commands": meta, "steps": 2,
            "trace_sha256": trace("trace.npz", 3),
            "tail": {"steps": 1, "trace_sha256": trace("tail_trace.npz", 1)}}
    write_json(root / "certify.json", cert)
    result = records.inspect_problem(root.parent)
    assert result["replay_eligible"] and result["states"] == 3
    assert result["tail_steps"] == 1 and result["commands"] == 3
    (root / "tail_trace.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        records.inspect_problem(root.parent)
    cert["tail"]["trace_sha256"] = trace("tail_trace.npz", 2)
    write_json(root / "certify.json", cert)
    with pytest.raises(ValueError, match="Wrong number"):
        records.inspect_problem(root.parent)


def test_static_certificate_never_requests_actions(problem):
    root, info = problem
    info["certificate"].update(certification_type="feasibility", expert_certificate=False)
    write_json(root.parent / "problem.json", info)
    (root / "feasibility.json").write_text(json.dumps({"valid": True}))
    result = records.inspect_problem(root.parent)
    assert not result["replay_eligible"] and "commands" not in result
    info["certificate"]["initial_state_sha256"] = "different"
    write_json(root.parent / "problem.json", info)
    with pytest.raises(ValueError, match="differs"):
        records.inspect_problem(root.parent)


def test_evaluation_tasks_exclude_demonstrations(problem):
    root, info = problem
    info["certificate"].update(certification_type="evaluation_only", reference_path_m=1.75)
    write_json(root.parent / "problem.json", info)
    write_json(root / "benchmark.json", {})
    result = records.inspect_problem(root.parent)
    assert not result["replay_eligible"] and result["reference_path_m"] == 1.75
    (root / "commands.h5").touch()
    with pytest.raises(ValueError, match="rules only"):
        records.inspect_problem(root.parent)
