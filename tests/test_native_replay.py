"""Checks independent of MuJoCo and the compiled scene files."""
import json

import numpy as np
import pytest

from long_horizon_vla.benchmark import native_replay as native
from long_horizon_vla.runtime.clearance import ClearanceGrid


def states():
    return dict(qpos=np.zeros((3, 5)), qvel=np.zeros((3, 4)), time=np.array([0., .025, .05]))


def test_strict_state_comparison():
    assert native.compare(states(), states(), 0)["bitwise_identical"]
    actual = states()
    actual["qvel"][1, 2] = -0.
    actual["time"][2] += 1e-15
    result = native.compare(states(), actual, 232)
    assert not result["bitwise_identical"] and result["first_difference"] == 233
    assert result["arrays"]["qvel"]["component"] == 2
    assert result["arrays"]["time"]["first_state"] == 234


@pytest.mark.parametrize("bad", [np.array([0., np.inf, 2.]), np.zeros(2), np.zeros(3, dtype=np.float32)])
def test_malformed_trace(bad):
    with pytest.raises(ValueError):
        native.compare(states(), dict(states(), time=bad), 0)


def test_scene_file_binding(tmp_path):
    file = tmp_path / "model.mjb"
    file.write_bytes(b"expected")
    hashes = {file.name: native.file_sha256(file)}
    native._check_files(tmp_path, hashes, [file.name])
    file.write_bytes(b"different")
    with pytest.raises(ValueError, match="binding mismatch"):
        native._check_files(tmp_path, hashes, [file.name])
    with pytest.raises(ValueError, match="manifest"):
        native._check_files(tmp_path, {"../unexpected": "a"}, [file.name])


def test_static_certificate_rejected_before_model_load(tmp_path):
    root = tmp_path / "certificate"
    root.mkdir()
    (root / "feasibility.json").write_text("{}")
    (tmp_path / "problem.json").write_text(json.dumps({
        "certificate": {"certification_type": "feasibility", "expert_certificate": False}
    }))
    with pytest.raises(ValueError, match="initial state"):
        native.replay(tmp_path, tmp_path / "missing")


def test_clearance_includes_platform_and_static_obstacles():
    grid = ClearanceGrid(np.arange(25).reshape(5, 5), [-2, -2], 1,
                         [([0, 0], [[0, -1], [1, 0]], [.7, .4])])
    assert grid.clearance_at([-2, 2]) == 0.
    assert grid.clearance_at([0, 0]) == -.4
    assert grid.clearance_at([0, 1]) == pytest.approx(.3)
    assert grid.clearance_at([1, 0]) == pytest.approx(.6)
    assert grid.clearance_at([-5, 0]) == -np.inf


def test_replay_preserves_independently_observed_endpoint(monkeypatch, tmp_path):
    # A valid recording may disagree with a new judge. Never split the
    # observed trajectory on the recorded step to mask the discrepancy.
    cert = dict(status="certified", steps=2, commands={"control_dt_s": 0.025},
                initial_model_state_sha256={}, final_info={"success": True}, violations={})
    (tmp_path / "problem.json").write_text("{}")
    root = tmp_path / "certificate"
    root.mkdir()
    (root / "certify.json").write_text(json.dumps(cert))
    monkeypatch.setattr(native.records, "replay_kind", lambda *args: "expert")
    monkeypatch.setattr(native.records, "inspect_problem", lambda *args: {"tail_steps": 1})
    monkeypatch.setattr(native.state_io, "load_commands", lambda *args: [None] * 3)
    monkeypatch.setattr(native.state_io, "load_state", lambda *args: (None, {}, None, {}))

    def run(problem, scene, commands, *, record, on_step):
        assert record and len(commands) == 3
        return {"success_step": 3, "final_info": {"success": True}, "pass": True,
                "violations": {}, "cylinder": None}, {}

    monkeypatch.setattr(native, "_run", run)
    result = native.replay(tmp_path, tmp_path)
    assert result["success_step"] == 3
    assert result["certificate_checks"]["success_step"] is False
    assert result["match"] is False and result["main"] is result["tail"] is None


def test_support_annotations_bound_to_active_platform():
    from types import SimpleNamespace
    from long_horizon_vla.benchmark.native_format import bind_surface, support_surface

    task = SimpleNamespace(task_info={"target_placement_mode": "floor"})
    assert support_surface(task) is None
    task.task_info.update(target_placement_mode="/desk", active_platform={"prim_path": "/desk"})
    task._active_platform_spec = SimpleNamespace(
        prim_path="/desk", surface_local_center_xy=[0, 0], surface_local_half_extents_xy=[0.4, 0.8],
        surface_local_z=0.92, surface_z=None, asset_config_path="private",
    )
    surface = support_surface(task)
    assert "asset_config_path" not in surface
    enriched = bind_surface(task.task_info, surface)
    assert enriched["active_platform"]["surface_local_z"] == 0.92
    assert task.task_info["active_platform"] == {"prim_path": "/desk"}
    for bad in (None, {"prim_path": "/desk"}, dict(surface, prim_path="/other")):
        with pytest.raises(ValueError, match="support surface"):
            bind_surface(task.task_info, bad)
