import json

import numpy as np

from long_horizon_vla.benchmark.policy_diagnostics import PolicyDiagnostics
from long_horizon_vla.runtime.commands import AgentCommand, JointState
from long_horizon_vla.runtime.cylinder import CylinderRules, Prefix


def _request(step):
    return {"observation/state": np.arange(22, dtype=np.float32),
            "observation/images": {"head": np.full((4, 4, 3), step, np.uint8)}, "step": step}


def _capture(count, switch):
    log = PolicyDiagnostics()
    prefix = Prefix(None, CylinderRules())
    prefix.hold({"arm": 0.5}, {"right_gripper": 0.04})
    for step in range(count):
        if step % 5 == 0:
            request = _request(step)
            log.request(request, prefix)
            request["observation/images"]["head"].fill(255)
            actions = np.full((50, 11), step, np.float32)
            log.response(actions)
            actions.fill(255)
        command = AgentCommand(command={
            "joint_states": [JointState(["arm"], [0.55 if step == switch else 0.5])],
            "gripper_widths": {"right_gripper": 0.04},
        })
        log.command(step, command, prefix)
        assert prefix.moves_other_parts(command) == (step == switch)
        if step == switch:
            prefix.switched_at = step
        command.command["joint_states"][0].positions[0] = -1.
    return log, prefix


def test_preserves_request_for_rejected_switch_command(tmp_path):
    log, prefix = _capture(28, 27)
    prefix.switch_overlaps = [{"pair": "arm|scene", "penetration_m": 0.05}]
    summary = log.save(tmp_path, prefix)
    assert summary["commands"] == 28 and summary["switched_at"] == 27
    with np.load(tmp_path / summary["file"], allow_pickle=False) as data:
        meta = json.loads(data["manifest"].tobytes())
        assert meta["switch_overlaps"] == prefix.switch_overlaps
        row = meta["commands"][-1]
        assert row["step"] == 27 and row["request_step"] == 25
        assert row["joint_delta_rad"]["arm"] > meta["rules"]["joint_motion_threshold_rad"]
        assert row["command"]["command"]["joint_states"][0]["positions"] == [0.55]
        request = meta["requests"][-1]
        assert np.all(data[request["images"]["head"]] == 25)
        assert np.all(data[request["actions"]] == 25)


def test_keeps_recent_rgb_at_handoff_and_end_only(tmp_path):
    log, prefix = _capture(90, 26)
    summary = log.save(tmp_path, prefix)
    assert summary["image_steps"] == [0, 15, 20, 25, 75, 80, 85]
    assert summary["commands"] == 90 and summary["requests"] == 18


def test_inference_failure_keeps_unanswered_request(tmp_path):
    log = PolicyDiagnostics()
    log.request(_request(0), None)
    with np.load(tmp_path / log.save(tmp_path, None)["file"], allow_pickle=False) as data:
        request = json.loads(data["manifest"].tobytes())["requests"][0]
        assert "actions" not in request
        assert data[request["state"]].shape == (22,)


def test_capture_or_write_error_never_raises(tmp_path):
    log = PolicyDiagnostics()
    log.request({}, None)
    assert "error" in log.save(tmp_path, None)
    log, prefix = _capture(10, 3)
    assert "error" in log.save(tmp_path / "absent", prefix)
    assert not list(tmp_path.iterdir())


def test_inspector_and_replay_keep_the_rejected_action(tmp_path):
    import pytest

    from tools.inspect_policy_diagnostics import inspect_step
    from tools.replay_policy_actions import read_chunks

    log, prefix = _capture(28, 27)
    log.requests[-1]["actions"][2] = 99
    path = tmp_path / log.save(tmp_path, prefix)["file"]
    view = inspect_step(path)
    assert view["step"] == 27 and view["request_step"] == 25
    assert view["action"] == [99.] * 11
    assert view["action"] == read_chunks(path, 28, 5)[25][2].tolist()
    assert inspect_step(path, 4)["request_step"] == 0
    with pytest.raises(ValueError, match="No request or command"):
        inspect_step(path, 28)
    with pytest.raises(ValueError, match="command sequence"):
        read_chunks(path, 27, 5)
    with pytest.raises(ValueError, match="request steps"):
        read_chunks(path, 28, 10)


def test_trace_comparison_reports_earliest_difference():
    from tools.replay_policy_actions import first_difference

    a = np.arange(18).reshape(6, 3)
    assert first_difference(a, a.copy()) is None
    assert first_difference(a[:-1], a) == 5
    assert first_difference(a[:, 0], a[1:, 0]) == 0
    b = a.copy()
    b[2, 1] += 1
    assert first_difference(a, b) == 2


def test_replay_restores_stored_control_targets(tmp_path):
    from tools.replay_policy_actions import read_stream, restore_command, target_difference

    log, prefix = _capture(3, 2)
    command = log.commands[2]["command"]
    command["command"]["rigid_body_states"] = [
        {"prim_path": "/robot", "position": [1., 2., 3.], "orientation": [0., 0., 0., 1.]}
    ]
    path = tmp_path / log.save(tmp_path, prefix)["file"]
    _, records = read_stream(path, 3, 5)
    a, b = restore_command(records[2]), restore_command(records[2])
    assert not any(target_difference(a, b).values())
    a.command["rigid_body_states"][0].position[0] += 1.
    a.command["joint_states"][0].positions[0] += 0.25
    assert target_difference(a, b) == {
        "joint_rad": 0.25, "gripper_m": 0., "position": 1., "orientation": 0.,
    }
    assert records[2]["command"]["joint_states"][0]["positions"] == [0.55]


def test_replay_stdout_contains_only_json(monkeypatch, capsys):
    import sys
    from tools import replay_policy_actions as replay

    def simulate(*args, **kwargs):
        print("worker diagnostic")
        return {"matches": True, "audit": kwargs["audit_substeps"]}

    monkeypatch.setattr(replay, "replay", simulate)
    monkeypatch.setattr(sys, "argv", ["replay", "--package", ".", "--bundle", ".", "--episode", ".",
                                     "--input", "commands", "--audit-substeps"])
    assert replay.main() == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"matches": True, "audit": True}
    assert "worker diagnostic" in output.err


def test_substep_audit_records_transient_motion_and_cleans_up(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from long_horizon_vla.benchmark import evalworld
    from tools.replay_policy_actions import substep_monitor

    callbacks = {}
    sim = SimpleNamespace(physics_callback_exists=callbacks.__contains__,
                          add_physics_callback=lambda k, f, priority: callbacks.update({k: f}),
                          remove_physics_callback=callbacks.pop)
    env = SimpleNamespace(_require_simulator=lambda: sim)
    world = SimpleNamespace(env=env, task=SimpleNamespace(task_info={}))
    positions = [0, 0.025, 0]
    displacement = []
    monitor = SimpleNamespace(step=lambda i: displacement.append(positions[i]),
                              summary=lambda t: {"moved": ["cup"] if max(displacement) > 0.01 else [],
                                                 "robot_contact_violations": []})
    monkeypatch.setattr(evalworld, "ViolationMonitor", lambda *args: monitor)
    with substep_monitor(world, {}) as audit:
        for _ in positions:
            callbacks["replay_substep_audit"]()
    assert audit["samples"] == 3 and audit["moved"] == ["cup"]
    assert not callbacks
    with pytest.raises(RuntimeError):
        with substep_monitor(world, {}):
            raise RuntimeError
    assert not callbacks
