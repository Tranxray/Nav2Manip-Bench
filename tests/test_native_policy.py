"""Integration of policy timing, prompt selection and the native command source."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from long_horizon_vla.benchmark import native_policy as policy
from long_horizon_vla.benchmark.config import file_sha256
from long_horizon_vla.runtime.commands import AgentCommand
from long_horizon_vla.runtime.policy_client import ACTION_NAMES, OPENPI_STATE_NAMES


class Client:
    def __init__(self):
        self.metadata = dict(
            protocol_version=1, action_schema="momanip_delta_eef_v1",
            observation_schema="momanip_openpi_state22_v1", gripper_state_mode="width",
            state_dim=22, output_action_dim=11, action_horizon=5,
            action_names=list(ACTION_NAMES), state_names=list(OPENPI_STATE_NAMES),
            image_keys=[], control_dt=.05,
        )
        self.calls = []

    def infer(self, request):
        self.calls.append(request)
        return {"actions": np.ones((self.metadata["action_horizon"], 11), dtype=np.float32)}


@pytest.fixture
def problem(tmp_path):
    root = tmp_path / "problems" / "case"
    root.mkdir(parents=True)
    (root / "problem.json").write_text(json.dumps({
        "problem_id": "case", "track": "short", "target": {"language_instruction": "pick box"},
    }))
    return root


@pytest.mark.parametrize("interval", [1, 5])
def test_online_stream(problem, monkeypatch, interval):
    client = Client()
    if interval == 1:
        client.metadata.update(recommended_replan_steps=1, action_horizon=1)
    states, replans, indices = [], [], []

    def sample():
        states.append(len(states))
        return np.full(22, states[-1], dtype=np.float32)

    def convert(action, *, replan):
        replans.append(replan)
        np.testing.assert_array_equal(action, np.ones(11))
        return AgentCommand(metadata={"ik_ok": len(replans) != 3})

    def simulate(root, scene, source, *, record, on_step, online):
        assert not record and online
        for command in source.stream(None, None, "robot"):
            assert command.metadata[policy.ROBOT_CONTACTS_OFF]
        return {"outcome": "commands_exhausted", "steps": len(states)}, None

    monkeypatch.setattr(policy, "PolicyState", lambda *args: SimpleNamespace(sample=sample))
    monkeypatch.setattr(policy, "_run", simulate)
    result = policy.evaluate_policy(
        problem, problem, client, max_steps=7,
        controller_factory=lambda *args: SimpleNamespace(convert=convert),
        on_action=lambda i, *args: indices.append(i),
    )
    assert result["duration_s"] == pytest.approx(.35)
    assert result["outcome"] == "step_limit"
    assert result["policy_stats"]["ik_failures"] == 1
    assert result["image_source"] == "none"
    assert indices == states == list(range(7))
    assert result["replan_steps"] == interval
    assert replans == [i % interval == 0 for i in range(7)]
    assert [request["step"] for request in client.calls] == list(range(0, 7, interval))
    assert client.calls[1]["prompt"] == "pick box"
    assert (client.calls[1]["observation/state"] == interval).all()


@pytest.mark.parametrize("limit", [0, True, -1, 1201, 2.5])
def test_policy_step_budget(problem, limit):
    with pytest.raises(ValueError, match="max_steps"):
        policy.evaluate_policy(problem, problem, Client(), max_steps=limit)


def test_wrong_control_period_rejected_before_scene_load(problem):
    client = Client()
    client.metadata["control_dt"] = .025
    with pytest.raises(ValueError, match="20 Hz"):
        policy.evaluate_policy(problem, problem, client)


def test_camera_calibration_binding(problem):
    target = problem.parents[1] / "datasets/case/extras/episode_000000/ep_meta.json"
    target.parent.mkdir(parents=True)
    config = dict(scene_config={"sensors": [{"name": "head"}]})
    target.write_text(json.dumps({"episode_extra_info": {"render_config": config}}))
    info = {"dataset": {"ep_meta_sha256": file_sha256(target)}}
    assert policy._sensors(problem, info) == [{"name": "head"}]
    target.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        policy._sensors(problem, info)


def test_optional_transport_arrays():
    pytest.importorskip("websockets.sync.client")
    msgpack = pytest.importorskip("msgpack")
    from long_horizon_vla.agent.policy import msgpack_numpy

    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    msg = msgpack_numpy.unpackb(msgpack_numpy.packb({"image": rgb}))
    np.testing.assert_array_equal(msg["image"], rgb, strict=True)
    for dtype, shape in (("O", [1]), ("u1", [1]), ("u1", [-1])):
        wire = {b"__ndarray__": True, b"data": bytes(8), b"dtype": dtype, b"shape": shape}
        with pytest.raises(ValueError):
            msgpack_numpy.unpackb(msgpack.packb(wire))
