"""Read v0.2 certificate records without a simulator or a command writer."""

import json

import h5py
import numpy as np
import pytest

from long_horizon_vla.benchmark import certify, evalworld, state_io
from long_horizon_vla.benchmark.config import file_sha256
from long_horizon_vla.runtime.commands import AgentCommand, JointState, RigidBodyState


@pytest.fixture
def certificate(tmp_path):
    joint = {
        "names": ["head", "arm"],
        "positions": [0.1, 0.2],
        "velocities": [None, 0.0],
        "efforts": None,
        "timestamp": None,
        "prim_path": "/robot",
    }
    body = {
        "prim_path": "/robot",
        "name": "chassis",
        "position": [1, 2, 3],
        "orientation": [0, 0, 0, 1],
    }
    command = {
        "joint_states": [{"__envflow_type__": "joint_state", "data": joint}],
        "rigid_body_states": [{"__envflow_type__": "rigid_body_state", "data": body}],
        "gripper_widths": {"left_gripper": 0.0, "right_gripper": 0.05},
    }
    path = tmp_path / "commands.h5"
    with h5py.File(path, "w") as file:
        stream = file.create_group("agent_command/agent_commands_binary", track_order=True)
        stream.attrs["format"] = "AgentCommand.to_hdf5"
        stream.attrs["action_count"] = 3
        for index in (2, 0, 1):
            action = stream.create_group(f"action_{index:06d}")
            action.attrs["format"] = "AgentCommand.to_hdf5"
            action["metadata"] = json.dumps({"phase": "vln_nav", "step": index})
            action["command"] = json.dumps(command if index == 0 else {})
    meta = {
        "format": state_io.COMMAND_FORMAT,
        "command_count": 3,
        "none_command_steps": [1],
        "commands_h5_sha256": file_sha256(path),
    }
    (tmp_path / "commands.meta.json").write_text(json.dumps(meta))
    return tmp_path


def test_decodes_expert_command(certificate):
    first, absent, empty = state_io.load_commands(certificate)
    assert absent is None
    assert isinstance(empty, AgentCommand)
    assert empty.metadata["step"] == 2
    assert empty.command["joint_states"] == []
    assert first.metadata == {"phase": "vln_nav", "step": 0}
    assert first.command["gripper_widths"]["right_gripper"] == 0.05

    (joint,) = first.command["joint_states"]
    assert isinstance(joint, JointState)
    assert joint.names == ["head", "arm"]
    np.testing.assert_array_equal(joint.positions, [0.1, 0.2])
    np.testing.assert_array_equal(joint.velocities, [np.nan, 0.0])
    assert joint.efforts is None

    (body,) = first.command["rigid_body_states"]
    assert isinstance(body, RigidBodyState)
    assert body.name == "chassis"
    np.testing.assert_array_equal(body.position, [1, 2, 3])
    np.testing.assert_array_equal(body.orientation, [0, 0, 0, 1])


def test_eval_command_preserves_original_record(certificate):
    first, absent, _ = state_io.load_commands(certificate)
    replay = evalworld.eval_command(first)
    assert evalworld.eval_command(absent) is None
    assert replay.metadata["phase"] == "policy_rollout"
    assert replay.metadata["certificate_source_phase"] == "vln_nav"
    assert first.metadata == {"phase": "vln_nav", "step": 0}
    replay.command["joint_states"][0].positions[0] = 1.0
    assert first.command["joint_states"][0].positions[0] == 0.1


def test_bad_hash_prevents_hdf5_read(certificate):
    (certificate / "commands.h5").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="hash mismatch"):
        state_io.load_commands(certificate)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("format", "unknown", "command format"),
        ("command_count", 4, "count mismatch"),
        ("none_command_steps", [-1], "none_command_steps"),
        ("none_command_steps", [3], "none_command_steps"),
    ],
)
def test_bad_manifest(certificate, field, value, message):
    path = certificate / "commands.meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match=message):
        state_io.load_commands(certificate)


def test_unknown_record_type(certificate):
    path = certificate / "commands.h5"
    with h5py.File(path, "r+") as file:
        item = file["agent_command/agent_commands_binary/action_000000/command"]
        item[()] = item[()].replace(b'"joint_state"', b'"unknown"')
    manifest = certificate / "commands.meta.json"
    meta = json.loads(manifest.read_text())
    meta["commands_h5_sha256"] = file_sha256(path)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="invalid command 0.*joint_state"):
        state_io.load_commands(certificate)


def test_verify_dispatch_preserves_certificate(tmp_path, monkeypatch):
    def verify(project, run_dir, candidate, *, label, replay):
        return {"passed": True, "label": label, "replay": replay}

    monkeypatch.setattr(certify, "verify", verify)
    result = certify.run(tmp_path, tmp_path, tmp_path, mode="verify", label="package")
    assert result["passed"] and result["replay"] and result["label"] == "package"
    with pytest.raises(ValueError, match="unsupported certificate operation"):
        certify.run(tmp_path, tmp_path, tmp_path, mode="certify")
    assert not (tmp_path / "certify.json").exists()
