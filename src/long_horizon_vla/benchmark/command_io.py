"""Read and write the expert command records."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from long_horizon_vla.runtime.commands import AgentCommand, JointState, RigidBodyState

_FORMAT = "AgentCommand.to_hdf5"


def _record(group: h5py.Group, key: str) -> dict:
    dataset = group[key]
    if not isinstance(dataset, h5py.Dataset) or dataset.shape != ():
        raise ValueError(f"expected scalar JSON in {group.name}/{key}")
    value = json.loads(dataset[()])
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {dataset.name}")
    return value


def _command(group: h5py.Group) -> AgentCommand:
    if group.attrs.get("format") != _FORMAT:
        raise ValueError("unexpected action format")
    fields = _record(group, "command")
    # Only the two state lists contain tagged records. All other fields,
    # including gripper widths and the phase-specific metadata, are plain JSON.
    for key, kind, cls in (
        ("joint_states", "joint_state", JointState),
        ("rigid_body_states", "rigid_body_state", RigidBodyState),
    ):
        records = fields.get(key, [])
        if not isinstance(records, list):
            raise ValueError(f"expected a list for {key}")
        states = []
        for record in records:
            if record.get("__envflow_type__") != kind:
                raise ValueError(f"expected a {kind} record")
            states.append(cls(**record["data"]))
        fields[key] = states
    return AgentCommand(metadata=_record(group, "metadata"), command=fields)


def read_commands(
    path: Path, count: int, none_steps: list[int]
) -> list[AgentCommand | None]:
    """Decode in numerical step order, restoring explicit no-command steps."""
    if type(count) is not int or count < 0:
        raise ValueError("invalid command count")
    if not isinstance(none_steps, list) or any(
        type(i) is not int or not 0 <= i < count for i in none_steps
    ):
        raise ValueError("invalid none_command_steps")
    absent = set(none_steps)
    commands = []
    with h5py.File(path, "r") as file:
        stream = file["agent_command/agent_commands_binary"]
        if stream.attrs.get("format") != _FORMAT:
            raise ValueError(f"unexpected command stream format in {path}")
        if stream.attrs.get("action_count") != count or len(stream) != count:
            raise ValueError(f"command count mismatch in {path}")
        for index in range(count):
            try:
                action = stream[f"action_{index:06d}"]
                commands.append(None if index in absent else _command(action))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid command {index} in {path}: {exc}") from exc
    return commands


def _json_value(value):
    """Leave unspecified joint components as JSON null on disk."""
    if isinstance(value, (np.generic, np.ndarray)):
        return _json_value(value.tolist())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def write_command(stream: h5py.Group, index: int, command: AgentCommand | None) -> None:
    """Append the applied command in the same format as the packaged reader."""
    if index == 0:
        stream.attrs["format"] = _FORMAT
    if index != len(stream):
        raise ValueError("Non-sequential command index")
    command = command if command is not None else AgentCommand()
    fields = dict(command.command)
    for key, kind in (("joint_states", "joint_state"), ("rigid_body_states", "rigid_body_state")):
        fields[key] = [{"__envflow_type__": kind, "data": asdict(state)}
                       for state in fields.get(key, ())]
    action = stream.create_group(f"action_{index:06d}")
    action.attrs["format"] = _FORMAT
    action["metadata"] = json.dumps(_json_value(command.metadata), allow_nan=False)
    action["command"] = json.dumps(_json_value(fields), allow_nan=False)
    stream.attrs["action_count"] = index + 1
