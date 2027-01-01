"""Read the single indexed rigid-body snapshot in each problem.

These are archived records. The simulator separately restores a live scene
from the matching episode's physics.h5 using its own backend types.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from long_horizon_vla.runtime.commands import JointState
from long_horizon_vla.utils.physics_snapshot_schema import OLD_CONTAINER, integer, text


@dataclass
class RigidIndex:
    prim_paths: list[str]
    categories: list[str]
    positions: list[list[float]]
    orientations: list[list[float]]
    mapping_hash: str
    mapping_hash_algorithm: str


@dataclass
class InitialSnapshot:
    uuid: str
    timestamp: datetime
    simulation_time: float
    physics_timestep: float
    comment: str
    current_joint_states: list[JointState]
    target_joint_states: list[JointState]
    rigid_body_state_index: RigidIndex


def _robot(group):
    if set(group) != {"000000"}:
        raise ValueError(f"Expected one robot at {group.name}")
    record = group["000000"]
    timestamp = float(record.attrs["timestamp"])
    return JointState(names=record["names"].asstr()[()].tolist(),
                      prim_path=text(record.attrs["prim_path"]),
                      timestamp=None if np.isnan(timestamp) else timestamp,
                      positions=record["positions"][()], velocities=record["velocities"][()],
                      efforts=record["efforts"][()] if "efforts" in record else None)


def read_snapshot(path: Path, index: int = 0) -> InitialSnapshot:
    if index != 0:
        raise IndexError(index)
    with h5py.File(path, "r") as file:
        stream = file[OLD_CONTAINER]
        if (text(stream.attrs["format"]) != "PhysicsSnapshot.to_hdf5"
                or integer(stream.attrs["snapshot_version"], "snapshot_version") != 3
                or integer(stream.attrs["snapshot_count"], "snapshot_count") != 1
                or set(stream) != {"snapshot_000000"}):
            raise ValueError(f"Expected one structured v3 snapshot in {path}")
        frame = stream["snapshot_000000"]
        if len(frame["deformable_body_states"]) or set(frame) != {
            "current_joint_states", "target_joint_states", "deformable_body_states", "rigid_indexed"
        }:
            raise ValueError(f"Unexpected state groups in {path}")
        attrs = frame.attrs
        rigid = RigidIndex([], [], [], [], text(attrs["mapping_hash"]), text(attrs["mapping_hash_algorithm"]))
        bodies = frame["rigid_indexed"]
        for i in range(len(bodies)):
            body = bodies[f"{i:06d}"]
            pos, quat = body["position"][()], body["orientation"][()]
            if pos.shape != (3,) or quat.shape != (4,):
                raise ValueError(f"Invalid pose at {body.name}")
            rigid.prim_paths.append(text(body.attrs["prim_path"]))
            rigid.categories.append(text(body.attrs["category"]))
            rigid.positions.append(pos.tolist())
            rigid.orientations.append(quat.tolist())
        return InitialSnapshot(
            uuid=text(attrs["uuid"]), timestamp=datetime.fromtimestamp(float(attrs["timestamp"])),
            simulation_time=float(attrs["simulation_time"]), physics_timestep=float(attrs["physics_timestep"]),
            comment=text(attrs["comment"]), current_joint_states=[_robot(frame["current_joint_states"])],
            target_joint_states=[_robot(frame["target_joint_states"])], rigid_body_state_index=rigid,
        )
