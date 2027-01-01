"""Mutable benchmark snapshots with indexed poses and SNSP v2/v3 transport."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import math

import numpy as np

from .commands import JointState, RigidBodyState
from .records import Record, new_id


@dataclass
class RigidBodyStateIndex(Record):
    prim_paths: list[str] = field(default_factory=list)
    positions: list = field(default_factory=list)
    orientations: list = field(default_factory=list)
    categories: list[str] | None = None
    mapping_hash: str | None = None
    mapping_hash_algorithm: str | None = None

    def __post_init__(self):
        self.prim_paths = list(self.prim_paths)
        n = len(self.prim_paths)
        if len(set(self.prim_paths)) != n:
            raise ValueError("Duplicate rigid body mapping")
        if self.categories is not None:
            self.categories = list(self.categories)
            if len(self.categories) != n:
                raise ValueError("Rigid category count differs from path count")
        for name, dim in (("positions", 3), ("orientations", 4)):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != (n, dim) and not (n == 0 and values.shape == (0,)):
                raise ValueError(f"Expected rigid {name} with shape {(n, dim)}")
            # Existing task accessors replace individual rows in place.
            setattr(self, name, values.tolist())


@dataclass
class DeformableBodyState(Record):
    prim_path: str
    name: str | None = None
    vertices: np.ndarray | None = None

    def __post_init__(self):
        if self.vertices is not None:
            self.vertices = np.array(self.vertices, dtype=np.float64)
            if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
                raise ValueError("Expected vertices shaped (n, 3)")


@dataclass
class PhysicsSnapshot(Record):
    uuid: str = field(default_factory=new_id)
    timestamp: datetime = field(default_factory=datetime.now)
    simulation_time: float = 0.
    physics_timestep: float | None = None
    comment: str | None = None
    rigid_body_state_index: RigidBodyStateIndex = field(default_factory=RigidBodyStateIndex)
    rigid_body_states: list[RigidBodyState] = field(default_factory=list)
    deformable_body_states: list[DeformableBodyState] = field(default_factory=list)
    current_joint_states: list[JointState] = field(default_factory=list)
    target_joint_states: list[JointState] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.timestamp, str):
            self.timestamp = datetime.fromisoformat(self.timestamp)
        for value in (self.simulation_time, self.physics_timestep):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Invalid snapshot time")
        self.rigid_body_state_index = RigidBodyStateIndex.model_validate(self.rigid_body_state_index)
        for name, cls in (("rigid_body_states", RigidBodyState),
                          ("deformable_body_states", DeformableBodyState),
                          ("current_joint_states", JointState), ("target_joint_states", JointState)):
            values = getattr(self, name)
            setattr(self, name, [cls(**v) if isinstance(v, dict) else v for v in values])

    @staticmethod
    def compute_mapping_hash(prim_paths):
        digest = hashlib.blake2b(digest_size=16)
        for path in prim_paths:
            digest.update((path + "\n").encode("utf-8"))
        return digest.hexdigest()

    def to_dict(self):
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, value):
        return cls.model_validate(value)

    def to_hdf5(self, group):
        from long_horizon_vla.utils.physics_snapshot_io import write_frame

        write_frame(group, self)

    @classmethod
    def from_hdf5(cls, group):
        from long_horizon_vla.utils.physics_snapshot_io import read_frame

        return read_frame(group)

    @classmethod
    def from_buffer(cls, data):
        from .snapshot_codec import Decoder

        return Decoder().decode(data)

    def to_buffer(self, *, version=None):
        from .snapshot_codec import encode

        return encode(self, version=version)
