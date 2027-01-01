"""SNSP v2 (named bodies) and v3 (indexed bodies) in little-endian wire order."""

from __future__ import annotations

from datetime import datetime
import math
import struct
from uuid import UUID

import numpy as np

from .snapshot import (
    DeformableBodyState, JointState, PhysicsSnapshot, RigidBodyState, RigidBodyStateIndex,
)


class Cursor:
    def __init__(self, payload, strings):
        self.buffer = memoryview(payload)
        self.offset = 8
        self.strings = strings

    def take(self, size):
        end = self.offset + size
        if size < 0 or end > len(self.buffer):
            raise ValueError("Truncated snapshot buffer")
        start = self.offset
        self.offset = end
        return start

    def number(self, fmt):
        return struct.unpack_from(fmt, self.buffer, self.take(struct.calcsize(fmt)))

    def string(self):
        length, = self.number("<I")
        if length == 0xFFFFFFFF:
            return None
        start = self.take(length)
        raw = bytes(self.buffer[start:start + length])
        if raw not in self.strings:
            self.strings[raw] = raw.decode("utf-8")
        return self.strings[raw]

    def optional_float(self):
        value, = self.number("<d")
        return None if math.isnan(value) else value

    def array(self, optional=False):
        ndim, = self.number("<B")
        if ndim == 0xFF:
            if optional:
                return None
            raise ValueError("Required array has a None marker")
        shape = self.number("<" + "I" * ndim) if ndim else ()
        count = math.prod(shape)
        start = self.take(count * 8)
        array = np.frombuffer(self.buffer, dtype="<f8", count=count, offset=start)
        return array.reshape(shape) if shape else array


def _norm(value):
    return None if value is None else value.strip()


class Decoder:
    def __init__(self):
        self.strings = {}

    def joints(self, cursor, count):
        out = []
        for _ in range(count):
            n, = cursor.number("<I")
            names = [_norm(cursor.string()) or "" for _ in range(n)]
            if any(not name for name in names):
                raise ValueError("Joint name cannot be empty")
            arrays = []
            for _ in range(3):
                array = cursor.array(optional=True)
                if array is not None:
                    if array.ndim != 1 or len(array) not in (0, n):
                        raise ValueError("Joint array shape/length does not match names")
                    if np.isinf(array).any():
                        raise ValueError("Joint values must be finite or NaN")
                    if not len(array):
                        array = None
                arrays.append(array)
            path = _norm(cursor.string())
            timestamp = cursor.optional_float()
            if timestamp is not None and not math.isfinite(timestamp):
                raise ValueError("Joint timestamp must be finite")
            out.append(JointState(names=names, prim_path=path, timestamp=timestamp,
                                  positions=arrays[0], velocities=arrays[1], efforts=arrays[2]))
        return out

    def decode(self, payload):
        data = memoryview(payload)
        if len(data) < 8 or bytes(data[:4]) != b"SNSP":
            raise ValueError("Invalid or truncated snapshot header")
        version = data[4]
        if version not in (2, 3):
            raise ValueError(f"Unsupported snapshot version: {version}")
        cursor = Cursor(data, self.strings)
        simulation_time, = cursor.number("<d")
        timestep = cursor.optional_float()
        if simulation_time < 0 or (timestep is not None and timestep < 0):
            raise ValueError("Snapshot times cannot be negative")
        stamp, = cursor.number("<d")
        # Preserve Python datetime's microsecond conversion before writing back.
        timestamp = datetime.fromtimestamp(stamp)
        raw_uuid = _norm(cursor.string())
        if not raw_uuid:
            raise ValueError("Missing snapshot UUID")
        uid = str(UUID(raw_uuid.replace("_", "-"))).replace("-", "_")
        nr, nd, nc, nt = cursor.number("<IIII")
        if nr > (len(data) - cursor.offset) // 74:
            raise ValueError("Rigid count exceeds remaining buffer bounds")
        legacy = []
        if version == 2:
            for _ in range(nr):
                path, name = _norm(cursor.string()), _norm(cursor.string())
                legacy.append(RigidBodyState(path, cursor.array(), cursor.array(), name))
            nr = 0
        positions = np.empty((nr, 3), dtype=np.float64)
        orientations = np.empty((nr, 4), dtype=np.float64)
        paths, categories = [], []
        has_categories = False
        for i in range(nr):
            paths.append(_norm(cursor.string()) or "")
            position, orientation = cursor.array(), cursor.array()
            if position.shape != (3,) or orientation.shape != (4,):
                raise ValueError("Rigid pose arrays must have shapes (3,) and (4,)")
            positions[i] = position
            orientations[i] = orientation
            category = cursor.string()
            has_categories |= bool(category)
            categories.append(_norm(category) or "")
        deformable = []
        for _ in range(nd):
            path, name = _norm(cursor.string()), _norm(cursor.string())
            vertices = cursor.array(optional=True)
            if not path or (vertices is not None and (vertices.ndim != 2 or vertices.shape[1] != 3)):
                raise ValueError("Invalid deformable path or vertices")
            deformable.append(DeformableBodyState(prim_path=path, name=name, vertices=vertices))
        current, target = self.joints(cursor, nc), self.joints(cursor, nt)
        mapping = algorithm = None
        if version == 3:
            mapping, algorithm = _norm(cursor.string()), _norm(cursor.string())
        comment = _norm(cursor.string())
        if cursor.offset != len(data):
            raise ValueError("Unconsumed trailing bytes in snapshot")
        return PhysicsSnapshot(
            uuid=uid, timestamp=timestamp, simulation_time=simulation_time, physics_timestep=timestep,
            comment=comment, rigid_body_state_index=RigidBodyStateIndex(
                prim_paths=paths, categories=categories if has_categories else None,
                positions=positions, orientations=orientations,
                mapping_hash=mapping, mapping_hash_algorithm=algorithm,
            ),
            rigid_body_states=legacy, deformable_body_states=deformable,
            current_joint_states=current, target_joint_states=target,
        )


def encode(snapshot: PhysicsSnapshot, *, version=None):
    """Serialize indexed snapshots as v3, retaining named legacy bodies in v2."""
    index = snapshot.rigid_body_state_index
    if version is None:
        version = 2 if snapshot.rigid_body_states else 3
    if version not in (2, 3) or (version == 2 and index.prim_paths) or (
        version == 3 and snapshot.rigid_body_states
    ):
        raise ValueError("Snapshot version incompatible with rigid body representation")

    out = bytearray(b"SNSP" + struct.pack("<I", version))

    def string(value):
        if value is None:
            out.extend(b"\xff" * 4)
        else:
            encoded = value.encode("utf-8")
            out.extend(struct.pack("<I", len(encoded)))
            out.extend(encoded)

    def number(value):
        out.extend(struct.pack("<d", math.nan if value is None else value))

    def array(value):
        if value is None:
            out.append(255)
            return
        a = np.asarray(value, dtype="<f8")
        out.append(a.ndim)
        out.extend(struct.pack("<" + "I" * a.ndim, *a.shape))
        out.extend(a.tobytes())

    number(snapshot.simulation_time)
    number(snapshot.physics_timestep)
    number(snapshot.timestamp.timestamp())
    string(snapshot.uuid)
    bodies = index.prim_paths if version == 3 else snapshot.rigid_body_states
    out.extend(struct.pack("<IIII", len(bodies), len(snapshot.deformable_body_states),
                           len(snapshot.current_joint_states), len(snapshot.target_joint_states)))
    for i, body in enumerate(bodies):
        if version == 3:
            string(body)
            array(index.positions[i])
            array(index.orientations[i])
            string(index.categories[i] if index.categories is not None else None)
        else:
            string(body.prim_path)
            string(body.name)
            array(body.position)
            array(body.orientation)
    for body in snapshot.deformable_body_states:
        string(body.prim_path)
        string(body.name)
        array(body.vertices)
    for state in snapshot.current_joint_states + snapshot.target_joint_states:
        out.extend(struct.pack("<I", len(state.names)))
        for name in state.names:
            string(name)
        for values in (state.positions, state.velocities, state.efforts):
            array(values)
        string(state.prim_path)
        number(state.timestamp)
    if version == 3:
        string(index.mapping_hash)
        string(index.mapping_hash_algorithm)
    string(snapshot.comment)
    return memoryview(out)
