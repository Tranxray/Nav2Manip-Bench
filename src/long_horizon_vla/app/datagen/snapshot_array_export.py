"""Offline binary decoder and array writer for transactional episode export."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import h5py
import numpy as np

from long_horizon_vla.runtime.snapshot import (
    DeformableBodyState, JointState, PhysicsSnapshot, RigidBodyState, RigidBodyStateIndex,
)
from long_horizon_vla.runtime.snapshot_codec import Decoder as SnapshotDecoder
from long_horizon_vla.utils.physics_snapshot_schema import (
    OLD_CONTAINER, NEW_CONTAINER, NEW_FORMAT, SCHEMA_VERSION, FIELDS,
    validate_array_schema,
)


@dataclass(slots=True)
class Joint:
    names: tuple[str, ...]
    prim_path: str | None
    timestamp: float | None
    positions: np.ndarray | None
    velocities: np.ndarray | None
    efforts: np.ndarray | None


@dataclass(slots=True)
class Body:
    prim_path: str
    name: str | None
    position: np.ndarray | None = None
    orientation: np.ndarray | None = None
    vertices: np.ndarray | None = None


@dataclass(slots=True)
class Frame:
    uuid: str
    timestamp: float
    simulation_time: float
    physics_timestep: float | None
    comment: str | None
    paths: tuple[str, ...]
    categories: tuple[str, ...] | None
    positions: np.ndarray
    orientations: np.ndarray
    mapping_hash: str | None
    mapping_hash_algorithm: str | None
    current: list[Joint]
    target: list[Joint]
    legacy: list[Body]
    deformable: list[Body]
    source_version: int = 3

    def as_snapshot(self):
        def joints(items):
            return [JointState(**{name: getattr(j, name) for name in
                    ("names", "prim_path", "timestamp", "positions", "velocities", "efforts")})
                    for j in items]
        return PhysicsSnapshot(
            uuid=self.uuid, timestamp=datetime.fromtimestamp(self.timestamp),
            simulation_time=self.simulation_time, physics_timestep=self.physics_timestep,
            comment=self.comment, rigid_body_state_index=RigidBodyStateIndex(
                prim_paths=list(self.paths), categories=self.categories,
                positions=self.positions, orientations=self.orientations,
                mapping_hash=self.mapping_hash, mapping_hash_algorithm=self.mapping_hash_algorithm),
            current_joint_states=joints(self.current), target_joint_states=joints(self.target),
            rigid_body_states=[RigidBodyState(prim_path=b.prim_path, name=b.name,
                position=b.position, orientation=b.orientation) for b in self.legacy],
            deformable_body_states=[DeformableBodyState(prim_path=b.prim_path,
                name=b.name, vertices=b.vertices) for b in self.deformable])

    def schema(self):
        def shape(a):
            return None if a is None else a.shape
        def joints(items):
            return tuple((j.names, j.prim_path, *(shape(getattr(j, field)) for field in
                         ("positions", "velocities", "efforts"))) for j in items)
        return (self.paths, self.categories, joints(self.current), joints(self.target),
                tuple((b.prim_path, b.name, shape(b.position), shape(b.orientation)) for b in self.legacy),
                tuple((b.prim_path, b.name, shape(b.vertices)) for b in self.deformable))


class Decoder:
    """Expose the column-oriented export view of the runtime decoder."""

    def __init__(self):
        self._decoder = SnapshotDecoder()

    def decode(self, payload):
        return from_snapshot(self._decoder.decode(payload), source_version=int(memoryview(payload)[4]))


def from_snapshot(snapshot, *, source_version=3):
    index = snapshot.rigid_body_state_index
    def joints(items):
        return [Joint(tuple(j.names), j.prim_path, j.timestamp, j.positions,
                      j.velocities, j.efforts) for j in items]
    return Frame(snapshot.uuid, snapshot.timestamp.timestamp(), snapshot.simulation_time,
                 snapshot.physics_timestep, snapshot.comment, tuple(index.prim_paths),
                 None if index.categories is None else tuple(index.categories),
                 np.asarray(index.positions, dtype=np.float64).reshape(-1, 3),
                 np.asarray(index.orientations, dtype=np.float64).reshape(-1, 4),
                 index.mapping_hash, index.mapping_hash_algorithm,
                 joints(snapshot.current_joint_states), joints(snapshot.target_joint_states),
                 [Body(b.prim_path, b.name, b.position, b.orientation) for b in snapshot.rigid_body_states],
                 [Body(b.prim_path, b.name, vertices=b.vertices) for b in snapshot.deformable_body_states], source_version)


def load_frames(path):
    decoder = Decoder()
    with h5py.File(path, "r") as handle:
        node = handle[OLD_CONTAINER]
        if not isinstance(node, h5py.Dataset) or node.attrs.get("format") != "PhysicsSnapshot.to_buffer":
            raise ValueError("Expected binary snapshot input")
        frames = [decoder.decode(node[i]) for i in range(len(node))]
    return frames


STRING = h5py.string_dtype("utf-8")

def _strings(group, name, values):
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=STRING)


def _optional_strings(group, name, values):
    _strings(group, name, [v or "" for v in values])
    group.create_dataset(name + "_present", data=np.asarray([v is not None for v in values], dtype=np.bool_))


def array_layout(handle, frames):
    container = handle.require_group(NEW_CONTAINER)
    container.attrs.update(format=NEW_FORMAT, schema_version=SCHEMA_VERSION, snapshot_buffer_version=3,
                           snapshot_count=np.int64(len(frames)))
    meta = container.create_group("frames")
    _strings(meta, "uuid", [f.uuid for f in frames])
    for field in ("timestamp", "simulation_time"):
        meta.create_dataset(field, data=np.asarray([getattr(f, field) for f in frames], dtype=np.float64))
    meta.create_dataset("physics_timestep", data=np.asarray([
        np.nan if f.physics_timestep is None else f.physics_timestep for f in frames], dtype=np.float64))
    meta.create_dataset("physics_timestep_present", data=np.asarray([
        f.physics_timestep is not None for f in frames], dtype=np.bool_))
    meta.create_dataset("source_buffer_version", data=np.asarray([f.source_version for f in frames], dtype=np.uint8))
    for field in ("comment", "mapping_hash", "mapping_hash_algorithm"):
        _optional_strings(meta, field, [getattr(f, field) for f in frames])
    segments = []
    for i, frame in enumerate(frames):
        key = frame.schema()
        if not segments or key != segments[-1][2]:
            segments.append([i, i + 1, key])
        else:
            segments[-1][1] = i + 1
    root = container.create_group("segments")
    for number, (start, stop, _) in enumerate(segments):
        batch = frames[start:stop]
        first = batch[0]
        segment = root.create_group(f"{number:06d}")
        segment.attrs.update(start=np.int64(start), stop=np.int64(stop))
        rigid = segment.create_group("rigid")
        _strings(rigid, "prim_paths", first.paths)
        rigid.attrs["categories_present"] = first.categories is not None
        _strings(rigid, "categories", first.categories if first.categories is not None else [""] * len(first.paths))
        rigid.create_dataset("positions", data=np.stack([f.positions for f in batch]))
        rigid.create_dataset("orientations", data=np.stack([f.orientations for f in batch]))
        for kind in ("current", "target"):
            joints = segment.require_group("joints").create_group(kind)
            for index, joint in enumerate(getattr(first, kind)):
                group = joints.create_group(f"{index:06d}")
                entries = [getattr(f, kind)[index] for f in batch]
                _strings(group, "names", joint.names)
                group.attrs.update(prim_path=joint.prim_path or "", prim_path_present=joint.prim_path is not None)
                group.create_dataset("timestamp", data=np.asarray([
                    np.nan if j.timestamp is None else j.timestamp for j in entries]))
                group.create_dataset("timestamp_present", data=np.asarray([j.timestamp is not None for j in entries], dtype=np.bool_))
                for field in FIELDS:
                    group.create_dataset(field + "_present", data=np.asarray([
                        getattr(j, field) is not None for j in entries], dtype=np.bool_))
                    if getattr(joint, field) is not None:
                        group.create_dataset(field, data=np.stack([getattr(j, field) for j in entries]))
        for kind in ("legacy", "deformable"):
            bodies = segment.create_group(kind)
            for index, body in enumerate(getattr(first, kind)):
                group = bodies.create_group(f"{index:06d}")
                group.attrs.update(prim_path=body.prim_path, name=body.name or "", name_present=body.name is not None)
                for field in (("position", "orientation") if kind == "legacy" else ("vertices",)):
                    value = getattr(body, field)
                    group.attrs[field + "_present"] = value is not None
                    if value is not None:
                        group.create_dataset(field, data=np.stack([getattr(getattr(f, kind)[index], field) for f in batch]))
    return {"layout": NEW_FORMAT, "schema_version": SCHEMA_VERSION, "segments": len(segments),
            "frame_count": len(frames), "rigid_counts": [len(frames[s[0]].paths) for s in segments]}


def build_array_snapshot_image(source):
    """Decode and build once in memory; the caller owns transactional publication."""
    frames = load_frames(source)
    # The core driver is available on supported h5py versions without relying
    # on the newer File.in_memory convenience API.
    with h5py.File("snapshot-memory", "w", driver="core", backing_store=False,
                   libver="earliest", block_size=8 * 1024 * 1024) as handle:
        info = array_layout(handle, frames)
        validate_array_schema(handle[NEW_CONTAINER])
        handle.flush()
        image = handle.id.get_file_image()
    return image, info
