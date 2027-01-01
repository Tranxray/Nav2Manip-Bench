"""Read binary, structured and array snapshots through one project interface."""
from __future__ import annotations

from bisect import bisect_right
from datetime import datetime
import operator
from pathlib import Path

import h5py
import numpy as np
from long_horizon_vla.runtime.snapshot import (
    DeformableBodyState, JointState, PhysicsSnapshot, RigidBodyState, RigidBodyStateIndex,
)
from long_horizon_vla.utils.physics_snapshot_schema import (
    FIELDS, NEW_CONTAINER, OLD_CONTAINER, text, validate_array_schema,
)

_DEFAULT = object()
GROUP_NAME, DATASET_NAME = OLD_CONTAINER.split("/")


def _open_hdf5_for_read(path, *, swmr, open_timeout_seconds):
    import time

    deadline = time.monotonic() + open_timeout_seconds
    while True:
        try:
            return h5py.File(path, "r", swmr=swmr)
        except OSError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(remaining, 0.1))


def read_frame(group):
    """Read the benchmark's numbered rigid, deformable and joint records."""
    attrs = group.attrs
    if text(attrs.get("buffer_magic", "SNSP")) != "SNSP" or attrs.get("buffer_version", 3) not in (2, 3):
        raise ValueError(f"Unsupported snapshot at {group.name}")

    def records(kind):
        entries = group.get(kind, {})
        return [entries[key] for key in sorted(entries)]

    def number(attributes, name):
        value = float(attributes.get(name, np.nan))
        return None if np.isnan(value) else value

    def joints(kind):
        return [JointState(
            names=item["names"].asstr()[()].tolist(),
            prim_path=text(item.attrs.get("prim_path", "")) or None,
            timestamp=number(item.attrs, "timestamp"),
            **{key: item[key][()] for key in FIELDS if key in item},
        ) for item in records(kind)]

    def bodies(kind, cls, fields):
        return [cls(
            prim_path=text(item.attrs["prim_path"]), name=text(item.attrs.get("name", "")) or None,
            **{key: item[key][()] for key in fields if key in item},
        ) for item in records(kind)]

    rigid = records("rigid_indexed")
    categories = [text(item.attrs.get("category", "")) for item in rigid]
    index = RigidBodyStateIndex(
        prim_paths=[text(item.attrs["prim_path"]) for item in rigid],
        categories=categories if any(categories) else None,
        positions=[item["position"][()] for item in rigid],
        orientations=[item["orientation"][()] for item in rigid],
        mapping_hash=text(attrs.get("mapping_hash", "")) or None,
        mapping_hash_algorithm=text(attrs.get("mapping_hash_algorithm", "")) or None,
    )
    return PhysicsSnapshot(
        uuid=text(attrs["uuid"]), timestamp=datetime.fromtimestamp(float(attrs["timestamp"])),
        simulation_time=float(attrs["simulation_time"]), physics_timestep=number(attrs, "physics_timestep"),
        comment=text(attrs.get("comment", "")) or None, rigid_body_state_index=index,
        rigid_body_states=bodies("rigid_body_states", RigidBodyState, ("position", "orientation")),
        deformable_body_states=bodies("deformable_body_states", DeformableBodyState, ("vertices",)),
        current_joint_states=joints("current_joint_states"), target_joint_states=joints("target_joint_states"),
    )


def write_frame(group, snapshot):
    rigid = snapshot.rigid_body_state_index
    group.attrs.update(
        buffer_magic="SNSP", buffer_version=3, uuid=snapshot.uuid,
        timestamp=snapshot.timestamp.timestamp(), simulation_time=snapshot.simulation_time,
        physics_timestep=np.nan if snapshot.physics_timestep is None else snapshot.physics_timestep,
        comment=snapshot.comment or "", mapping_hash=rigid.mapping_hash or "",
        mapping_hash_algorithm=rigid.mapping_hash_algorithm or "",
        deformable_mapping_hash="", deformable_mapping_hash_algorithm="",
    )
    if rigid.prim_paths:
        target = group.create_group("rigid_indexed")
        for i, path in enumerate(rigid.prim_paths):
            item = target.create_group(f"{i:06d}")
            item.attrs.update(prim_path=path, mj_body_id=-1,
                              category=rigid.categories[i] if rigid.categories else "")
            item["position"] = rigid.positions[i]
            item["orientation"] = rigid.orientations[i]

    for name, fields in (("current_joint_states", FIELDS), ("target_joint_states", FIELDS),
                         ("rigid_body_states", ("position", "orientation")),
                         ("deformable_body_states", ("vertices",))):
        states = getattr(snapshot, name)
        if name == "rigid_body_states" and not states and rigid.prim_paths:
            continue
        target = group.create_group(name)
        for i, state in enumerate(states):
            item = target.create_group(f"{i:06d}")
            item.attrs["prim_path"] = state.prim_path or ""
            if name.endswith("joint_states"):
                item.attrs["timestamp"] = np.nan if state.timestamp is None else state.timestamp
                item.create_dataset("names", data=state.names, dtype=h5py.string_dtype())
            else:
                item.attrs["name"] = state.name or ""
            for field in fields:
                value = getattr(state, field)
                if value is not None:
                    item[field] = np.asarray(value, dtype=np.float64)


class SnapshotWriterHDF5:
    """Create a new structured v3 file or a compact variable-length SNSP stream."""

    def __init__(self, file_path, group=GROUP_NAME, dataset=DATASET_NAME, compression="gzip",
                 compression_opts=4, libver_latest=True, structured=True):
        self._file = h5py.File(file_path, "x", libver="latest" if libver_latest else "earliest")
        self._structured = structured
        self._count = 0
        try:
            parent = self._file.require_group(group)
            if structured:
                self._stream = parent.create_group(dataset)
            else:
                self._stream = parent.create_dataset(
                    dataset, shape=(0,), maxshape=(None,), dtype=h5py.vlen_dtype(np.dtype("uint8")),
                    compression=compression, compression_opts=compression_opts if compression == "gzip" else None,
                )
            self._stream.attrs.update(
                format="PhysicsSnapshot.to_hdf5" if structured else "PhysicsSnapshot.to_buffer",
                snapshot_count=np.int64(0), snapshot_version=3,
            )
        except BaseException:
            self.close()
            raise

    def append(self, snapshot):
        if self._file is None:
            raise ValueError("Snapshot writer is closed")
        if self._structured:
            write_frame(self._stream.create_group(f"snapshot_{self._count:06d}"), snapshot)
        else:
            payload = np.frombuffer(snapshot.to_buffer(), dtype="uint8")
            self._stream.resize((self._count + 1,))
            self._stream[self._count] = payload
        self._count += 1
        self._stream.attrs.modify("snapshot_count", np.int64(self._count))

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class SnapshotReaderHDF5:
    """Format-aware reader returning the existing PhysicsSnapshot model.

    Automatic array detection applies only when group/dataset are omitted.
    Explicit group/dataset select that exact legacy container. Array get_buffer
    serializes the compatibility view; it does not reproduce source input bytes.
    """

    def __init__(self, file_path, group=_DEFAULT, dataset=_DEFAULT, swmr=False,
                 open_timeout_seconds=0.0):
        self.file_path = Path(file_path)
        automatic = group is _DEFAULT and dataset is _DEFAULT
        self.group = GROUP_NAME if group is _DEFAULT else group
        self.dataset = DATASET_NAME if dataset is _DEFAULT else dataset
        self._file = None
        self._binary = self._structured = None
        self._segments = ()
        self._joint_cache = {}
        try:
            self._file = _open_hdf5_for_read(self.file_path, swmr=swmr,
                                           open_timeout_seconds=open_timeout_seconds)
            if automatic and NEW_CONTAINER in self._file:
                self._root = self._file[NEW_CONTAINER]
                self._count, self._segments = validate_array_schema(self._root)
                self._frames = self._root["frames"]
                self._starts = tuple(s.start for s in self._segments)
            else:
                stream = self._file[self.group][self.dataset]
                encoding = text(stream.attrs.get("format", ""))
                self._count = len(stream)
                if isinstance(stream, h5py.Group) and encoding == "PhysicsSnapshot.to_hdf5":
                    self._structured = stream
                    self._keys = sorted(stream)
                elif isinstance(stream, h5py.Dataset) and encoding == "PhysicsSnapshot.to_buffer":
                    self._binary = stream
                else:
                    raise ValueError(f"Unsupported snapshot stream at {stream.name}")
                if stream.attrs.get("snapshot_count", self._count) != self._count:
                    raise ValueError("Snapshot count does not match stored frames")
        except BaseException:
            self.close()
            raise

    def _require_open(self):
        if self._file is None:
            raise ValueError("Snapshot reader is closed")

    def __len__(self):
        self._require_open()
        return self._count

    def _index(self, index):
        index = operator.index(index)
        count = len(self)
        original = index
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise IndexError(original)
        return index

    def _locate(self, index):
        index = self._index(index)
        segment = self._segments[bisect_right(self._starts, index) - 1]
        return index, segment, index - segment.start

    def get(self, index):
        self._require_open()
        if self._structured is not None:
            return read_frame(self._structured[self._keys[self._index(index)]])
        if self._binary is not None:
            return PhysicsSnapshot.from_buffer(self.get_buffer(index))
        index, segment, local = self._locate(index)
        meta = self._frames

        def optional(name):
            return text(meta[name][index]) or None if meta[name + "_present"][index] else None

        def joints(kind):
            key = (segment.start, kind)
            if key not in self._joint_cache:
                self._joint_cache[key] = tuple(
                    (group, list(group["names"].asstr()[()]),
                     (text(group.attrs["prim_path"]) or None)
                     if group.attrs["prim_path_present"] else None)
                    for _, group in sorted(segment.group["joints"][kind].items())
                )
            return [JointState(
                names=names, prim_path=path,
                timestamp=float(group["timestamp"][local]) if group["timestamp_present"][local] else None,
                **{field: group[field][local] if group[field + "_present"][local] else None
                   for field in FIELDS},
            ) for group, names, path in self._joint_cache[key]]

        def bodies(kind):
            cls = RigidBodyState if kind == "legacy" else DeformableBodyState
            fields = ("position", "orientation") if kind == "legacy" else ("vertices",)
            return [cls(
                prim_path=text(group.attrs["prim_path"]),
                name=(text(group.attrs["name"]) or None) if group.attrs["name_present"] else None,
                **{field: group[field][local] if group.attrs[field + "_present"] else None
                   for field in fields},
            ) for _, group in sorted(segment.group[kind].items())]

        rigid = RigidBodyStateIndex()
        if segment.prim_paths:
            rigid = RigidBodyStateIndex(
                prim_paths=segment.prim_paths, categories=segment.categories,
                positions=segment.group["rigid/positions"][local],
                orientations=segment.group["rigid/orientations"][local],
                mapping_hash=optional("mapping_hash"),
                mapping_hash_algorithm=optional("mapping_hash_algorithm"),
            )
        return PhysicsSnapshot(
            uuid=text(meta["uuid"][index]), timestamp=datetime.fromtimestamp(float(meta["timestamp"][index])),
            simulation_time=float(meta["simulation_time"][index]),
            physics_timestep=float(meta["physics_timestep"][index]) if meta["physics_timestep_present"][index] else None,
            comment=optional("comment"), rigid_body_state_index=rigid,
            rigid_body_states=[] if segment.prim_paths else bodies("legacy"),
            deformable_body_states=bodies("deformable"),
            current_joint_states=joints("current"), target_joint_states=joints("target"),
        )

    def get_buffer(self, index):
        self._require_open()
        if self._binary is not None:
            return memoryview(self._binary[self._index(index)])
        return memoryview(self.get(index).to_buffer())

    def iter_snapshots(self):
        for index in range(len(self)):
            yield self.get(index)

    def iter_buffers(self):
        for index in range(len(self)):
            yield self.get_buffer(index)

    def __iter__(self):
        return self.iter_snapshots()

    def get_simulation_time(self, index) -> float:
        index = self._index(index)
        if self._structured is not None:
            return float(self._structured[self._keys[index]].attrs["simulation_time"])
        if self._binary is not None:
            return self.get(index).simulation_time
        return float(self._frames["simulation_time"][index])

    def _legacy_rigid_groups(self, index):
        snapshot = self._structured[self._keys[self._index(index)]]
        root = snapshot.get("rigid_indexed")
        if root is None or not len(root):
            root = snapshot.get("rigid_body_states")
        return [] if root is None else [root[key] for key in sorted(root)]

    def get_rigid_prim_paths(self, index) -> tuple[str, ...]:
        """Return frame mapping; never use an unchecked cross-file hash cache."""
        self._require_open()
        if self._structured is None and self._binary is None:
            _, segment, _ = self._locate(index)
            if segment.prim_paths:
                return segment.prim_paths
            return tuple(text(g.attrs["prim_path"]).strip()
                         for _, g in sorted(segment.group["legacy"].items()))
        if self._structured is not None:
            return tuple(text(g.attrs["prim_path"]).strip() for g in self._legacy_rigid_groups(index))
        snapshot = self.get(index)
        return tuple(snapshot.rigid_body_state_index.prim_paths or
                     [body.prim_path for body in snapshot.rigid_body_states])

    def get_rigid_positions(self, index, prim_paths) -> np.ndarray:
        requested = tuple(prim_paths)
        paths = self.get_rigid_prim_paths(index)
        if len(set(paths)) != len(paths):
            raise ValueError("Duplicate rigid body mapping")
        mapping = {path: i for i, path in enumerate(paths)}
        try:
            indices = [mapping[path] for path in requested]
        except KeyError as error:
            raise ValueError(f"Absent rigid body: {error.args[0]}") from error
        if not indices:
            return np.empty((0, 3), dtype=np.float64)
        if self._structured is None and self._binary is None:
            _, segment, local = self._locate(index)
            if segment.prim_paths:
                return np.stack([segment.group["rigid/positions"][local, i, :] for i in indices])
            groups = [group for _, group in sorted(segment.group["legacy"].items())]
            return np.stack([groups[i]["position"][local] for i in indices])
        if self._structured is not None:
            groups = self._legacy_rigid_groups(index)
            return np.stack([groups[i]["position"][()] for i in indices])
        snapshot = self.get(index)
        positions = snapshot.rigid_body_state_index.positions or [b.position for b in snapshot.rigid_body_states]
        return np.asarray([positions[i] for i in indices], dtype=np.float64)

    def close(self):
        if self._file is not None:
            self._file.close()
        self._file = self._binary = self._structured = self._root = self._frames = None
        self._segments = ()
        self._joint_cache.clear()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()
