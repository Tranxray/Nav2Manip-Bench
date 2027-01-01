"""Versioned array snapshot contract, validated before any frame is exposed.

The arrays retain source metadata; the reader supplies the legacy delivery view.
Validation reads mappings and small masks, never all frame state arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np

OLD_CONTAINER = "physics_simulation/physics_snapshots_binary"
NEW_CONTAINER = "physics_simulation/snapshots_v2"
NEW_FORMAT = "momanip.physics.arrays"
SCHEMA_VERSION = 1
FIELDS = ("positions", "velocities", "efforts")


def text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    raise ValueError(f"Expected UTF-8 text, got {type(value).__name__}")


def integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer scalar")
    return int(value)


def boolean(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean scalar")
    return bool(value)


def _group(parent, name):
    node = parent[name]
    if not isinstance(node, h5py.Group):
        raise ValueError(f"Expected group: {node.name}")
    return node


def _column(parent, name, shape, kind="float"):
    node = parent[name]
    if not isinstance(node, h5py.Dataset) or node.shape != shape:
        raise ValueError(f"Invalid shape for {parent.name}/{name}; expected {shape}")
    valid = {
        "float": lambda d: d.kind == "f" and d.itemsize == 8,
        "bool": lambda d: d.kind == "b",
        "uint8": lambda d: d == np.dtype("uint8"),
        "text": lambda d: (info := h5py.check_string_dtype(d)) is not None
        and info.encoding == "utf-8",
    }[kind](node.dtype)
    if not valid:
        raise ValueError(f"Invalid dtype for {node.name}: {node.dtype}; expected {kind}")
    return node


def _strings(parent, name, count=None):
    node = parent[name]
    if not isinstance(node, h5py.Dataset) or node.ndim != 1:
        raise ValueError(f"Invalid string mapping: {parent.name}/{name}")
    node = _column(parent, name, (len(node) if count is None else count,), "text")
    return tuple(str(s) for s in node.asstr()[()])


def _unique(values, name):
    normalized = tuple(value.strip() for value in values)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Duplicate mapping in {name}")
    return normalized


@dataclass(frozen=True)
class Segment:
    group: h5py.Group
    start: int
    stop: int
    prim_paths: tuple[str, ...]
    categories: tuple[str, ...] | None


def validate_array_schema(root: h5py.Group) -> tuple[int, tuple[Segment, ...]]:
    """Reject incomplete, ambiguous or lossy layouts before random access."""
    try:
        return _validate(root)
    except (KeyError, TypeError, UnicodeError) as error:
        raise ValueError(f"Invalid array snapshot schema: {error}") from error


def _validate(root):
    if not isinstance(root, h5py.Group):
        raise ValueError("Array snapshot container must be a group")
    if text(root.attrs["format"]) != NEW_FORMAT:
        raise ValueError("Unsupported array snapshot format")
    if integer(root.attrs["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported array snapshot schema version")
    if integer(root.attrs["snapshot_buffer_version"], "snapshot_buffer_version") != 3:
        raise ValueError("Unsupported snapshot buffer version")
    count = integer(root.attrs["snapshot_count"], "snapshot_count")
    if count < 0:
        raise ValueError("Negative snapshot count")
    frames = _group(root, "frames")
    _column(frames, "uuid", (count,), "text")
    for name in ("timestamp", "simulation_time", "physics_timestep"):
        _column(frames, name, (count,))
    _column(frames, "physics_timestep_present", (count,), "bool")
    versions = _column(frames, "source_buffer_version", (count,), "uint8")[()]
    if not np.isin(versions, (2, 3)).all():
        raise ValueError("Unsupported source buffer version")
    for name in ("comment", "mapping_hash", "mapping_hash_algorithm"):
        _column(frames, name, (count,), "text")
        _column(frames, name + "_present", (count,), "bool")
    segments = []
    boundary = 0
    groups = _group(root, "segments")
    for name in sorted(groups):
        segment = _group(groups, name)
        start = integer(segment.attrs["start"], "segment start")
        stop = integer(segment.attrs["stop"], "segment stop")
        if start != boundary or not start < stop <= count:
            raise ValueError("Segments must continuously cover frames from zero")
        size = stop - start
        rigid = _group(segment, "rigid")
        paths = _unique(_strings(rigid, "prim_paths"), rigid.name)
        categories = _strings(rigid, "categories", len(paths))
        has_categories = boolean(rigid.attrs["categories_present"], "categories_present")
        _column(rigid, "positions", (size, len(paths), 3))
        _column(rigid, "orientations", (size, len(paths), 4))
        for kind in ("current", "target"):
            joints = _group(_group(segment, "joints"), kind)
            for key in sorted(joints):
                joint = _group(joints, key)
                names = _unique(_strings(joint, "names"), joint.name)
                if any(not n for n in names):
                    raise ValueError("Joint name cannot be empty")
                text(joint.attrs["prim_path"])
                boolean(joint.attrs["prim_path_present"], "prim_path_present")
                _column(joint, "timestamp", (size,))
                _column(joint, "timestamp_present", (size,), "bool")
                for field in FIELDS:
                    present = _column(joint, field + "_present", (size,), "bool")[()]
                    if field in joint:
                        _column(joint, field, (size, len(names)))
                    elif present.any():
                        raise ValueError(f"Missing present joint array: {joint.name}/{field}")
        for kind in ("legacy", "deformable"):
            bodies = _group(segment, kind)
            body_paths = []
            for key in sorted(bodies):
                body = _group(bodies, key)
                body_paths.append(text(body.attrs["prim_path"]))
                text(body.attrs["name"])
                boolean(body.attrs["name_present"], "name_present")
                fields = ("position", "orientation") if kind == "legacy" else ("vertices",)
                for field in fields:
                    present = boolean(body.attrs[field + "_present"], field + "_present")
                    if kind == "legacy" and not present:
                        raise ValueError("Legacy rigid poses are required")
                    if field in body:
                        shape = {"position": (size, 3), "orientation": (size, 4)}.get(field)
                        if field == "vertices":
                            node = body[field]
                            if not isinstance(node, h5py.Dataset) or node.ndim != 3:
                                raise ValueError("Deformable vertices must have shape (frames, vertices, 3)")
                            shape = (size, node.shape[1], 3)
                        _column(body, field, shape)
                    elif present:
                        raise ValueError(f"Missing present body array: {body.name}/{field}")
                if not body_paths[-1].strip():
                    raise ValueError("Body path cannot be empty")
            _unique(body_paths, bodies.name)
        categories = tuple(s.strip() for s in categories)
        segments.append(Segment(segment, start, stop, paths,
                                categories if has_categories and any(categories) else None))
        boundary = stop
    if boundary != count:
        raise ValueError("Segments do not cover all frames")
    return count, tuple(segments)
