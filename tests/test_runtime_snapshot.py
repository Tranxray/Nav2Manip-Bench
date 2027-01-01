"""Synthetic indexed, named, structured and array snapshot compatibility."""

from datetime import datetime

import h5py
import numpy as np
import pytest

from long_horizon_vla.app.datagen.snapshot_array_export import array_layout, from_snapshot
from long_horizon_vla.runtime.snapshot import (
    DeformableBodyState, JointState, PhysicsSnapshot, RigidBodyState, RigidBodyStateIndex,
)
from long_horizon_vla.utils.physics_snapshot_io import SnapshotReaderHDF5, SnapshotWriterHDF5
from long_horizon_vla.utils.physics_snapshot_schema import OLD_CONTAINER
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state


def frame():
    paths = ["/cup", "/box"]
    return PhysicsSnapshot(
        timestamp=datetime(2026, 6, 1, 9, 0, 0, 123456), simulation_time=0.775, physics_timestep=0.0005,
        rigid_body_state_index=RigidBodyStateIndex(
            prim_paths=paths, positions=[[1, 2, 3], [4, 5, 6]], orientations=[[0, 0, 0, 1]] * 2,
            categories=["mesh", "mesh"], mapping_hash=PhysicsSnapshot.compute_mapping_hash(paths),
            mapping_hash_algorithm="blake2b-128",
        ),
        current_joint_states=[JointState(names=["x", "y"], positions=[0.12, 1.6], prim_path="/robot",
                                         velocities=[0., 0.], efforts=[0., 0.], timestamp=1.0)],
        target_joint_states=[JointState(names=["x", "y"], positions=[0., 0.], prim_path="/robot")],
        deformable_body_states=[DeformableBodyState("/sheet", vertices=[[1., 2., 3.]])],
        comment="准备",
    )


@pytest.mark.parametrize("layout", ["structured", "binary", "arrays"])
def test_multiple_frames_and_mutable_index(tmp_path, layout):
    first = frame()
    second = first.model_copy(deep=True)
    second.simulation_time += 0.025
    find_rigid_body_state(second, "/cup").position = [7, 8, 9]
    assert first.rigid_body_state_index.positions[0] == [1, 2, 3]
    path = tmp_path / "physics.h5"
    if layout == "arrays":
        with h5py.File(path, "x") as out:
            array_layout(out, [from_snapshot(first), from_snapshot(second)])
    else:
        with SnapshotWriterHDF5(path, structured=layout == "structured") as writer:
            writer.append(first)
            writer.append(second)
        with h5py.File(path, "r") as h5:
            stream = h5[OLD_CONTAINER]
            assert stream.attrs["snapshot_count"] == 2
            if layout == "structured":
                rigid = stream["snapshot_000000/rigid_indexed/000000"]
                assert rigid.attrs["prim_path"] == "/cup" and rigid.attrs["category"] == "mesh"
                assert rigid["orientation"][()].tolist() == [0., 0., 0., 1.]
            else:
                assert bytes(stream[0])[:8] == b"SNSP\x03\x00\x00\x00"
    with SnapshotReaderHDF5(path) as reader:
        assert len(reader) == 2
        assert reader.get_simulation_time(-1) == second.simulation_time
        assert reader.get_rigid_prim_paths(0) == ("/cup", "/box")
        np.testing.assert_equal(reader.get_rigid_positions(1, ["/box", "/cup"]), [[4, 5, 6], [7, 8, 9]])
        assert [s.to_dict() for s in reader] == [first.to_dict(), second.to_dict()]
        assert [bytes(buf) for buf in reader.iter_buffers()] == [bytes(s.to_buffer()) for s in (first, second)]
        with pytest.raises(IndexError):
            reader.get(2)
        with pytest.raises(ValueError, match="Absent rigid body"):
            reader.get_rigid_positions(0, ["/missing"])
    with pytest.raises(ValueError, match="closed"):
        reader.get(0)


def test_legacy_named_body_retained_in_v2():
    snapshot = PhysicsSnapshot(rigid_body_states=[RigidBodyState("/robot", [1, 0, 0], [0, 0, 0, 1], "base")])
    buf = snapshot.to_buffer(version=2)
    assert buf[4] == 2
    assert PhysicsSnapshot.from_buffer(buf).to_dict() == snapshot.to_dict()
    assert PhysicsSnapshot.from_dict(snapshot.to_dict()).to_dict() == snapshot.to_dict()
    with pytest.raises(ValueError, match="version"):
        snapshot.to_buffer(version=3)


def test_reject_corrupt_or_incomplete_frames(tmp_path):
    path = tmp_path / "bad.h5"
    with SnapshotWriterHDF5(path) as writer:
        writer.append(frame())
    with h5py.File(path, "r+") as h5:
        h5[OLD_CONTAINER].attrs["snapshot_count"] = 4
    with pytest.raises(ValueError, match="count"):
        SnapshotReaderHDF5(path)
    with pytest.raises(ValueError, match="Truncated"):
        PhysicsSnapshot.from_buffer(frame().to_buffer()[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        RigidBodyStateIndex(prim_paths=["/cup", "/cup"])


@pytest.mark.parametrize("version", [2, 3])
def test_decode_independently_packed_snapshot(version):
    import struct

    from long_horizon_vla.app.datagen.snapshot_array_export import Decoder as ExportDecoder

    uid = b"57afcb75_5ad5_4e30_9778_a6f2b781dbfb"
    payload = bytearray(struct.pack("<4sIdddI36sIIII", b"SNSP", version, 0.25, 0.0005,
                                    1750000000.0, len(uid), uid, 1, 0, 0, 0))
    payload.extend(struct.pack("<I4s", 4, b"/cup"))
    if version == 2:
        payload.extend(struct.pack("<I3s", 3, b"cup"))
    payload.extend(struct.pack("<BI3dBI4d", 1, 3, 1., 2., 3., 1, 4, 0., 0., 0., 1.))
    if version == 3:
        payload.extend(struct.pack("<I4sii", 4, b"mesh", -1, -1))
    payload.extend(struct.pack("<I2s", 2, b"ok"))

    frame = PhysicsSnapshot.from_buffer(payload)
    assert frame.simulation_time == 0.25 and frame.comment == "ok"
    assert frame.uuid == uid.decode()
    assert list(find_rigid_body_state(frame, "/cup").position) == [1., 2., 3.]
    assert bytes(frame.to_buffer()) == bytes(payload)
    exported = ExportDecoder().decode(payload)
    assert exported.source_version == version
    assert exported.as_snapshot().to_dict() == frame.to_dict()
