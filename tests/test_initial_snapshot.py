"""Structured v3 initial states in release packages."""
import h5py
import numpy as np
import pytest

from long_horizon_vla.benchmark.state_io import read_snapshot
from long_horizon_vla.utils.physics_snapshot_schema import OLD_CONTAINER
from long_horizon_vla.utils.snapshot_accessors import find_joint_state, find_rigid_body_state


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "initial_snapshot.h5"
    with h5py.File(path, "w") as handle:
        stream = handle.create_group(OLD_CONTAINER)
        stream.attrs.update(format="PhysicsSnapshot.to_hdf5", snapshot_count=1, snapshot_version=3)
        frame = stream.create_group("snapshot_000000")
        frame.attrs.update(uuid="a", timestamp=100., physics_timestep=.0005, simulation_time=.2,
                           comment="", mapping_hash="id", mapping_hash_algorithm="algorithm")
        frame.create_group("deformable_body_states")
        body = frame.create_group("rigid_indexed/000000")
        body.attrs.update(prim_path="/object", category="mesh")
        body["position"] = [1., 2., 3.]
        body["orientation"] = [0., 0., 0., 1.]
        for key, angle in (("current", 0.1), ("target", 0.4)):
            joints = frame.create_group(f"{key}_joint_states/000000")
            joints.attrs.update(prim_path="/robot", timestamp=np.nan)
            joints["names"] = ["shoulder"]
            joints["positions"] = [angle]
            joints["velocities"] = [0.]
    return path


def test_archived_snapshot_is_independent_of_the_backend(snapshot):
    state = read_snapshot(snapshot)
    assert state.uuid == "a" and state.simulation_time == .2
    assert find_joint_state(state, "/robot").positions.tolist() == [.1]
    assert find_joint_state(state, "/robot", use_target=True).positions.tolist() == [.4]
    assert find_rigid_body_state(state, "/object").position == [1., 2., 3.]
    assert state.rigid_body_state_index.prim_paths == ["/object"]
    with pytest.raises(IndexError):
        read_snapshot(snapshot, 1)


@pytest.mark.parametrize("key", ["snapshot_version", "snapshot_count"])
def test_reject_unexpected_schema(snapshot, key):
    with h5py.File(snapshot, "r+") as handle:
        handle[OLD_CONTAINER].attrs[key] = 2
    with pytest.raises(ValueError, match="structured v3"):
        read_snapshot(snapshot)
