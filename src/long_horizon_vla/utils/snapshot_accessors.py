from __future__ import annotations

from typing import Any

import numpy as np
from long_horizon_vla.runtime.commands import JointState, RigidBodyState
from long_horizon_vla.runtime.task import PhysicsSnapshot


class _IndexedRigidBodyStateProxy:
    """Proxy for v3 indexed rigid body state that supports inplace modification.

    This allows code like `state.position = [...]` to work transparently
    for both v2 legacy (RigidBodyState) and v3 indexed (RigidBodyStateIndex) formats.
    """

    def __init__(self, rigid_index: Any, idx: int) -> None:
        self.prim_path = str(rigid_index.prim_paths[idx])
        self.name = None
        self._rigid_index = rigid_index
        self._idx = idx

    @property
    def position(self):
        return self._rigid_index.positions[self._idx]

    @position.setter
    def position(self, value: Any) -> None:
        self._rigid_index.positions[self._idx] = _array_to_list(value)

    @property
    def orientation(self):
        return self._rigid_index.orientations[self._idx]

    @orientation.setter
    def orientation(self, value: Any) -> None:
        self._rigid_index.orientations[self._idx] = _array_to_list(value)


def find_joint_state(
    snapshot: PhysicsSnapshot,
    prim_path: str,
    *,
    use_target: bool = False,
) -> JointState | None:
    """Return the joint state for the given prim path when available."""
    states = (
        snapshot.target_joint_states if use_target else snapshot.current_joint_states
    )
    for state in states:
        if state.prim_path == prim_path:
            return state
    return None


def joint_position_map(joint_state: JointState | None) -> dict[str, float]:
    """Convert a JointState positions array into a {name: value} map."""
    if joint_state is None or joint_state.positions is None:
        return {}
    values = _array_to_list(joint_state.positions)
    return {name: values[idx] for idx, name in enumerate(joint_state.names)}


def joint_velocity_map(joint_state: JointState | None) -> dict[str, float]:
    """Convert a JointState velocities array into a {name: value} map."""
    if joint_state is None or joint_state.velocities is None:
        return {}
    values = _array_to_list(joint_state.velocities)
    return {name: values[idx] for idx, name in enumerate(joint_state.names)}


def find_rigid_body_state(
    snapshot: PhysicsSnapshot,
    prim_path: str,
) -> RigidBodyState | _IndexedRigidBodyStateProxy | None:
    """Return the rigid body state for a specific prim path.

    Priority: v3 indexed format (rigid_body_state_index) > v2 legacy format (rigid_body_states)

    For v3 indexed format, returns an _IndexedRigidBodyStateProxy that supports
    inplace modification of position and orientation (e.g., `state.position = [...]`).
    For v2 legacy format, returns the RigidBodyState directly which also supports
    inplace modification.
    """
    # Priority 1: Try v3 indexed format first (supports inplace modification via proxy)
    rigid_index = getattr(snapshot, "rigid_body_state_index", None)
    if rigid_index is not None:
        prim_paths = list(getattr(rigid_index, "prim_paths", []) or [])
        positions = getattr(rigid_index, "positions", []) or []
        orientations = getattr(rigid_index, "orientations", []) or []

        for idx, indexed_prim_path in enumerate(prim_paths):
            if indexed_prim_path == prim_path:
                if idx < len(positions) and idx < len(orientations):
                    return _IndexedRigidBodyStateProxy(rigid_index, idx)
                return None

    # Priority 2: Fallback to v2 legacy format (direct RigidBodyState, supports inplace)
    for state in snapshot.rigid_body_states:
        if state.prim_path == prim_path:
            return state

    return None


def rigid_body_pose(
    rigid_body: RigidBodyState | _IndexedRigidBodyStateProxy | None,
) -> dict[str, list[float]]:
    """Return world pose dict for the provided rigid body state."""
    if rigid_body is None:
        return {}
    return {
        "world_pos": _array_to_list(rigid_body.position),
        "world_quat_xyzw": _array_to_list(rigid_body.orientation),
    }


def _array_to_list(values: Any) -> list[float]:
    if values is None:
        return []
    if hasattr(values, "tolist"):
        raw = values.tolist()
    else:
        raw = list(values)
    if isinstance(raw, (float, int)):
        return [float(raw)]
    return [float(item) for item in raw]


__all__ = [
    "find_joint_state",
    "find_rigid_body_state",
    "joint_position_map",
    "joint_velocity_map",
    "rigid_body_pose",
]
