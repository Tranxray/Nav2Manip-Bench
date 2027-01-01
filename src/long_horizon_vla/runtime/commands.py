"""Control targets exchanged between controllers, certificate readers and the robot."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class JointState:
    names: list[str]
    positions: np.ndarray | None = None
    prim_path: str | None = None
    velocities: np.ndarray | None = None
    efforts: np.ndarray | None = None
    timestamp: float | None = None

    def __post_init__(self):
        self.names = [str(name).strip() for name in self.names]
        if not all(self.names):
            raise ValueError("Empty joint name")
        for key in ("positions", "velocities", "efforts"):
            values = getattr(self, key)
            if values is None:
                continue
            # The sealed commands encode unspecified components as JSON null.
            # MuJoCo's articulation API uses NaN to leave these unchanged.
            array = np.array(values, dtype=np.float64)
            if array.shape == (0,):
                setattr(self, key, None)
            elif array.shape != (len(self.names),) or np.isinf(array).any():
                raise ValueError(f"Invalid {key} for {len(self.names)} joints")
            else:
                setattr(self, key, array)


@dataclass(slots=True)
class RigidBodyState:
    prim_path: str
    position: np.ndarray
    orientation: np.ndarray
    name: str | None = None

    def __post_init__(self):
        self.position = np.array(self.position, dtype=np.float64)
        self.orientation = np.array(self.orientation, dtype=np.float64)
        if self.position.shape != (3,) or self.orientation.shape != (4,):
            raise ValueError("Expected xyz position and xyzw orientation")


@dataclass(slots=True)
class AgentCommand:
    metadata: dict[str, Any] = field(default_factory=dict)
    command: dict[str, Any] = field(default_factory=lambda: dict(joint_states=[], rigid_body_states=[]))
