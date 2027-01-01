"""Compatibility entry point for task code that also checks planned commands."""
from __future__ import annotations

import numpy as np

from long_horizon_vla.runtime.self_collision import (
    JOINT_HOUSING_REGIONS,
    STRUCTURAL_HOUSING_PAIRS,
    SelfCollisionChecker as _RuntimeChecker,
    SelfCollisionError,
    SelfCollisionPolicy,
    SelfCollisionStop,
    convex_geom_shape,
)

__all__ = [
    "JOINT_HOUSING_REGIONS",
    "STRUCTURAL_HOUSING_PAIRS",
    "SelfCollisionChecker",
    "SelfCollisionError",
    "SelfCollisionPolicy",
    "SelfCollisionStop",
    "convex_geom_shape",
]


class SelfCollisionChecker(_RuntimeChecker):
    """Add the simulator-specific gripper conversion used by action prechecks."""

    def check_commands(self, commands, robot_prim):
        q = self.live_data.qpos.copy()
        qposes = [q.copy()]
        for command in commands:
            for state in command.command.get("joint_states", ()):
                if getattr(state, "prim_path", robot_prim) == robot_prim:
                    self._set_joints(
                        q, dict(zip(state.names, state.positions, strict=True))
                    )
            widths = command.command.get("gripper_widths", {})
            if widths:
                from long_horizon_vla.runtime.gripper import (
                    desc_gripper_width_to_angle_depth,
                )

                for module, width in widths.items():
                    angle = float(
                        desc_gripper_width_to_angle_depth(
                            float(np.clip(width, 0.0, 0.125))
                        )[0]
                    )
                    active, passive, scales = self.gripper_coupling[module]
                    targets = {
                        active: angle,
                        **dict(zip(passive, [angle * s for s in scales], strict=True)),
                    }
                    self._set_joints(q, targets)
            qposes.append(q.copy())
        return self.check_qpos_path(qposes)
