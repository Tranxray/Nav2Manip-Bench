"""OpenPI joint22 observations for the Galbot G1 evaluation model."""

from __future__ import annotations

import math

import numpy as np

from long_horizon_vla.runtime.gripper import desc_gripper_angle_to_width as _jaw_width
from long_horizon_vla.runtime.policy_client import OPENPI_STATE_NAMES

_SOURCE_ATOL = 2e-4

def _torso_z(angles):
    """Torso origin height from the G1 v2.3.0 planning URDF in metres.

    The leg mount is 132.5 mm above the base. The three link translations
    are along local X, X and Y. Joint 2 reverses the rotation axis, joint 3
    restores it. Joints 4 and 5 rotate about the torso origin. Use the URDF
    angles here, since the compiled MJCF rounds the fixed rotations.
    """
    a, b, c = (float(q) for q in np.asarray(angles, dtype=np.float32))
    first = 0.385 + a
    second = first + 2.7566 - b
    third = second - math.pi + c
    z = 0.1325 + 0.45 * math.sin(first) + 0.39 * math.sin(second) + 0.224 * math.cos(third)
    # The reference planning FK returns single-precision world heights.
    return float(np.float32(z))


_ZERO_Z = _torso_z((0.0, 0.0, 0.0))


class PolicyState:
    """Sample once per 20 Hz control tick, including ticks between replans.

    The first sample is S0 and has zero base velocity. If an archived joint22
    vector is available, use its non-velocity fields for validation only.
    """

    def __init__(self, model, data, robot_prim_path, *, source_joint22=None):
        self._data = data
        self._body = model.body(f"{robot_prim_path}/omni_chassis_base_link").id

        def address(name):
            joint = model.joint(f"{robot_prim_path}/{name}")
            return int(model.jnt_qposadr[joint.id])

        self._legs = [address(f"leg_joint{i}") for i in (1, 2, 3)]
        self._positions = [
            address(name.replace("_gripper_width", "_gripper_joint"))
            for name in OPENPI_STATE_NAMES[4:]
        ]
        self._source = None
        if source_joint22 is not None:
            source = np.asarray(source_joint22, dtype=np.float32)
            if source.shape != (22,) or not np.isfinite(source).all():
                raise ValueError("Expected a finite source joint22 vector")
            self._source = source.copy()
        self.reset()

    def reset(self):
        self._previous = None

    def sample(self) -> np.ndarray:
        data = self._data
        # Match the snapshot boundary: articulated positions are integrated
        # qpos, while get_world_pose reads the last evaluated chassis pose.
        x, y = map(float, data.xpos[self._body, :2])
        w, qx, qy, qz = data.xquat[self._body]
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        now = float(data.time)
        if not all(math.isfinite(v) for v in (x, y, yaw, now)):
            raise ValueError("Non-finite chassis pose or simulation time")

        state = np.zeros(22, dtype=np.float32)
        if self._previous is not None:
            last_x, last_y, last_yaw, last_time = self._previous
            dt = max(now - last_time, 1e-6)
            vx, vy = (x - last_x) / dt, (y - last_y) / dt
            c, s = math.cos(yaw), math.sin(yaw)
            turn = (yaw - last_yaw + math.pi) % (2.0 * math.pi) - math.pi
            state[:3] = c * vx + s * vy, -s * vx + c * vy, turn / dt

        state[3] = _torso_z(data.qpos[self._legs]) - _ZERO_Z
        positions = data.qpos[self._positions]
        # Compute both widths with full precision before rounding to float32.
        for side in (7, 15):
            positions[side] = _jaw_width(positions[side])
        state[4:] = positions
        if not np.isfinite(state).all():
            raise ValueError("Non-finite OpenPI state")
        if self._previous is None and self._source is not None:
            diff = np.abs(state[3:] - self._source[3:])
            if diff.max() > _SOURCE_ATOL:
                index = 3 + int(diff.argmax())
                raise RuntimeError(
                    f"Initial joint22 mismatch for {OPENPI_STATE_NAMES[index]}: "
                    f"source={self._source[index]}, runtime={state[index]}"
                )
        self._previous = x, y, yaw, now
        return state
