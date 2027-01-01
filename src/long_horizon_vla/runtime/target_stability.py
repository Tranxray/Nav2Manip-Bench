"""Require a full pose window before fixing an object's grasp target."""
from collections import deque

import numpy as np


class TargetPoseWindow:
    def __init__(self, samples=10, position_tolerance_m=.001, angle_tolerance_deg=.5):
        if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or samples < 2:
            raise ValueError("Target stability window requires at least two integer samples")
        self.poses = deque(maxlen=int(samples))
        self.position_tolerance_m = position_tolerance_m
        self.angle_tolerance_deg = angle_tolerance_deg

    def update(self, position, quaternion):
        position = np.asarray(position, dtype=float)
        quaternion = np.asarray(quaternion, dtype=float)
        norm = np.linalg.norm(quaternion)
        if not np.all(np.isfinite(position)) or not np.isfinite(norm) or norm < 1e-12:
            self.poses.clear()
            return dict(stable=False, reason="invalid_pose")
        self.poses.append((position.copy(), quaternion / norm))
        p, q = map(np.array, zip(*self.poses))
        translation = float(np.max(np.linalg.norm(p[:, None] - p[None, :], axis=-1)))
        angle = float(np.degrees(2 * np.arccos(np.clip(np.min(np.abs(q @ q.T)), 0, 1))))
        return dict(stable=len(p) == self.poses.maxlen and translation <= self.position_tolerance_m
                    and angle <= self.angle_tolerance_deg, samples=len(p), required_samples=self.poses.maxlen,
                    position_span_m=translation, angle_span_deg=angle)
