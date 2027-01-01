"""Quaternion component order.

Two conventions meet in this code.  MuJoCo, the planner and the renderer's
``set_world_pose`` take ``wxyz``; the simulator's object poses, the task
configs and the recorded episodes carry ``xyzw``.  These two functions move
between them, and nothing else: no normalisation, no sign convention, no
rotation.

They replace ``auro_utils.wxyz_to_xyzw`` and ``auro_utils.xyzw_to_wxyz``,
which the evaluation path used to import.  Reordering four components is
exact, so replayed episodes are unaffected -- but a dtype change would not be,
so the input dtype is kept rather than forced to float64.
"""
from __future__ import annotations

import numpy as np


def xyzw_to_wxyz(quaternion) -> np.ndarray:
    """``[x, y, z, w] -> [w, x, y, z]``, over the last axis."""
    values = np.asarray(quaternion)
    if values.shape[-1] != 4:
        raise ValueError(f"quaternion must have 4 components, got shape {values.shape}")
    return values[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(quaternion) -> np.ndarray:
    """``[w, x, y, z] -> [x, y, z, w]``, over the last axis."""
    values = np.asarray(quaternion)
    if values.shape[-1] != 4:
        raise ValueError(f"quaternion must have 4 components, got shape {values.shape}")
    return values[..., [1, 2, 3, 0]]
