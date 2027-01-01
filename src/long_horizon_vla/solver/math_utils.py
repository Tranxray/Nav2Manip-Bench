from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def normalize(vector: np.ndarray, default: np.ndarray | None = None) -> np.ndarray:
    """Normalize the vector; fall back to default when the norm is 0."""
    vec = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vec)
    if norm < 1e-9:
        return np.asarray(default if default is not None else vec, dtype=float)
    return vec / norm


def quat_to_matrix(quat: Iterable[float]) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to rotation matrix."""
    x, y, z, w = quat
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    rot = np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=float,
    )
    return rot


def matrix_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert rotation matrix to quaternion [x, y, z, w]."""
    R = np.asarray(rot, dtype=float)
    trace = np.trace(R)
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    else:
        diag = np.diag(R)
        idx = int(np.argmax(diag))
        if idx == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif idx == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
    return (float(qx), float(qy), float(qz), float(qw))


def make_transform(translation: Iterable[float], rotation: np.ndarray) -> np.ndarray:
    """Build a 4x4 transform from translation and rotation matrix."""
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Return the inverse of a homogeneous transform."""
    T = np.asarray(transform, dtype=float)
    inv = np.eye(4)
    rot = T[:3, :3]
    inv[:3, :3] = rot.T
    inv[:3, 3] = -rot.T @ T[:3, 3]
    return inv


def transform_point(transform: np.ndarray, point: Iterable[float]) -> np.ndarray:
    """Transform a 3D point by the 4x4 matrix."""
    T = np.asarray(transform, dtype=float)
    p = np.asarray(point, dtype=float)
    return T[:3, :3] @ p + T[:3, 3]


def transform_pose(
    base_pose_mat: np.ndarray,
    local_pos: Iterable[float],
    local_quat_xyzw: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a pose from base frame to world frame."""
    local_rot = quat_to_matrix(local_quat_xyzw)
    local_pose = make_transform(local_pos, local_rot)
    world_pose = np.asarray(base_pose_mat, dtype=float) @ local_pose
    world_pos = world_pose[:3, 3].copy()
    world_quat_xyzw = np.array(matrix_to_quat(world_pose[:3, :3]), dtype=float)
    return world_pos, world_quat_xyzw


def quaternion_multiply(q1: Iterable[float], q2: Iterable[float]) -> np.ndarray:
    """Multiply two quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=float,
    )


def rotation_error(target_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """Return axis-angle error between two rotation matrices."""
    delta = target_rot @ current_rot.T
    trace = np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)
    angle = math.acos(trace)
    if angle < 1e-6:
        return np.zeros(3)
    skew = np.array(
        [
            delta[2, 1] - delta[1, 2],
            delta[0, 2] - delta[2, 0],
            delta[1, 0] - delta[0, 1],
        ]
    )
    axis = normalize(skew)
    return axis * angle


def sample_box(center: Iterable[float], half_size: Iterable[float]) -> np.ndarray:
    """Sample a random point inside an axis-aligned box."""
    center_arr = np.asarray(center, dtype=float)
    half_arr = np.asarray(half_size, dtype=float)
    noise = np.random.uniform(-half_arr, half_arr)
    return center_arr + noise


__all__ = [
    "normalize",
    "quat_to_matrix",
    "matrix_to_quat",
    "make_transform",
    "invert_transform",
    "transform_point",
    "quaternion_multiply",
    "rotation_error",
    "sample_box",
    "transform_pose",
]
