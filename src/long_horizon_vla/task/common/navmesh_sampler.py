from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np


def _yaw_to_quat_xyzw(yaw: float) -> np.ndarray:
    """绕 z 轴旋转 yaw 弧度，返回 xyzw 四元数。"""
    half = yaw * 0.5
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=float)


def _quat_xyzw_to_yaw(quat: Sequence[float] | np.ndarray) -> float:
    """从 xyzw 四元数提取绕 z 轴的 yaw 角（弧度）。"""
    x, y, z, w = np.asarray(quat, dtype=float).tolist()
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class NavmeshSampler:
    """从 navmesh .obj 三角网格中按面积加权随机采样合法底盘位置。

    合法性校验：以候选点为圆心、``footprint_radius`` 为半径的圆周上均匀取
    ``footprint_n_samples`` 个采样点，要求全部落在 navmesh 内。
    """

    def __init__(
        self,
        navmesh_path: Path | str,
        seed: int | None = None,
        *,
        footprint_radius: float = 1.0,
        footprint_n_samples: int = 16,
        max_attempts: int = 512,
    ) -> None:
        self.navmesh_path = Path(navmesh_path)
        if not self.navmesh_path.exists():
            raise FileNotFoundError(f"Navmesh obj not found: {self.navmesh_path}")
        self.footprint_radius = float(footprint_radius)
        self.footprint_n_samples = int(footprint_n_samples)
        self.max_attempts = int(max_attempts)
        self._rng = np.random.default_rng(seed)

        self._triangles = self._load_navmesh_triangles(self.navmesh_path)
        self._triangles_xy = self._triangles[:, :, :2]
        edge_a = self._triangles_xy[:, 1] - self._triangles_xy[:, 0]
        edge_b = self._triangles_xy[:, 2] - self._triangles_xy[:, 0]
        self._triangle_areas = 0.5 * np.abs(
            edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
        )
        if float(self._triangle_areas.sum()) <= 0.0:
            raise ValueError(f"Navmesh obj has zero total area: {self.navmesh_path}")
        self._triangle_bounds_min_xy = self._triangles_xy.min(axis=1)
        self._triangle_bounds_max_xy = self._triangles_xy.max(axis=1)
        self._footprint_offsets_xy = self._build_circular_footprint_offsets_xy(
            self.footprint_radius, self.footprint_n_samples
        )

    # ------------------------------------------------------------------ #
    #                              public                                 #
    # ------------------------------------------------------------------ #

    def sample_position_xy(
        self,
        rng: np.random.Generator | None = None,
        *,
        footprint_radius: float | None = None,
    ) -> np.ndarray:
        """采样一个合法底盘中心点 [x, y]；失败抛 RuntimeError。

        footprint_radius 覆盖构造时的默认半径，用于按放置模式切换校验松紧。
        """
        rng = rng if rng is not None else self._rng
        if footprint_radius is None or float(footprint_radius) == self.footprint_radius:
            offsets = self._footprint_offsets_xy
            radius = self.footprint_radius
        else:
            radius = float(footprint_radius)
            offsets = self._build_circular_footprint_offsets_xy(
                radius, self.footprint_n_samples
            )
        triangle_prob = self._triangle_areas / float(self._triangle_areas.sum())
        for _ in range(self.max_attempts):
            triangle_index = int(rng.choice(len(self._triangles), p=triangle_prob))
            triangle = self._triangles[triangle_index]

            bary = rng.random(2)
            sqrt_u = float(np.sqrt(bary[0]))
            weight_a = 1.0 - sqrt_u
            weight_b = sqrt_u * (1.0 - float(bary[1]))
            weight_c = sqrt_u * float(bary[1])
            sampled_position = (
                weight_a * triangle[0]
                + weight_b * triangle[1]
                + weight_c * triangle[2]
            )
            if self._is_position_valid(sampled_position[:2], offsets):
                return np.asarray(sampled_position[:2], dtype=float)

        raise RuntimeError(
            "Failed to sample a robot spawn position whose "
            f"{radius}m-radius footprint stays inside navmesh: "
            f"{self.navmesh_path}"
        )

    def sample_pose(
        self,
        rng: np.random.Generator | None = None,
        *,
        yaw: float | None = None,
        footprint_radius: float | None = None,
    ) -> np.ndarray:
        """采样合法底盘位姿 [x, y, z, qx, qy, qz, qw]；yaw=None 时随机。"""
        rng = rng if rng is not None else self._rng
        xy = self.sample_position_xy(rng, footprint_radius=footprint_radius)
        if yaw is None:
            yaw = float(rng.uniform(-np.pi, np.pi))
        quat = _yaw_to_quat_xyzw(yaw)
        return np.array([xy[0], xy[1], 0.0, quat[0], quat[1], quat[2], quat[3]], dtype=float)

    def sample_position_near(
        self,
        center_xy: np.ndarray,
        *,
        dist_min: float,
        dist_max: float,
        rng: np.random.Generator | None = None,
        footprint_radius: float | None = None,
        max_attempts: int | None = None,
        angle_center: float | None = None,
        angle_half: float | None = None,
        position_validator: Callable[[np.ndarray], bool] | None = None,
    ) -> np.ndarray | None:
        """在 center_xy 周围 [dist_min, dist_max] 环内采一个 footprint 合法的 [x, y]。

        用于「物品位置已定、机器人在物品附近采」的场景；失败返回 None。
        给定 angle_center+angle_half 时，采样方向限制在该朝向 ±angle_half 的扇形内
        （如把机器人约束到家具正面）；否则整环采样。
        """
        rng = rng if rng is not None else self._rng
        if footprint_radius is None or float(footprint_radius) == self.footprint_radius:
            offsets = self._footprint_offsets_xy
        else:
            offsets = self._build_circular_footprint_offsets_xy(
                float(footprint_radius), self.footprint_n_samples
            )
        attempts = int(max_attempts) if max_attempts is not None else self.max_attempts
        center_xy = np.asarray(center_xy, dtype=float)[:2]
        use_sector = angle_center is not None and angle_half is not None
        for _ in range(attempts):
            radius = float(np.sqrt(rng.uniform(dist_min**2, dist_max**2)))
            if use_sector:
                angle = float(angle_center) + float(
                    rng.uniform(-float(angle_half), float(angle_half))
                )
            else:
                angle = float(rng.uniform(-np.pi, np.pi))
            candidate = center_xy + radius * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            if self._is_position_valid(candidate, offsets) and (
                position_validator is None or position_validator(candidate)
            ):
                return candidate
        return None

    # ------------------------------------------------------------------ #
    #                           geometry helpers                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_navmesh_triangles(navmesh_path: Path) -> np.ndarray:
        vertices: list[list[float]] = []
        faces: list[list[int]] = []
        with navmesh_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("v "):
                    _, x, y, z = line.split(maxsplit=3)
                    vertices.append([float(x), float(y), float(z)])
                    continue
                if line.startswith("f "):
                    face_tokens = line.split()[1:]
                    if len(face_tokens) != 3:
                        raise ValueError(
                            f"Only triangle navmesh faces are supported: {navmesh_path}"
                        )
                    faces.append(
                        [int(t.split("/", maxsplit=1)[0]) - 1 for t in face_tokens]
                    )

        if not vertices or not faces:
            raise ValueError(f"Navmesh obj has no valid triangle data: {navmesh_path}")

        vertex_array = np.asarray(vertices, dtype=float)
        face_array = np.asarray(faces, dtype=int)
        triangles = vertex_array[face_array]
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
            raise ValueError(f"Unexpected navmesh triangle shape: {triangles.shape}")
        return triangles

    @staticmethod
    def _build_circular_footprint_offsets_xy(
        radius: float,
        n_samples: int,
    ) -> np.ndarray:
        """半径 radius 的圆周上均匀取 n_samples 个点的 xy 偏移。"""
        angles = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
        return np.stack(
            [radius * np.cos(angles), radius * np.sin(angles)], axis=-1
        )

    @staticmethod
    def _point_in_triangle_xy(
        point_xy: np.ndarray,
        triangle_xy: np.ndarray,
        *,
        atol: float = 1e-8,
    ) -> bool:
        def _signed_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            return float((a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1]))

        has_neg = False
        has_pos = False
        for idx in range(3):
            sign = _signed_area(
                point_xy, triangle_xy[idx], triangle_xy[(idx + 1) % 3]
            )
            if sign < -atol:
                has_neg = True
            elif sign > atol:
                has_pos = True
            if has_neg and has_pos:
                return False
        return True

    def _is_point_in_navmesh_xy(self, point_xy: np.ndarray) -> bool:
        candidate_mask = np.all(
            point_xy >= self._triangle_bounds_min_xy - 1e-8, axis=1
        ) & np.all(point_xy <= self._triangle_bounds_max_xy + 1e-8, axis=1)
        for triangle_xy in self._triangles_xy[candidate_mask]:
            if self._point_in_triangle_xy(point_xy, triangle_xy):
                return True
        return False

    def _is_position_valid(
        self, center_xy: np.ndarray, offsets: np.ndarray
    ) -> bool:
        footprint_points_xy = center_xy + offsets
        return all(
            self._is_point_in_navmesh_xy(point_xy)
            for point_xy in footprint_points_xy
        )


__all__ = [
    "NavmeshSampler",
    "_quat_xyzw_to_yaw",
    "_yaw_to_quat_xyzw",
]
