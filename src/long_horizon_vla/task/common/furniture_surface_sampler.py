from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FurnitureSurface:
    """家具放置表面描述。"""

    prim_path: str
    name: str | None = None
    # 表面 z 覆盖值；None 表示用 AABB 顶部 z。
    # 沙发等含靠背的家具，AABB 顶部是靠背顶，坐面高度需手动指定。
    surface_z: float | None = None
    # 仅在"坐面高度"附近的 geom 水平范围内采样（排除靠背/扶手等高出坐面的部分），
    # 并偏向远离靠背的前缘。沙发这类含靠背家具需置 True。
    seat_only: bool = False
    # 坐面判定容差：geom 顶面 z 落在 [surface_z - tol, surface_z + tol] 视为坐面 geom。
    seat_z_tol: float = 0.12
    # 前缘偏置：仅在坐面"靠前 front_band_ratio 比例"的深度内采样（沿远离靠背方向）。
    # 1.0 表示整张坐面均匀（不偏置）。
    front_band_ratio: float = 0.6
    # 前缘参照物 prim：若指定，前缘方向 = 指向该物体中心（如沙发座位朝茶几那侧）。
    # 比"按靠背 geom 质心推断"更可靠；优先级高于靠背启发式。
    front_ref_prim_path: str | None = None
    # 采样内缩 margin 覆盖值（m）；None 表示用调用方传入的默认 margin。
    # 桌面等需多往里收、避免物体中心贴边掉落的家具可单独加大。
    margin: float | None = None
    # 手填坐面 y 范围 (min, max)（m）；None 表示用 AABB y。
    # 沙发坐面 geom 的 y 跨整个沙发（含扶手下方），直接用 AABB y 会让采样/底盘
    # 落到扶手区；手填扶手内侧 y 范围可排除扶手。
    seat_y_range: tuple[float, float] | None = None
    # 桌面等无固定正面的家具，可限制采样到随机边缘带内，避免物体落在中心后
    # 底盘目标点被家具占地 + footprint clearance 完全排除。
    edge_band_width: float | None = None
    # 资产局部几何范围。若提供，非 seat_only 表面优先在平台局部矩形内采样，
    # 再通过平台世界位姿变换到 world，避免旋转后的 world AABB 空角落被采到。
    dimensions: tuple[float, float, float] | None = None
    geometry_center: tuple[float, float, float] | None = None
    # 可放置物体的稳定支撑局部矩形，坐标相对 geometry_center 的 xy。
    # 椅子/圆凳等非完整平面支撑使用这个矩形，避免采到扶手、椅背或圆形顶面的外接矩形角落。
    surface_local_center_xy: tuple[float, float] | None = None
    surface_local_half_extents_xy: tuple[float, float] | None = None
    # Asset-local support height, transformed with the movable platform pose.
    surface_local_z: float | None = None


def _quat_xyzw_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quat_xyzw, dtype=float)
    norm = float(np.linalg.norm([x, y, z, w]))
    if norm <= 1e-8:
        return np.eye(3, dtype=float)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def local_surface_world_z(surface: Any, pos: np.ndarray, rot: np.ndarray) -> float:
    """Transform the annotated support center instead of a mesh bounding box."""
    center = np.zeros(3, dtype=float)
    if surface.geometry_center is not None:
        center[:2] = np.asarray(surface.geometry_center, dtype=float)[:2]
    if surface.surface_local_center_xy is not None:
        center[:2] += np.asarray(surface.surface_local_center_xy, dtype=float)
    center[2] = float(surface.surface_local_z)
    return float((np.asarray(pos, dtype=float) + np.asarray(rot, dtype=float) @ center)[2])


class FurnitureSurfaceSampler:
    """在 MuJoCo 场景中从家具表面采样放置点。

    家具的 xy 范围与顶部 z 通过枚举该对象所有 geom 的世界 AABB 得到；
    对含靠背的家具（如沙发），可在 ``FurnitureSurface.surface_z`` 手动覆盖坐面高度。
    """

    def __init__(self, surfaces: list[FurnitureSurface]) -> None:
        self._surfaces = surfaces
        self._surface_by_path = {s.prim_path: s for s in surfaces}
        self._aabbs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._surface_z: dict[str, float] = {}
        # 前缘偏置信息：prim_path -> (axis:int, sign:float, band_ratio:float)。
        # 仅 seat_only 且成功识别靠背方向的家具有此项。
        self._front: dict[str, tuple[int, float, float]] = {}
        self._oriented_rects: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @property
    def prim_paths(self) -> list[str]:
        return [s.prim_path for s in self._surfaces]

    def bind_simulator(self, simulator: Any) -> None:
        """查询各家具 AABB 并确定表面 z，在 task.reset 中调用一次。"""
        self._aabbs.clear()
        self._surface_z.clear()
        self._front.clear()
        self._oriented_rects.clear()
        for surface in self._surfaces:
            mins, maxs = self._get_geom_boxes(simulator, surface.prim_path)
            full_min = np.min(mins, axis=0)
            full_max = np.max(maxs, axis=0)
            if surface.surface_local_z is not None:
                pos, quat = simulator.get_object(surface.prim_path).get_world_pose()
                surface_z = local_surface_world_z(surface, pos, _quat_xyzw_to_matrix(quat))
            elif surface.surface_z is not None:
                surface_z = float(surface.surface_z)
            else:
                surface_z = float(full_max[2])
            self._surface_z[surface.prim_path] = surface_z

            if not surface.seat_only:
                self._aabbs[surface.prim_path] = (full_min, full_max)
                self._bind_oriented_rect(simulator, surface)
                continue

            # 坐面识别：取顶面 z ≈ surface_z 的 geom（排除底框、靠背、扶手）。
            top_z = maxs[:, 2]
            seat_mask = np.abs(top_z - surface_z) <= surface.seat_z_tol
            if not bool(seat_mask.any()):
                # 识别失败：退回整体 AABB，保证可用（坐面检测假设不成立时兜底）。
                self._aabbs[surface.prim_path] = (full_min, full_max)
                continue
            seat_min = np.min(mins[seat_mask], axis=0)
            seat_max = np.max(maxs[seat_mask], axis=0)
            # 手填坐面 y 范围覆盖（排除扶手区）：沙发坐面 geom 的 y 跨整个沙发
            # （含扶手下方），直接用 AABB y 会让采样/底盘落到扶手区；手填扶手
            # 内侧 y 范围可把采样 y 限制在内侧，远离两端扶手。
            if surface.seat_y_range is not None:
                seat_min = seat_min.copy()
                seat_max = seat_max.copy()
                seat_min[1] = float(surface.seat_y_range[0])
                seat_max[1] = float(surface.seat_y_range[1])
            self._aabbs[surface.prim_path] = (seat_min, seat_max)

            # 前缘方向：优先用参照物（如茶几）—— front_dir = 指向参照物中心；
            # 否则退回"高出坐面 geom 质心"启发式推断靠背方向。
            seat_center_xy = 0.5 * (seat_min[:2] + seat_max[:2])
            front: tuple[int, float] | None = None
            if surface.front_ref_prim_path:
                ref_min, ref_max = self._get_body_aabb(
                    simulator, surface.front_ref_prim_path
                )
                ref_xy = 0.5 * (ref_min[:2] + ref_max[:2])
                front = self._front_axis_sign(ref_xy - seat_center_xy)
            if front is None:
                tall_mask = top_z > surface_z + surface.seat_z_tol
                front = self._compute_front(
                    mins, maxs, tall_mask, seat_min, seat_max
                )
            if front is not None:
                axis, sign = front
                self._front[surface.prim_path] = (
                    axis, sign, surface.front_band_ratio
                )
            if surface.surface_local_half_extents_xy is not None:
                self._bind_oriented_rect(simulator, surface)

    @staticmethod
    def _front_axis_sign(front_dir_xy: np.ndarray) -> tuple[int, float] | None:
        """把水平方向向量映射为 (主导轴, 符号)。"""
        if float(np.linalg.norm(front_dir_xy)) < 1e-6:
            return None
        axis = int(np.argmax(np.abs(front_dir_xy)))
        sign = 1.0 if front_dir_xy[axis] >= 0.0 else -1.0
        return axis, sign

    @staticmethod
    def _compute_front(
        mins: np.ndarray,
        maxs: np.ndarray,
        tall_mask: np.ndarray,
        seat_min: np.ndarray,
        seat_max: np.ndarray,
    ) -> tuple[int, float] | None:
        """从高出坐面的 geom 推断前缘方向，返回 (主导水平轴, 远离靠背的符号)。"""
        if not bool(tall_mask.any()):
            return None
        t_min = mins[tall_mask]
        t_max = maxs[tall_mask]
        centers = 0.5 * (t_min + t_max)
        areas = (t_max[:, 0] - t_min[:, 0]) * (t_max[:, 1] - t_min[:, 1])
        if float(areas.sum()) <= 0.0:
            return None
        back_xy = np.average(centers[:, :2], axis=0, weights=areas)
        seat_center_xy = 0.5 * (seat_min[:2] + seat_max[:2])
        return FurnitureSurfaceSampler._front_axis_sign(seat_center_xy - back_xy)

    def get_surface_top_z(self, prim_path: str) -> float:
        return self._surface_z[prim_path]

    def get_front_dir_xy(self, prim_path: str) -> np.ndarray | None:
        """家具正面方向的世界 xy 单位向量（指向前缘/座位朝向侧）；未识别返回 None。

        仅 seat_only 且成功识别前缘方向的家具（如沙发）有值；茶几等无此项。
        """
        front = self._front.get(prim_path)
        if front is None:
            return None
        axis, sign, _ = front
        v = np.zeros(2, dtype=float)
        v[axis] = sign
        return v

    def y_within_clearance(
        self, prim_path: str, y: float, clearance: float
    ) -> bool:
        """y 离该物体 AABB 两端 > clearance（沿长度方向远离两端，如沙发扶手）。

        y 在范围内则要求内缩 clearance；y 在范围外（远离物体）也通过。
        未 bind（AABB 缺失）时返回 True（不限制）。
        """
        aabb = self._aabbs.get(prim_path)
        if aabb is None:
            return True
        min_y = float(aabb[0][1])
        max_y = float(aabb[1][1])
        return abs(y - min_y) > clearance and abs(y - max_y) > clearance

    def _bind_oriented_rect(self, simulator: Any, surface: FurnitureSurface) -> None:
        if surface.dimensions is None:
            return
        dims = np.asarray(surface.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims[:2] <= 1e-6):
            return
        geometry_center_local = np.zeros(3, dtype=float)
        if surface.geometry_center is not None:
            geometry_center_local = np.asarray(surface.geometry_center, dtype=float)
            if geometry_center_local.shape != (3,):
                geometry_center_local = np.zeros(3, dtype=float)
        try:
            obj = simulator.get_object(surface.prim_path)
            pos, quat_xyzw = obj.get_world_pose()
        except Exception:
            return
        rot = _quat_xyzw_to_matrix(np.asarray(quat_xyzw, dtype=float))
        center_local = geometry_center_local.copy()
        if surface.surface_local_center_xy is not None:
            support_center_xy = np.asarray(
                surface.surface_local_center_xy,
                dtype=float,
            )
            if support_center_xy.shape == (2,):
                center_local[:2] += support_center_xy
        center_world = np.asarray(pos, dtype=float) + rot @ center_local
        axes = rot[:2, :2].astype(float)
        for idx in range(2):
            norm = float(np.linalg.norm(axes[:, idx]))
            if norm <= 1e-8:
                return
            axes[:, idx] /= norm
        if surface.surface_local_half_extents_xy is not None:
            half_extents = np.asarray(
                surface.surface_local_half_extents_xy,
                dtype=float,
            )
            if half_extents.shape != (2,) or np.any(half_extents <= 1e-6):
                return
        else:
            half_extents = 0.5 * dims[:2]
        self._oriented_rects[surface.prim_path] = (
            center_world[:2].astype(float),
            axes,
            half_extents.astype(float),
        )

    def get_oriented_surface_rect(
        self,
        prim_path: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        rect = self._oriented_rects.get(prim_path)
        if rect is None:
            return None
        center_xy, axes, half_extents = rect
        return (
            np.asarray(center_xy, dtype=float).copy(),
            np.asarray(axes, dtype=float).copy(),
            np.asarray(half_extents, dtype=float).copy(),
        )

    @staticmethod
    def _apply_edge_band(
        rng: np.random.Generator,
        *,
        xlo: float,
        xhi: float,
        ylo: float,
        yhi: float,
        edge_band_width: float | None,
    ) -> tuple[float, float, float, float]:
        if edge_band_width is None or edge_band_width <= 0.0:
            return xlo, xhi, ylo, yhi
        axes = []
        if xhi > xlo:
            axes.append(0)
        if yhi > ylo:
            axes.append(1)
        if not axes:
            return xlo, xhi, ylo, yhi
        axis = int(rng.choice(axes))
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        lo, hi = (xlo, xhi) if axis == 0 else (ylo, yhi)
        band = min(float(edge_band_width), max(hi - lo, 0.0))
        if sign > 0.0:
            lo = hi - band
        else:
            hi = lo + band
        if axis == 0:
            xlo, xhi = lo, hi
        else:
            ylo, yhi = lo, hi
        return xlo, xhi, ylo, yhi

    def _sample_oriented_surface_position(
        self,
        rng: np.random.Generator,
        prim_path: str,
        *,
        margin: float,
    ) -> list[float] | None:
        rect = self._oriented_rects.get(prim_path)
        if rect is None:
            return None
        center_xy, axes, half_extents = rect
        xlo = -float(half_extents[0]) + float(margin)
        xhi = float(half_extents[0]) - float(margin)
        ylo = -float(half_extents[1]) + float(margin)
        yhi = float(half_extents[1]) - float(margin)
        if xhi < xlo:
            xlo = xhi = 0.0
        if yhi < ylo:
            ylo = yhi = 0.0
        surface = self._surface_by_path[prim_path]
        xlo, xhi, ylo, yhi = self._apply_edge_band(
            rng,
            xlo=xlo,
            xhi=xhi,
            ylo=ylo,
            yhi=yhi,
            edge_band_width=surface.edge_band_width,
        )
        local = np.array(
            [float(rng.uniform(xlo, xhi)), float(rng.uniform(ylo, yhi))],
            dtype=float,
        )
        xy = center_xy + axes @ local
        return [float(xy[0]), float(xy[1]), float(self._surface_z[prim_path])]

    def sample_surface_position(
        self,
        rng: np.random.Generator,
        prim_path: str,
        *,
        margin: float = 0.05,
    ) -> list[float]:
        """在指定家具表面（AABB 顶面内缩 margin）均匀采样 [x, y, z]。

        seat_only 家具：采样范围已是坐面 AABB；若识别出靠背方向，再沿"前后"轴
        收缩到靠前 front_band_ratio 的深度带内，使物品落在靠近前缘、机器人易达处。
        """
        surface_margin = self._surface_by_path[prim_path].margin
        eff_margin = float(surface_margin) if surface_margin is not None else margin
        oriented_pos = self._sample_oriented_surface_position(
            rng,
            prim_path,
            margin=eff_margin,
        )
        if oriented_pos is not None:
            return oriented_pos
        min_xyz, max_xyz = self._aabbs[prim_path]
        xlo, xhi = min_xyz[0] + eff_margin, max_xyz[0] - eff_margin
        ylo, yhi = min_xyz[1] + eff_margin, max_xyz[1] - eff_margin

        front = self._front.get(prim_path)
        if front is not None:
            axis, sign, band_ratio = front
            lo, hi = (xlo, xhi) if axis == 0 else (ylo, yhi)
            if hi > lo:
                band = band_ratio * (hi - lo)
                if sign > 0.0:  # 前缘在 +axis 侧
                    lo = hi - band
                else:  # 前缘在 -axis 侧
                    hi = lo + band
            if axis == 0:
                xlo, xhi = lo, hi
            else:
                ylo, yhi = lo, hi
        else:
            edge_band_width = self._surface_by_path[prim_path].edge_band_width
            xlo, xhi, ylo, yhi = self._apply_edge_band(
                rng,
                xlo=xlo,
                xhi=xhi,
                ylo=ylo,
                yhi=yhi,
                edge_band_width=edge_band_width,
            )

        # margin 过大导致区间反转时夹回中点，避免 uniform 报错。
        if xhi < xlo:
            xlo = xhi = 0.5 * (min_xyz[0] + max_xyz[0])
        if yhi < ylo:
            ylo = yhi = 0.5 * (min_xyz[1] + max_xyz[1])
        x = float(rng.uniform(xlo, xhi))
        y = float(rng.uniform(ylo, yhi))
        z = self._surface_z[prim_path]
        return [x, y, z]

    @staticmethod
    def _get_geom_boxes(
        simulator: Any,
        prim_path: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """枚举 prim 对象所有 geom，返回各 geom 的世界 AABB (mins, maxs)，形状均 (N, 3)。"""
        obj = simulator.get_object(prim_path)
        obj._ensure_bound()
        model = simulator.model
        data = simulator.data

        # 收集该对象所有 body（含 root 与子 body）的 mujoco body id。
        body_ids: set[int] = set()
        for logical_name in obj.get_body_names():
            mjcf_name = obj._resolve_prefixed_name(logical_name, "body")
            if mjcf_name is None:
                continue
            try:
                body_ids.add(int(model.body_name2id(mjcf_name)))
            except Exception:
                continue

        mins: list[np.ndarray] = []
        maxs: list[np.ndarray] = []
        geom_bodyids = np.asarray(model.geom_bodyid, dtype=int)
        geom_xpos = np.asarray(data.geom_xpos, dtype=float)
        geom_size = np.asarray(model.geom_size, dtype=float)
        # mesh geom 的 geom_size≈0（尺寸不在 size 字段），仅用它会把 AABB 坍缩到原点。
        # 优先用 model.geom_aabb（局部中心+半边，对 mesh 可靠），按 geom_xmat/xpos 变换到世界。
        geom_aabb = getattr(model, "geom_aabb", None)
        geom_xmat = np.asarray(getattr(data, "geom_xmat", np.empty(0)), dtype=float)
        has_aabb = (
            geom_aabb is not None
            and geom_xmat.size > 0
            and len(geom_aabb) == int(model.ngeom)
        )
        if has_aabb:
            geom_aabb = np.asarray(geom_aabb, dtype=float)
            # 8 个角点的符号组合 (8, 3)。
            signs = np.array(
                [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=float,
            )
        for gid in range(int(model.ngeom)):
            bid = int(geom_bodyids[gid])
            if bid not in body_ids:
                continue
            if has_aabb and bool(np.any(geom_aabb[gid, 3:] > 1e-9)):
                local_center = geom_aabb[gid, :3]
                half = geom_aabb[gid, 3:]
                rot = geom_xmat[gid].reshape(3, 3)
                center_world = geom_xpos[gid] + rot @ local_center
                corners = center_world + (signs * half) @ rot.T  # (8, 3)
                mins.append(corners.min(axis=0))
                maxs.append(corners.max(axis=0))
            else:
                center = geom_xpos[gid]
                half = geom_size[gid]
                mins.append(center - half)
                maxs.append(center + half)

        if not mins:
            pos, _ = obj.get_world_pose()
            pos = np.asarray(pos, dtype=float)
            return pos.reshape(1, 3).copy(), pos.reshape(1, 3).copy()
        return np.asarray(mins, dtype=float), np.asarray(maxs, dtype=float)

    @classmethod
    def _get_body_aabb(
        cls,
        simulator: Any,
        prim_path: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """枚举 prim 对象所有 geom，计算世界坐标 AABB (min, max)。"""
        mins, maxs = cls._get_geom_boxes(simulator, prim_path)
        return np.min(mins, axis=0), np.max(maxs, axis=0)


__all__ = ["FurnitureSurface", "FurnitureSurfaceSampler"]
