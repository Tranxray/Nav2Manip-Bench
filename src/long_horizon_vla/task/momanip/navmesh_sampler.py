from __future__ import annotations

from heapq import heappop, heappush
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

from long_horizon_vla.task.common import NavmeshSampler


class MomanipNavmeshSampler(NavmeshSampler):
    """Navmesh sampler with momanip-local 2D A* path planning helpers."""

    def __init__(self, *args, obstacle_clearance: float = 0.05, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._static_obstacle_aabbs_xy: list[tuple[np.ndarray, np.ndarray]] = []
        self._static_obstacle_obbs_xy: list[
            tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = []
        self._obstacle_aabbs_xy: list[tuple[np.ndarray, np.ndarray]] = []
        self._obstacle_obbs_xy: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._obstacle_clearance = float(obstacle_clearance)
        self._static_clearance_at: Callable[[np.ndarray], float] | None = None
        self._static_clearance_batch: Callable[[np.ndarray], np.ndarray] | None = None
        self._last_path_metrics: dict[str, Any] = {}
        self._triangle_spatial_index_cache: tuple[
            np.ndarray,
            float,
            dict[tuple[int, int], list[int]],
        ] | None = None

    @property
    def last_path_metrics(self) -> dict[str, Any]:
        return dict(self._last_path_metrics)

    def set_static_obstacle_aabbs(
        self,
        obstacles: Sequence[tuple[Sequence[float], Sequence[float]]],
    ) -> None:
        """Register persistent scene obstacles such as walls.

        These obstacles survive ``clear_obstacle_aabbs()`` so per-episode
        platform reset only clears the dynamic platform obstacle.
        """
        self._static_clearance_at = None
        self._static_clearance_batch = None
        self._static_obstacle_aabbs_xy = [
            (
                np.asarray(min_xyz, dtype=float)[:2].copy(),
                np.asarray(max_xyz, dtype=float)[:2].copy(),
            )
            for min_xyz, max_xyz in obstacles
        ]
        self._static_obstacle_obbs_xy = []

    def set_static_obstacle_obbs(
        self,
        obstacles: Sequence[
            tuple[Sequence[float], Sequence[Sequence[float]], Sequence[float]]
        ],
    ) -> None:
        self._static_clearance_at = None
        self._static_clearance_batch = None
        self._static_obstacle_aabbs_xy = []
        self._static_obstacle_obbs_xy = self._normalize_obbs(obstacles)

    def clear_static_obstacles(self) -> None:
        self._static_clearance_at = None
        self._static_clearance_batch = None
        self._static_obstacle_aabbs_xy = []
        self._static_obstacle_obbs_xy = []

    def set_static_clearance_query(
        self, query: Callable[[np.ndarray], float], *,
        batch_query: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """Install signed XY distance to the complete current static world.

        The caller must include all static collision geometry, not just the
        target's local replacement. This replaces static boxes only. Dynamic
        obstacles, footprint radius, safety margins and navmesh checks remain.
        Registering a new static world invalidates the query automatically.
        """
        if not callable(query):
            raise TypeError("Static clearance query must be callable")
        if batch_query is not None and not callable(batch_query):
            raise TypeError("Static batch clearance query must be callable")
        self._static_clearance_at = query
        self._static_clearance_batch = batch_query

    def set_obstacle_aabbs(
        self,
        obstacles: Sequence[tuple[Sequence[float], Sequence[float]]],
    ) -> None:
        self._obstacle_aabbs_xy = [
            (
                np.asarray(min_xyz, dtype=float)[:2].copy(),
                np.asarray(max_xyz, dtype=float)[:2].copy(),
            )
            for min_xyz, max_xyz in obstacles
        ]
        self._obstacle_obbs_xy = []

    def set_obstacle_obbs(
        self,
        obstacles: Sequence[
            tuple[Sequence[float], Sequence[Sequence[float]], Sequence[float]]
        ],
    ) -> None:
        """Register oriented 2D obstacle rectangles.

        Each obstacle is ``(center_xy, axes_xy, half_extents_xy)`` where
        ``axes_xy`` is a 2x2 matrix whose columns are unit local x/y axes in
        world xy. This avoids overblocking rotated long tables with world AABBs.
        """
        self._obstacle_aabbs_xy = []
        self._obstacle_obbs_xy = self._normalize_obbs(obstacles)

    @staticmethod
    def _normalize_obbs(
        obstacles: Sequence[
            tuple[Sequence[float], Sequence[Sequence[float]], Sequence[float]]
        ],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        normalized: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for center_xy, axes_xy, half_extents_xy in obstacles:
            center = np.asarray(center_xy, dtype=float)[:2].copy()
            axes = np.asarray(axes_xy, dtype=float).copy()
            if axes.shape != (2, 2):
                continue
            for idx in range(2):
                norm = float(np.linalg.norm(axes[:, idx]))
                if norm <= 1e-8:
                    break
                axes[:, idx] /= norm
            else:
                half = np.asarray(half_extents_xy, dtype=float)[:2].copy()
                if half.shape == (2,) and bool(np.all(half > 0.0)):
                    normalized.append((center, axes, half))
        return normalized

    def clear_obstacle_aabbs(self) -> None:
        self._obstacle_aabbs_xy = []
        self._obstacle_obbs_xy = []

    def warm_navmesh_spatial_index(self) -> None:
        self._triangle_spatial_index()

    def _triangle_spatial_index(
        self,
    ) -> tuple[np.ndarray, float, dict[tuple[int, int], list[int]]]:
        cached = self._triangle_spatial_index_cache
        if cached is not None:
            return cached
        mesh_min = self._triangle_bounds_min_xy.min(axis=0).astype(float)
        mesh_max = self._triangle_bounds_max_xy.max(axis=0).astype(float)
        extent = np.maximum(mesh_max - mesh_min, 1e-6)
        # 0.5m keeps each lookup local without building a huge per-scene grid.
        cell_size = float(np.clip(0.5 * np.min(extent), 0.25, 0.75))
        cells: dict[tuple[int, int], list[int]] = {}
        for tri_idx, (tri_min, tri_max) in enumerate(
            zip(self._triangle_bounds_min_xy, self._triangle_bounds_max_xy)
        ):
            lo = np.floor(
                (np.asarray(tri_min, dtype=float) - mesh_min) / cell_size
            ).astype(int)
            hi = np.floor(
                (np.asarray(tri_max, dtype=float) - mesh_min) / cell_size
            ).astype(int)
            for ix in range(int(lo[0]), int(hi[0]) + 1):
                for iy in range(int(lo[1]), int(hi[1]) + 1):
                    cells.setdefault((ix, iy), []).append(int(tri_idx))
        cached = (mesh_min, cell_size, cells)
        self._triangle_spatial_index_cache = cached
        return cached

    def _is_point_in_navmesh_xy(self, point_xy: np.ndarray) -> bool:
        point = np.asarray(point_xy, dtype=float)[:2]
        mesh_min, cell_size, cells = self._triangle_spatial_index()
        key_arr = np.floor((point - mesh_min) / cell_size).astype(int)
        tri_indices = cells.get((int(key_arr[0]), int(key_arr[1])), ())
        for tri_idx in tri_indices:
            if bool(
                np.any(point < self._triangle_bounds_min_xy[tri_idx] - 1e-8)
                or np.any(point > self._triangle_bounds_max_xy[tri_idx] + 1e-8)
            ):
                continue
            if self._point_in_triangle_xy(point, self._triangles_xy[tri_idx]):
                return True
        return False

    def is_position_valid(
        self,
        center_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float | None = None,
    ) -> bool:
        offsets = self._footprint_offsets_for_radius(footprint_radius)
        return self._is_position_valid(
            np.asarray(center_xy, dtype=float)[:2],
            offsets,
        )

    def _is_navmesh_position_valid(
        self,
        center_xy: np.ndarray,
        offsets_xy: np.ndarray,
    ) -> bool:
        """Apply the exact footprint test through the spatial index.

        Calling ``super()._is_position_valid`` here silently bypasses this
        class's indexed ``_is_point_in_navmesh_xy`` override and scans every
        triangle for every footprint point.  The indexed query uses the same
        triangle bounds and point-in-triangle predicate, so this changes cost,
        not acceptance semantics.
        """

        footprint_points_xy = (
            np.asarray(center_xy, dtype=float)[:2]
            + np.asarray(offsets_xy, dtype=float)
        )
        return bool(np.all(self._points_in_navmesh_xy(footprint_points_xy)))

    def _points_in_navmesh_xy(self, points_xy: np.ndarray, *, atol: float = 1e-8) -> np.ndarray:
        """``_is_point_in_navmesh_xy`` of every point in one array pass.

        Each (point, cell triangle) pair is tested with the same bounds margin and
        the same signed-area expression and tolerance as the scalar
        predicate, elementwise in float64, so every result is identical.
        """
        points = np.asarray(points_xy, dtype=float)[:, :2]
        mesh_min, cell_size, cells = self._triangle_spatial_index()
        keys = np.floor((points - mesh_min) / cell_size).astype(int)
        owners: list[int] = []
        triangles: list[int] = []
        for index, (ix, iy) in enumerate(keys.tolist()):
            found = cells.get((int(ix), int(iy)), ())
            owners.extend([index] * len(found))
            triangles.extend(found)
        inside = np.zeros(len(points), dtype=bool)
        if not triangles:
            return inside
        owner = np.asarray(owners, dtype=int)
        tri = np.asarray(triangles, dtype=int)
        p = points[owner]
        in_bounds = ~(
            np.any(p < self._triangle_bounds_min_xy[tri] - 1e-8, axis=1)
            | np.any(p > self._triangle_bounds_max_xy[tri] + 1e-8, axis=1)
        )
        corners = self._triangles_xy[tri]
        has_neg = np.zeros(len(tri), dtype=bool)
        has_pos = np.zeros(len(tri), dtype=bool)
        for idx in range(3):
            b = corners[:, idx]
            c = corners[:, (idx + 1) % 3]
            sign = (p[:, 0] - c[:, 0]) * (b[:, 1] - c[:, 1]) - (b[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])
            has_neg |= sign < -atol
            has_pos |= sign > atol
        np.logical_or.at(inside, owner, in_bounds & ~(has_neg & has_pos))
        return inside

    def _is_position_valid(
        self,
        center_xy: np.ndarray,
        offsets_xy: np.ndarray,
    ) -> bool:
        if not self._is_navmesh_position_valid(center_xy, offsets_xy):
            return False
        if self._static_clearance_at is not None:
            radius = float(np.max(np.linalg.norm(offsets_xy, axis=1)))
            return self.obstacle_clearance_xy(center_xy, radius)[0] >= 0.0
        obstacle_aabbs = [
            *self._static_obstacle_aabbs_xy,
            *self._obstacle_aabbs_xy,
        ]
        obstacle_obbs = [
            *self._static_obstacle_obbs_xy,
            *self._obstacle_obbs_xy,
        ]
        if not obstacle_aabbs and not obstacle_obbs:
            return True
        radius = float(np.max(np.linalg.norm(offsets_xy, axis=1)))
        margin = radius + self._obstacle_clearance
        center = np.asarray(center_xy, dtype=float)[:2]
        for min_xy, max_xy in obstacle_aabbs:
            expanded_min = np.asarray(min_xy, dtype=float) - margin
            expanded_max = np.asarray(max_xy, dtype=float) + margin
            if bool(np.all(center >= expanded_min) and np.all(center <= expanded_max)):
                return False
        for obb_center, axes, half_extents in obstacle_obbs:
            local = axes.T @ (center - obb_center)
            if bool(np.all(np.abs(local) <= half_extents + margin)):
                return False
        return True

    def is_segment_valid(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float | None = None,
        step: float = 0.05,
        deadline: float | None = None,
    ) -> bool:
        offsets = self._footprint_offsets_for_radius(footprint_radius)
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        dist = float(np.linalg.norm(goal - start))
        n_steps = max(1, int(np.ceil(dist / max(float(step), 1e-4))))
        for alpha in np.linspace(0.0, 1.0, n_steps + 1):
            if deadline is not None and time.monotonic() >= float(deadline):
                return False
            point = (1.0 - float(alpha)) * start + float(alpha) * goal
            if not self._is_position_valid(point, offsets):
                return False
        return True

    def disk_clearance_xy(
        self,
        center_xy: Sequence[float] | np.ndarray,
        radius: float,
        *,
        extra_clearance: float = 0.0,
        static_clearance_at: Callable[[np.ndarray], float] | None = None,
    ) -> tuple[float, str | None]:
        """Return signed 2D clearance for a disk against navmesh and obstacles.

        Positive values mean clearance to the closest registered obstacle after
        accounting for the disk radius and configured obstacle clearance.
        ``inf`` means the disk is valid and no obstacle is registered nearby.
        An optional static query replaces only static boxes; radius, obstacle
        clearance, dynamic boxes and navmesh boundaries are still checked.
        Navmesh boundary failures are reported as ``(-inf, "navmesh")`` because
        this sampler does not maintain a signed distance field to triangle edges.
        """
        center = np.asarray(center_xy, dtype=float)[:2]
        disk_radius = max(float(radius) + float(extra_clearance), 0.0)
        if static_clearance_at is None:
            static_clearance_at = self._static_clearance_at
        offsets = self._build_circular_footprint_offsets_xy(
            disk_radius,
            self.footprint_n_samples,
        )
        if not self._is_navmesh_position_valid(center, offsets):
            return float("-inf"), "navmesh"

        obstacle_aabbs = [
            *(self._static_obstacle_aabbs_xy if static_clearance_at is None else []),
            *self._obstacle_aabbs_xy,
        ]
        obstacle_obbs = [
            *(self._static_obstacle_obbs_xy if static_clearance_at is None else []),
            *self._obstacle_obbs_xy,
        ]
        if not obstacle_aabbs and not obstacle_obbs and static_clearance_at is None:
            return float("inf"), None

        required_clearance = (
            max(float(radius), 0.0)
            + self._obstacle_clearance
            + max(float(extra_clearance), 0.0)
        )
        if static_clearance_at is None:
            return self._refined_obstacle_clearance_xy(
                center, obstacle_aabbs, obstacle_obbs, required_clearance
            )
        min_clearance = float("inf")
        reason: str | None = None
        if static_clearance_at is not None:
            min_clearance = float(static_clearance_at(center)) - required_clearance
            if np.isnan(min_clearance):
                raise ValueError("Invalid static collision clearance")
            reason = "static_collision_footprint"
        for min_xy, max_xy in obstacle_aabbs:
            distance = self._point_aabb_signed_distance_xy(
                center,
                np.asarray(min_xy, dtype=float),
                np.asarray(max_xy, dtype=float),
            )
            clearance = float(distance - required_clearance)
            if clearance < min_clearance:
                min_clearance = clearance
                reason = "obstacle_aabb"
        for obb_center, axes, half_extents in obstacle_obbs:
            local = axes.T @ (center - obb_center)
            distance = self._point_aabb_signed_distance_xy(
                local,
                -np.asarray(half_extents, dtype=float),
                np.asarray(half_extents, dtype=float),
            )
            clearance = float(distance - required_clearance)
            if clearance < min_clearance:
                min_clearance = clearance
                reason = "obstacle_obb"
        if min_clearance < 0.0:
            return min_clearance, reason
        return min_clearance, None

    def _refined_obstacle_clearance_xy(self, center, aabbs, obbs, required):
        """Find nearby minima in batches, then preserve scalar boundary/tie rules."""
        distances = []
        if aabbs:
            bounds = np.asarray(aabbs, dtype=float)
            distances.append(self._points_aabb_signed_distances_xy(
                center, bounds[:, 0], bounds[:, 1]))
        if obbs:
            centers = np.asarray([o[0] for o in obbs])
            axes = np.asarray([o[1] for o in obbs])
            halves = np.asarray([o[2] for o in obbs])
            local = np.einsum("ni,nij->nj", center - centers, axes)
            distances.append(self._points_aabb_signed_distances_xy(local, -halves, halves))
        if not distances:
            return float("inf"), None
        approximate = np.concatenate(distances) - required
        best = float(np.min(approximate, where=~np.isnan(approximate), initial=np.inf))
        if np.isposinf(best):
            return float("inf"), None
        # Reduction order can differ by a few ulps. Re-evaluate all near ties
        # in original AABB/OBB order using the exact old scalar expressions.
        tolerance = 1e-12 * max(1.0, abs(best)) if np.isfinite(best) else 0.0
        nearby = np.flatnonzero(approximate <= best + tolerance)
        clearance, reason = float("inf"), None
        for index in nearby:
            if index < len(aabbs):
                lower, upper = aabbs[index]
                value = self._point_aabb_signed_distance_xy(center, lower, upper) - required
                candidate_reason = "obstacle_aabb"
            else:
                position, axes, half = obbs[index - len(aabbs)]
                local = axes.T @ (center - position)
                value = self._point_aabb_signed_distance_xy(local, -half, half) - required
                candidate_reason = "obstacle_obb"
            if value < clearance:
                clearance, reason = float(value), candidate_reason
        return clearance, reason if clearance < 0.0 else None

    def _packed_obstacle_arrays(self):
        """Reuse registered bounds until a setter replaces an obstacle list.

        Registration copies caller-owned arrays. Updating geometry requires a
        setter, so every scalar query can keep its original early exit without
        repacking all scene obstacles at each footprint point.
        """
        sources = (self._static_obstacle_aabbs_xy, self._obstacle_aabbs_xy,
                   self._static_obstacle_obbs_xy, self._obstacle_obbs_xy)
        cached = getattr(self, "_packed_obstacle_cache", None)
        if cached is not None and all(a is b for a, b in zip(sources, cached[0])):
            return cached[1]
        aabbs = [*sources[0], *sources[1]]
        obbs = [*sources[2], *sources[3]]
        arrays = (
            np.asarray(aabbs, dtype=float).reshape(-1, 2, 2),
            np.asarray([o[0] for o in obbs], dtype=float).reshape(-1, 2),
            np.asarray([o[1] for o in obbs], dtype=float).reshape(-1, 2, 2),
            np.asarray([o[2] for o in obbs], dtype=float).reshape(-1, 2),
        )
        self._packed_obstacle_cache = sources, arrays
        return arrays

    def obstacle_clearance_xy(
        self,
        center_xy: Sequence[float] | np.ndarray,
        radius: float,
        *,
        extra_clearance: float = 0.0,
    ) -> tuple[float, str | None]:
        """Return signed clearance against registered obstacles only."""
        center = np.asarray(center_xy, dtype=float)[:2]
        if self._static_clearance_at is not None:
            required = (max(float(radius), 0.0) + self._obstacle_clearance
                        + max(float(extra_clearance), 0.0))
            value = float(self._static_clearance_at(center)) - required
            if np.isnan(value):
                raise ValueError("Invalid static collision clearance")
            dynamic, reason = self._refined_obstacle_clearance_xy(
                center, self._obstacle_aabbs_xy, self._obstacle_obbs_xy, required)
            if dynamic < value:
                return dynamic, reason
            return value, "static_collision_footprint" if value < 0 else None
        bounds, centers, axes, halves = self._packed_obstacle_arrays()
        if not len(bounds) and not len(centers):
            return float("inf"), None

        required_clearance = (
            max(float(radius), 0.0)
            + self._obstacle_clearance
            + max(float(extra_clearance), 0.0)
        )
        min_clearance = float("inf")
        reason: str | None = None
        if len(bounds):
            distances = self._points_aabb_signed_distances_xy(
                center, bounds[:, 0], bounds[:, 1]
            )
            clearance = float(
                np.min(distances, where=~np.isnan(distances), initial=np.inf)
            ) - required_clearance
            if clearance < min_clearance:
                min_clearance, reason = clearance, "obstacle_aabb"
        if len(centers):
            local = np.einsum("ni,nij->nj", center - centers, axes)
            distances = self._points_aabb_signed_distances_xy(local, -halves, halves)
            clearance = float(
                np.min(distances, where=~np.isnan(distances), initial=np.inf)
            ) - required_clearance
            if clearance < min_clearance:
                min_clearance, reason = clearance, "obstacle_obb"
        if min_clearance < 0.0:
            return min_clearance, reason
        return min_clearance, None

    def fast_disk_clearance_xy(
        self,
        center_xy: Sequence[float] | np.ndarray,
        radius: float,
        *,
        extra_clearance: float = 0.0,
    ) -> tuple[float, str | None]:
        """Cheap disk clearance for high-frequency planner expansion.

        This checks only the disk center against the navmesh, then computes the
        disk radius clearance analytically against registered AABB/OBB
        obstacles. Use full ``disk_clearance_xy`` for final path validation.
        """
        center = np.asarray(center_xy, dtype=float)[:2]
        point_offsets = np.zeros((1, 2), dtype=float)
        if not self._is_navmesh_position_valid(center, point_offsets):
            return float("-inf"), "navmesh"

        return self.obstacle_clearance_xy(
            center, radius, extra_clearance=extra_clearance
        )

    def fast_disk_clearance_batch_xy(
        self,
        centers_xy: np.ndarray,
        radius: float,
        *,
        extra_clearance: float = 0.0,
    ) -> tuple[np.ndarray, list[str | None]]:
        """Evaluate the same point and obstacle checks for a batch of disks."""
        centers = np.asarray(centers_xy, dtype=float)
        if centers.ndim != 2 or centers.shape[1] < 2:
            raise ValueError("centers_xy must have shape (N, 2)")
        centers = centers[:, :2]
        count = len(centers)
        clearances = np.full(count, np.inf, dtype=float)
        reasons: list[str | None] = [None] * count
        if not count:
            return clearances, reasons
        if self._static_clearance_at is not None:
            if self._static_clearance_batch is None:
                for index, point in enumerate(centers):
                    clearances[index], reasons[index] = self.fast_disk_clearance_xy(
                        point, radius, extra_clearance=extra_clearance)
                return clearances, reasons
            # Keep the exact scalar navmesh predicate and dynamic-obstacle tie
            # policy. Only the static-world geometry query is vectorized.
            offsets = np.zeros((1, 2), dtype=float)
            valid = np.asarray([self._is_navmesh_position_valid(p, offsets)
                                for p in centers], dtype=bool)
            for index in np.flatnonzero(~valid):
                clearances[index], reasons[int(index)] = -np.inf, "navmesh"
            indices = np.flatnonzero(valid)
            if not len(indices):
                return clearances, reasons
            values = np.asarray(self._static_clearance_batch(centers[indices]), dtype=float)
            if values.shape != (len(indices),) or np.isnan(values).any():
                raise ValueError("Invalid static collision batch clearance")
            required = (max(float(radius), 0.0) + self._obstacle_clearance
                        + max(float(extra_clearance), 0.0))
            values = values - required
            for index, value in zip(indices, values, strict=True):
                dynamic, reason = self._refined_obstacle_clearance_xy(
                    centers[index], self._obstacle_aabbs_xy, self._obstacle_obbs_xy, required)
                if dynamic < value:
                    clearances[index], reasons[int(index)] = dynamic, reason
                else:
                    clearances[index] = value
                    reasons[int(index)] = "static_collision_footprint" if value < 0 else None
            return clearances, reasons

        mesh_min, cell_size, cells = self._triangle_spatial_index()
        cell_keys = np.floor((centers - mesh_min) / cell_size).astype(int)
        unique_keys, inverse = np.unique(cell_keys, axis=0, return_inverse=True)
        valid = np.zeros(count, dtype=bool)
        for group, key in enumerate(unique_keys):
            point_indices = np.flatnonzero(inverse == group)
            tri_indices = cells.get((int(key[0]), int(key[1])), ())
            if not tri_indices:
                continue
            points = centers[point_indices]
            triangles = self._triangles_xy[np.asarray(tri_indices, dtype=int)]
            in_bounds = np.all(
                (points[:, None, :] >= self._triangle_bounds_min_xy[tri_indices][None, :, :] - 1e-8)
                & (points[:, None, :] <= self._triangle_bounds_max_xy[tri_indices][None, :, :] + 1e-8),
                axis=-1,
            )
            has_neg = np.zeros(in_bounds.shape, dtype=bool)
            has_pos = np.zeros(in_bounds.shape, dtype=bool)
            for corner in range(3):
                b = triangles[None, :, corner, :]
                c = triangles[None, :, (corner + 1) % 3, :]
                sign = ((points[:, None, 0] - c[..., 0]) * (b[..., 1] - c[..., 1])
                        - (points[:, None, 1] - c[..., 1]) * (b[..., 0] - c[..., 0]))
                has_neg |= sign < -1e-8
                has_pos |= sign > 1e-8
            valid[point_indices] = np.any(in_bounds & ~(has_neg & has_pos), axis=1)

        for index in np.flatnonzero(~valid):
            clearances[index] = float("-inf")
            reasons[int(index)] = "navmesh"
        if not np.any(valid):
            return clearances, reasons

        obstacle_aabbs = [*self._static_obstacle_aabbs_xy, *self._obstacle_aabbs_xy]
        obstacle_obbs = [*self._static_obstacle_obbs_xy, *self._obstacle_obbs_xy]
        if not obstacle_aabbs and not obstacle_obbs:
            return clearances, reasons

        required_clearance = (
            max(float(radius), 0.0) + self._obstacle_clearance
            + max(float(extra_clearance), 0.0)
        )

        candidates: list[np.ndarray] = []
        if obstacle_aabbs:
            aabb_min = np.stack([item[0] for item in obstacle_aabbs])
            aabb_max = np.stack([item[1] for item in obstacle_aabbs])
            points = centers[:, None, :]
            outside = np.maximum(
                np.maximum(aabb_min[None, :, :] - points, points - aabb_max[None, :, :]),
                0.0,
            )
            outside_dist = np.linalg.norm(outside, axis=-1)
            inside_margin = np.min(
                np.minimum(points - aabb_min[None, :, :], aabb_max[None, :, :] - points),
                axis=-1,
            )
            candidates.append(
                np.where(outside_dist > 0.0, outside_dist, -inside_margin)
                - required_clearance
            )
        for obb_center, axes, half_extents in obstacle_obbs:
            local = (centers - obb_center) @ axes
            outside = np.maximum(np.abs(local) - half_extents, 0.0)
            outside_dist = np.linalg.norm(outside, axis=-1)
            inside_margin = np.min(half_extents - np.abs(local), axis=-1)
            candidates.append(
                np.where(outside_dist > 0.0, outside_dist, -inside_margin)[:, None]
                - required_clearance
            )
        approximate = np.concatenate(candidates, axis=1)
        aabb_count = len(obstacle_aabbs)
        for index in np.flatnonzero(valid):
            point = centers[int(index)]
            row = approximate[int(index)]
            near_best = np.flatnonzero(row <= float(np.min(row)) + 1e-12)
            exact_best = float("inf")
            exact_reason: str | None = None
            for obstacle_index in near_best:
                obstacle_i = int(obstacle_index)
                if obstacle_i < aabb_count:
                    bmin, bmax = obstacle_aabbs[obstacle_i]
                    distance = self._point_aabb_signed_distance_xy(point, bmin, bmax)
                    reason = "obstacle_aabb"
                else:
                    obb_center, axes, half_extents = obstacle_obbs[obstacle_i - aabb_count]
                    local = axes.T @ (point - obb_center)
                    distance = self._point_aabb_signed_distance_xy(
                        local, -half_extents, half_extents
                    )
                    reason = "obstacle_obb"
                candidate = float(distance - required_clearance)
                if candidate < exact_best:
                    exact_best = candidate
                    exact_reason = reason
            clearances[int(index)] = exact_best
            reasons[int(index)] = exact_reason if exact_best < 0.0 else None
        return clearances, reasons

    def plan_path_xy(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float | None = None,
        grid_resolution: float = 0.15,
        padding: float = 4.0,
        max_expansions: int = 50000,
        edge_step: float = 0.05,
        shortcut: bool = True,
        shortcut_max_dist: float = 0.8,
        clearance_cost_weight: float = 0.0,
        clearance_preferred: float = 0.5,
        clearance_hard_min: float = 0.0,
        clearance_sample_step: float | None = None,
        deadline: float | None = None,
    ) -> list[np.ndarray] | None:
        self._last_path_metrics = {
            "planner": "navmesh_astar",
            "success": False,
        }

        def _deadline_expired(stage: str) -> bool:
            if deadline is None or time.monotonic() < float(deadline):
                return False
            self._last_path_metrics.update(
                {
                    "failure_reason": "timeout",
                    "timeout_stage": str(stage),
                }
            )
            return True

        if _deadline_expired("before_validation"):
            return None
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        if not self.is_position_valid(start, footprint_radius=footprint_radius):
            self._last_path_metrics["failure_reason"] = "invalid_start"
            return None
        if not self.is_position_valid(goal, footprint_radius=footprint_radius):
            self._last_path_metrics["failure_reason"] = "invalid_goal"
            return None
        clearance_weight = max(float(clearance_cost_weight), 0.0)
        clearance_pref = max(float(clearance_preferred), 1e-6)
        clearance_hard = max(float(clearance_hard_min), 0.0)
        clearance_enabled = clearance_weight > 0.0 or clearance_hard > 0.0
        if self.is_segment_valid(
            start,
            goal,
            footprint_radius=footprint_radius,
            step=edge_step,
            deadline=deadline,
        ) and not clearance_enabled:
            path = [start, goal]
            self._last_path_metrics = self._path_metrics_xy(
                path,
                planner="straight_visible",
                grid_resolution=None,
                expansions=0,
                min_clearance_fn=None,
                clearance_cost_weight=clearance_weight,
                clearance_preferred=clearance_pref,
                clearance_hard_min=clearance_hard,
                path_cost=float(np.linalg.norm(goal - start)),
            )
            return path
        if _deadline_expired("straight_segment"):
            return None

        grid_res = max(float(grid_resolution), 1e-4)
        mesh_min = self._triangle_bounds_min_xy.min(axis=0)
        mesh_max = self._triangle_bounds_max_xy.max(axis=0)
        bounds_min = np.maximum(np.minimum(start, goal) - float(padding), mesh_min)
        bounds_max = np.minimum(np.maximum(start, goal) + float(padding), mesh_max)
        nx = int(np.ceil((bounds_max[0] - bounds_min[0]) / grid_res)) + 1
        ny = int(np.ceil((bounds_max[1] - bounds_min[1]) / grid_res)) + 1
        if nx <= 1 or ny <= 1:
            self._last_path_metrics["failure_reason"] = "invalid_grid_bounds"
            return None

        def _to_key(point: np.ndarray) -> tuple[int, int]:
            ix = int(np.round((float(point[0]) - bounds_min[0]) / grid_res))
            iy = int(np.round((float(point[1]) - bounds_min[1]) / grid_res))
            return int(np.clip(ix, 0, nx - 1)), int(np.clip(iy, 0, ny - 1))

        def _to_xy(key: tuple[int, int]) -> np.ndarray:
            return np.array(
                [
                    float(bounds_min[0] + key[0] * grid_res),
                    float(bounds_min[1] + key[1] * grid_res),
                ],
                dtype=float,
            )

        valid_cache: dict[tuple[int, int], bool] = {}
        edge_cache: dict[tuple[tuple[int, int], tuple[int, int]], bool] = {}
        clearance_grid: np.ndarray | None = None

        def _is_key_valid(key: tuple[int, int]) -> bool:
            cached = valid_cache.get(key)
            if cached is not None:
                return cached
            valid_cache[key] = self.is_position_valid(
                _to_xy(key),
                footprint_radius=footprint_radius,
            )
            return valid_cache[key]

        def _ensure_clearance_grid() -> np.ndarray:
            nonlocal clearance_grid
            if clearance_grid is not None:
                return clearance_grid

            valid_grid = np.zeros((nx, ny), dtype=bool)
            for ix in range(nx):
                for iy in range(ny):
                    valid_grid[ix, iy] = _is_key_valid((ix, iy))

            dist_grid = np.full((nx, ny), np.inf, dtype=float)
            heap: list[tuple[float, tuple[int, int]]] = []
            for ix in range(nx):
                for iy in range(ny):
                    if not valid_grid[ix, iy]:
                        dist_grid[ix, iy] = 0.0
                        heappush(heap, (0.0, (ix, iy)))

            if not heap:
                clearance_grid = dist_grid
                return clearance_grid

            distance_neighbors = [
                (+1, 0, grid_res),
                (-1, 0, grid_res),
                (0, +1, grid_res),
                (0, -1, grid_res),
                (+1, +1, float(np.sqrt(2.0)) * grid_res),
                (+1, -1, float(np.sqrt(2.0)) * grid_res),
                (-1, +1, float(np.sqrt(2.0)) * grid_res),
                (-1, -1, float(np.sqrt(2.0)) * grid_res),
            ]
            while heap:
                cur_dist, current = heappop(heap)
                if cur_dist > dist_grid[current] + 1e-9:
                    continue
                for dx, dy, step_cost in distance_neighbors:
                    nxt = (current[0] + dx, current[1] + dy)
                    if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny):
                        continue
                    nxt_dist = cur_dist + float(step_cost)
                    if nxt_dist + 1e-9 >= dist_grid[nxt]:
                        continue
                    dist_grid[nxt] = nxt_dist
                    heappush(heap, (nxt_dist, nxt))

            clearance_grid = dist_grid
            return clearance_grid

        def _clearance_for_xy(point_xy: np.ndarray) -> float:
            if not clearance_enabled:
                return float("inf")
            key = _to_key(np.asarray(point_xy, dtype=float)[:2])
            return float(_ensure_clearance_grid()[key])

        def _nearest_valid_key(
            preferred: tuple[int, int],
            exact: np.ndarray,
        ) -> tuple[int, int] | None:
            if _deadline_expired("nearest_valid_cell"):
                return None
            if _is_key_valid(preferred) and self.is_segment_valid(
                exact,
                _to_xy(preferred),
                footprint_radius=footprint_radius,
                step=edge_step,
                deadline=deadline,
            ):
                return preferred
            max_cells = max(3, int(np.ceil(0.6 / grid_res)))
            best_key: tuple[int, int] | None = None
            best_dist = float("inf")
            for radius in range(1, max_cells + 1):
                if _deadline_expired("nearest_valid_cell"):
                    return None
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        if max(abs(dx), abs(dy)) != radius:
                            continue
                        cand = (preferred[0] + dx, preferred[1] + dy)
                        if not (0 <= cand[0] < nx and 0 <= cand[1] < ny):
                            continue
                        if not _is_key_valid(cand):
                            continue
                        if not self.is_segment_valid(
                            exact,
                            _to_xy(cand),
                            footprint_radius=footprint_radius,
                            step=edge_step,
                            deadline=deadline,
                        ):
                            continue
                        dist = float(np.linalg.norm(_to_xy(cand) - exact))
                        if dist < best_dist:
                            best_key = cand
                            best_dist = dist
                if best_key is not None:
                    return best_key
            return None

        start_key = _nearest_valid_key(_to_key(start), start)
        goal_key = _nearest_valid_key(_to_key(goal), goal)
        if start_key is None or goal_key is None:
            self._last_path_metrics.setdefault(
                "failure_reason", "no_valid_start_or_goal_cell"
            )
            return None

        def _edge_min_clearance(
            src: tuple[int, int],
            dst: tuple[int, int],
        ) -> float:
            if not clearance_enabled:
                return float("inf")
            src_xy = _to_xy(src)
            dst_xy = _to_xy(dst)
            dist = float(np.linalg.norm(dst_xy - src_xy))
            sample_step = max(
                float(
                    clearance_sample_step
                    if clearance_sample_step is not None
                    else grid_res
                ),
                1e-4,
            )
            n_steps = max(1, int(np.ceil(dist / sample_step)))
            min_clearance = float("inf")
            for alpha in np.linspace(0.0, 1.0, n_steps + 1):
                point = (1.0 - float(alpha)) * src_xy + float(alpha) * dst_xy
                min_clearance = min(min_clearance, _clearance_for_xy(point))
            return float(min_clearance)

        def _edge_valid(
            src: tuple[int, int],
            dst: tuple[int, int],
        ) -> bool:
            edge_key = (src, dst)
            cached = edge_cache.get(edge_key)
            if cached is not None:
                return cached
            valid = self.is_segment_valid(
                _to_xy(src),
                _to_xy(dst),
                footprint_radius=footprint_radius,
                step=edge_step,
                deadline=deadline,
            )
            if valid and clearance_hard > 0.0:
                valid = _edge_min_clearance(src, dst) >= clearance_hard
            edge_cache[edge_key] = valid
            edge_cache[(dst, src)] = valid
            return valid

        def _edge_cost(
            src: tuple[int, int],
            dst: tuple[int, int],
            base_cost: float,
        ) -> float:
            cost = float(base_cost)
            if clearance_weight <= 0.0:
                return cost
            min_clearance = _edge_min_clearance(src, dst)
            if not np.isfinite(min_clearance):
                return cost
            deficit = max(0.0, clearance_pref - min_clearance)
            if deficit <= 0.0:
                return cost
            normalized = deficit / clearance_pref
            return cost + clearance_weight * cost * normalized * normalized

        neighbors = [
            (+1, 0, 1.0),
            (-1, 0, 1.0),
            (0, +1, 1.0),
            (0, -1, 1.0),
            (+1, +1, np.sqrt(2.0)),
            (+1, -1, np.sqrt(2.0)),
            (-1, +1, np.sqrt(2.0)),
            (-1, -1, np.sqrt(2.0)),
        ]

        def _heuristic(key: tuple[int, int]) -> float:
            return float(np.linalg.norm(_to_xy(key) - _to_xy(goal_key)))

        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        heappush(open_heap, (_heuristic(start_key), 0.0, start_key))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score = {start_key: 0.0}
        expansions = 0

        while open_heap and expansions < int(max_expansions):
            if _deadline_expired("astar"):
                self._last_path_metrics["expansions"] = int(expansions)
                return None
            _f_score, cur_g, current = heappop(open_heap)
            if cur_g > g_score.get(current, float("inf")) + 1e-9:
                continue
            expansions += 1
            if current == goal_key:
                keys = [current]
                while keys[-1] in came_from:
                    keys.append(came_from[keys[-1]])
                keys.reverse()
                path = self._grid_keys_to_exact_path(
                    keys,
                    start=start,
                    goal=goal,
                    to_xy=_to_xy,
                )
                if shortcut:
                    min_clearance_fn = None
                    shortcut_min_clearance = 0.0
                    if clearance_enabled:
                        shortcut_min_clearance = max(
                            clearance_hard,
                            0.5 * clearance_pref,
                        )

                        def min_clearance_fn(
                            a: np.ndarray,
                            b: np.ndarray,
                        ) -> float:
                            return _edge_min_clearance(
                                _to_key(np.asarray(a, dtype=float)[:2]),
                                _to_key(np.asarray(b, dtype=float)[:2]),
                            )

                    path = self._shortcut_path_xy(
                        path,
                        footprint_radius=footprint_radius,
                        edge_step=edge_step,
                        shortcut_max_dist=shortcut_max_dist,
                        min_clearance_fn=min_clearance_fn,
                        min_clearance=shortcut_min_clearance,
                        deadline=deadline,
                    )
                if _deadline_expired("shortcut"):
                    self._last_path_metrics["expansions"] = int(expansions)
                    return None
                if not self._path_edges_valid(
                    path,
                    footprint_radius=footprint_radius,
                    edge_step=edge_step,
                    deadline=deadline,
                ):
                    if _deadline_expired("final_path_validation"):
                        self._last_path_metrics["expansions"] = int(expansions)
                        return None
                    self._last_path_metrics["failure_reason"] = (
                        "shortcut_invalidated_path"
                    )
                    return None
                self._last_path_metrics = self._path_metrics_xy(
                    path,
                    planner=(
                        "navmesh_astar_clearance"
                        if clearance_enabled
                        else "navmesh_astar"
                    ),
                    grid_resolution=grid_res,
                    expansions=expansions,
                    min_clearance_fn=(
                        _clearance_for_xy if clearance_enabled else None
                    ),
                    clearance_cost_weight=clearance_weight,
                    clearance_preferred=clearance_pref,
                    clearance_hard_min=clearance_hard,
                    path_cost=cur_g,
                )
                return path

            for dx, dy, cost_scale in neighbors:
                nxt = (current[0] + dx, current[1] + dy)
                if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny):
                    continue
                if not _is_key_valid(nxt):
                    continue
                if not _edge_valid(current, nxt):
                    continue
                base_cost = float(cost_scale) * grid_res
                tentative = cur_g + _edge_cost(current, nxt, base_cost)
                if tentative + 1e-9 >= g_score.get(nxt, float("inf")):
                    continue
                came_from[nxt] = current
                g_score[nxt] = tentative
                heappush(open_heap, (tentative + _heuristic(nxt), tentative, nxt))

        self._last_path_metrics["failure_reason"] = "astar_exhausted"
        self._last_path_metrics["expansions"] = int(expansions)
        return None

    def _footprint_offsets_for_radius(
        self,
        footprint_radius: float | None,
    ) -> np.ndarray:
        if (
            footprint_radius is None
            or float(footprint_radius) == self.footprint_radius
        ):
            return self._footprint_offsets_xy
        return self._build_circular_footprint_offsets_xy(
            float(footprint_radius),
            self.footprint_n_samples,
        )

    @staticmethod
    def _grid_keys_to_exact_path(
        keys: Sequence[tuple[int, int]],
        *,
        start: np.ndarray,
        goal: np.ndarray,
        to_xy,
    ) -> list[np.ndarray]:
        path: list[np.ndarray] = [np.asarray(start, dtype=float)]
        for key in keys:
            point = np.asarray(to_xy(key), dtype=float)
            if float(np.linalg.norm(point - path[-1])) > 1e-6:
                path.append(point)
        if float(np.linalg.norm(np.asarray(goal, dtype=float) - path[-1])) > 1e-6:
            path.append(np.asarray(goal, dtype=float))
        return path

    @staticmethod
    def _points_aabb_signed_distances_xy(points, minima, maxima):
        """Vectorize the scalar distance formula without changing its geometry."""
        outside = np.maximum(np.maximum(minima - points, points - maxima), 0.0)
        distances = np.linalg.norm(outside, axis=-1)
        inside = np.min(np.minimum(points - minima, maxima - points), axis=-1)
        return np.where(distances > 0.0, distances, -inside)

    @staticmethod
    def _point_aabb_signed_distance_xy(
        point_xy: np.ndarray,
        min_xy: np.ndarray,
        max_xy: np.ndarray,
    ) -> float:
        point = np.asarray(point_xy, dtype=float)[:2]
        bmin = np.asarray(min_xy, dtype=float)[:2]
        bmax = np.asarray(max_xy, dtype=float)[:2]
        if point.shape == bmin.shape == bmax.shape == (2,):
            px, py = float(point[0]), float(point[1])
            lx, ly = float(bmin[0]), float(bmin[1])
            hx, hy = float(bmax[0]), float(bmax[1])
            if all(map(math.isfinite, (px, py, lx, ly, hx, hy))):
                # Avoid temporary NumPy vectors for this two-dimensional hot
                # path. Keep the original reduction for nonfinite inputs and
                # broadcast shapes, preserving their existing semantics.
                dx = max(lx - px, px - hx, 0.0)
                dy = max(ly - py, py - hy, 0.0)
                outside_dist = math.sqrt(dx * dx + dy * dy)
                if outside_dist > 0.0:
                    return outside_dist
                return -min(px - lx, hx - px, py - ly, hy - py)
        outside = np.maximum(np.maximum(bmin - point, point - bmax), 0.0)
        outside_dist = float(np.linalg.norm(outside))
        if outside_dist > 0.0:
            return outside_dist
        inside_margin = float(np.min(np.minimum(point - bmin, bmax - point)))
        return -inside_margin

    def _shortcut_path_xy(
        self,
        path: Sequence[np.ndarray],
        *,
        footprint_radius: float | None,
        edge_step: float,
        shortcut_max_dist: float,
        min_clearance_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        min_clearance: float = 0.0,
        deadline: float | None = None,
    ) -> list[np.ndarray]:
        if len(path) <= 2:
            return [np.asarray(point, dtype=float) for point in path]
        max_dist = max(float(shortcut_max_dist), 1e-6)
        shortcut_path: list[np.ndarray] = [np.asarray(path[0], dtype=float)]
        anchor_idx = 0
        while anchor_idx < len(path) - 1:
            if deadline is not None and time.monotonic() >= float(deadline):
                return shortcut_path
            next_idx = anchor_idx + 1
            for cand_idx in range(len(path) - 1, anchor_idx, -1):
                if (
                    float(
                        np.linalg.norm(
                            np.asarray(path[cand_idx], dtype=float)
                            - np.asarray(path[anchor_idx], dtype=float)
                        )
                    )
                    > max_dist
                ):
                    continue
                if self.is_segment_valid(
                    path[anchor_idx],
                    path[cand_idx],
                    footprint_radius=footprint_radius,
                    step=edge_step,
                    deadline=deadline,
                ) and (
                    min_clearance_fn is None
                    or float(
                        min_clearance_fn(
                            np.asarray(path[anchor_idx], dtype=float),
                            np.asarray(path[cand_idx], dtype=float),
                        )
                    )
                    >= float(min_clearance)
                ):
                    next_idx = cand_idx
                    break
            shortcut_path.append(np.asarray(path[next_idx], dtype=float))
            anchor_idx = next_idx
        return shortcut_path

    def _path_edges_valid(
        self,
        path: Sequence[np.ndarray],
        *,
        footprint_radius: float | None,
        edge_step: float,
        deadline: float | None = None,
    ) -> bool:
        for idx in range(len(path) - 1):
            if deadline is not None and time.monotonic() >= float(deadline):
                return False
            if not self.is_segment_valid(
                path[idx],
                path[idx + 1],
                footprint_radius=footprint_radius,
                step=edge_step,
                deadline=deadline,
            ):
                return False
        return True

    @staticmethod
    def _path_metrics_xy(
        path: Sequence[np.ndarray],
        *,
        planner: str,
        grid_resolution: float | None,
        expansions: int,
        min_clearance_fn: Callable[[np.ndarray], float] | None,
        clearance_cost_weight: float,
        clearance_preferred: float,
        clearance_hard_min: float,
        path_cost: float,
    ) -> dict[str, Any]:
        points = [np.asarray(point, dtype=float)[:2] for point in path]
        path_len = 0.0
        clearances: list[float] = []
        for idx in range(len(points) - 1):
            src = points[idx]
            dst = points[idx + 1]
            seg_len = float(np.linalg.norm(dst - src))
            path_len += seg_len
            if min_clearance_fn is None:
                continue
            n_steps = max(1, int(np.ceil(seg_len / 0.1)))
            for alpha in np.linspace(0.0, 1.0, n_steps + 1):
                sample = (1.0 - float(alpha)) * src + float(alpha) * dst
                value = float(min_clearance_fn(sample))
                if np.isfinite(value):
                    clearances.append(value)

        metrics: dict[str, Any] = {
            "planner": planner,
            "success": True,
            "path_length": float(path_len),
            "path_cost": float(path_cost),
            "waypoints": int(len(points)),
            "expansions": int(expansions),
            "grid_resolution": (
                float(grid_resolution) if grid_resolution is not None else None
            ),
            "clearance_cost_weight": float(clearance_cost_weight),
            "clearance_preferred": float(clearance_preferred),
            "clearance_hard_min": float(clearance_hard_min),
        }
        if clearances:
            clearance_array = np.asarray(clearances, dtype=float)
            metrics["min_clearance"] = float(np.min(clearance_array))
            metrics["mean_clearance"] = float(np.mean(clearance_array))
        else:
            metrics["min_clearance"] = None
            metrics["mean_clearance"] = None
        return metrics


__all__ = ["MomanipNavmeshSampler"]
