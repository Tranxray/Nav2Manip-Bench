"""Spatially balanced proposals; feasibility never determines proposal weights."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon, box


class SpatialPlatformRegions:
    """Clip navmesh triangles to a fixed grid and visit cells in shuffled rounds.

    Store geometry and proposal counts only. Accepted coordinates and success
    rates do not feed back into sampling, and no cell is permanently excluded.
    """

    def __init__(self, triangles_xy, cell_size=2.0):
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be positive and finite")
        self.cell_size = float(cell_size)
        pieces = {}
        for triangle in np.asarray(triangles_xy, dtype=float):
            polygon = Polygon(triangle)
            if polygon.area <= 1e-10:
                continue
            lo = np.floor(np.min(triangle, axis=0) / cell_size).astype(int)
            hi = np.floor(np.max(triangle, axis=0) / cell_size).astype(int)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    clipped = polygon.intersection(box(i*cell_size, j*cell_size,
                                                       (i+1)*cell_size, (j+1)*cell_size))
                    if clipped.area <= 1e-10:
                        continue
                    vertices = np.asarray(clipped.exterior.coords)[:-1]
                    for k in range(1, len(vertices)-1):
                        t = vertices[[0, k, k+1]]
                        area = abs(float(np.linalg.det(np.stack([t[1]-t[0], t[2]-t[0]])))) / 2
                        if area > 1e-10:
                            pieces.setdefault((i, j), []).append((t, area))
        if not pieces:
            raise ValueError("No positive-area navmesh cells")
        self.cells = sorted(pieces)
        self.triangles = [np.asarray([t for t, _ in pieces[c]]) for c in self.cells]
        self.weights = [np.asarray([a for _, a in pieces[c]]) for c in self.cells]
        self.proposed = np.zeros(len(self.cells), dtype=int)
        self._round = []

    def sample(self, rng):
        if not self._round:
            self._round = list(rng.permutation(len(self.cells)))
        index = int(self._round.pop())
        return self.sample_in_cell(rng, index)

    def sample_in_cell(self, rng, index):
        """Draw a fresh point within a cell, without any acceptance feedback."""
        weights = self.weights[index]
        t = self.triangles[index][int(rng.choice(len(weights), p=weights/weights.sum()))]
        u, v = rng.random(2)
        u = np.sqrt(u)
        xy = (1-u)*t[0] + u*(1-v)*t[1] + u*v*t[2]
        self.proposed[index] += 1
        return xy, self.cells[index]

    @classmethod
    def for_platform_centers(cls, triangles_xy, obstacles, clearance, min_half_extent):
        """Exclude centers impossible for every candidate, at every yaw.

        Every candidate rectangle contains a disk of this minimum radius.
        Dilate the runtime's clearance-expanded obstacle boxes by that disk.
        Shapely's inscribed buffer approximation only under-excludes centers;
        exact rectangle, support and access checks still follow. Do not erode
        the floor by the platform's circumscribed disk: long tables can fit
        narrow spaces where that disk cannot.
        """
        from shapely import constrained_delaunay_triangles
        from shapely.ops import unary_union
        if not np.isfinite(min_half_extent) or min_half_extent <= 0:
            raise ValueError("min_half_extent must be positive and finite")
        floor = unary_union([Polygon(t) for t in triangles_xy])
        blocked = [box(*(np.asarray(lo[:2])-clearance),
                       *(np.asarray(hi[:2])+clearance)).buffer(min_half_extent)
                   for lo, hi in obstacles]
        feasible = floor.difference(unary_union(blocked)) if blocked else floor
        if feasible.is_empty:
            raise ValueError("No candidate platform center clears scene obstacles")
        triangles = [np.asarray(t.exterior.coords)[:3]
                     for t in constrained_delaunay_triangles(feasible).geoms]
        return cls(triangles)

    @classmethod
    def for_footprint(cls, triangles_xy, radius, cell_size=2.0, *,
                      obstacle_aabbs=(), obstacle_obbs=(), clearance=0.0):
        """Remove geometrically impossible centers before balancing proposals.

        This is a proposal prefilter, not a replacement for runtime footprint
        and collision checks. Buffering preserves holes and separate rooms.
        """
        from shapely import constrained_delaunay_triangles
        from shapely.ops import unary_union
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and nonnegative")
        floor = unary_union([Polygon(t) for t in triangles_xy])
        feasible = floor.buffer(-float(radius))
        # Match MomanipNavmeshSampler's rectangular obstacle expansion,
        # including its clearance. Scene furniture is not encoded in every
        # navmesh, so floor erosion alone does not establish a valid center.
        margin = float(radius) + float(clearance)
        blocked = [box(*(np.asarray(lo)-margin), *(np.asarray(hi)+margin))
                   for lo, hi in obstacle_aabbs]
        for center, axes, half in obstacle_obbs:
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (np.asarray(half)+margin)
            blocked.append(Polygon(corners @ np.asarray(axes).T + center))
        if blocked:
            feasible = feasible.difference(unary_union(blocked))
        if feasible.is_empty:
            raise ValueError("No platform footprint fits the navmesh")
        triangles = [np.asarray(t.exterior.coords)[:3]
                     for t in constrained_delaunay_triangles(feasible).geoms]
        return cls(triangles, cell_size)


def clear_rectangle_candidates(center, axes, half_extents, obstacles, clearance):
    """Vectorized rectangle/AABB rejection; full runtime checks still follow."""
    half = np.asarray(half_extents, dtype=float)
    if not obstacles:
        return np.arange(len(half))
    lo = np.asarray([o[0][:2] for o in obstacles]) - clearance
    hi = np.asarray([o[1][:2] for o in obstacles]) + clearance
    obstacle_half = (hi-lo)/2
    delta = (hi+lo)/2 - center
    world_half = half @ np.abs(axes).T
    local_delta = delta @ axes
    local_obstacle_half = obstacle_half @ np.abs(axes)
    world_overlap = np.all(abs(delta)[None, :, :] <=
                           world_half[:, None, :] + obstacle_half[None, :, :], axis=-1)
    local_overlap = np.all(abs(local_delta)[None, :, :] <=
                           half[:, None, :] + local_obstacle_half[None, :, :], axis=-1)
    return np.flatnonzero(~np.any(world_overlap & local_overlap, axis=1))


def sample_platform_and_pose_by_region(task, candidates):
    """Choose open-layout regions before assets, with no success-history weights.

    Candidates already passed the task's object-count/support prefilter. The
    usual random-asset wall attempt is preserved. Open proposals try shuffled
    compatible assets within each region, retaining all runtime safety gates.
    """
    from .base_pick_task import _yaw_to_quat_xyzw
    if task.config.platform_open_spawn_region_balanced_proposals:
        raise ValueError("Select either region-only or region/asset sampling")
    if any(s.dimensions is None or not np.isfinite(s.dimensions).all()
           or min(s.dimensions[:2]) <= 0 for s in candidates):
        raise ValueError("Region asset sampling requires finite positive platform dimensions")
    rng, nav = task._rng, task._navmesh_sampler
    task._active_platform_spawn_mode = "open_random"
    task._active_platform_access_dir_xy = None
    task._active_platform_access_axis = None
    task._active_platform_access_sign = 1.0
    active = candidates[int(rng.integers(len(candidates)))]
    task._active_platform_spec = active
    if (task.config.platform_wall_spawn_enabled and active.dimensions is not None
            and rng.random() < np.clip(task.config.platform_wall_spawn_prob, 0., 1.)):
        pose = task._sample_active_platform_wall_pose(active)
        if pose is not None:
            return active, pose
    half = np.asarray([s.dimensions[:2] for s in candidates], dtype=float)/2
    obstacles = task._scene_obstacle_aabbs_xyz
    clearance = float(task.config.platform_scene_obstacle_clearance)
    minimum_radius = float(half.min())
    # Cleanup can change obstacle bounds without changing the floor/nav object.
    geometry_key = (clearance, minimum_radius,
                    tuple(tuple(np.r_[lo, hi]) for lo, hi in obstacles))
    cache = getattr(task, '_region_asset_center_cache', None)
    if cache is None or cache[0] is not nav or cache[1] != geometry_key:
        try:
            regions = SpatialPlatformRegions.for_platform_centers(
                nav._triangles_xy, obstacles, clearance, minimum_radius)
        except ValueError as error:
            task._active_platform_spawn_mode = 'offstage_fallback'
            raise RuntimeError('spatial_platform_sampling_exhausted') from error
        cache = (nav, geometry_key, regions)
        task._region_asset_center_cache = cache
    regions = cache[2]
    diagnostics = dict(region_count=len(regions.cells), proposals=[], full_checks=0)
    task.task_info['platform_region_asset_proposals'] = diagnostics
    order = []
    checks_by_cell = np.zeros(len(regions.cells), dtype=int)
    for attempt in range(64):
        if diagnostics['full_checks'] >= 64:
            break
        # Visit every region before drawing another point from one region.
        # Consecutive draws in narrow regions can otherwise exhaust the cheap
        # proposal budget before most of the scene is considered.
        if not order:
            order = list(rng.permutation(len(regions.cells)))
        cell_index = int(order.pop())
        if checks_by_cell[cell_index] >= 8:
            continue
        xy, cell = regions.sample_in_cell(rng, cell_index)
        yaw = float(rng.uniform(-np.pi, np.pi))
        c, s = np.cos(yaw), np.sin(yaw)
        axes = np.array([[c, -s], [s, c]])
        clear = clear_rectangle_candidates(xy, axes, half,
            task._scene_obstacle_aabbs_xyz, task.config.platform_scene_obstacle_clearance)
        row = dict(cell=list(cell), region_visit=attempt, center_xy=xy.tolist(),
                   compatible_assets=len(clear), full_checks=0)
        diagnostics['proposals'].append(row)
        # Bound costly support/access checks without caching accepted positions.
        for index in rng.permutation(clear)[:8]:
            if checks_by_cell[cell_index] >= 8 or diagnostics['full_checks'] >= 64:
                break
            spec = candidates[int(index)]
            task._active_platform_spec = spec
            radius = 0.0 if task.config.platform_open_spawn_center_proposals else max(
                task.config.platform_spawn_footprint_radius, float(np.linalg.norm(half[index]))+.15)
            offsets = nav._build_circular_footprint_offsets_xy(radius, nav.footprint_n_samples)
            if not nav._is_position_valid(xy, offsets):
                continue
            center_local = np.asarray(spec.geometry_center if spec.geometry_center is not None
                                      else [0., 0., 0.], dtype=float)
            pose = np.r_[xy - axes @ center_local[:2], task.config.platform_spawn_z,
                         _yaw_to_quat_xyzw(yaw)]
            diagnostics['full_checks'] += 1
            checks_by_cell[cell_index] += 1
            row['full_checks'] += 1
            if not task._platform_pose_scene_collision_free(spec, pose):
                continue
            if not task._platform_open_pose_has_operational_clearance(spec, pose):
                continue
            task._active_platform_spawn_mode = "open_random"
            task._active_platform_access_dir_xy = None
            task._active_platform_access_axis = None
            task._active_platform_access_sign = 1.0
            diagnostics.update(accepted_cell=list(cell), platform_id=spec.platform_id,
                               pose_7d=pose.tolist())
            return spec, pose.tolist()
    task._active_platform_spawn_mode = 'offstage_fallback'
    raise RuntimeError('spatial_platform_sampling_exhausted')


def start_witnesses(task, spec, pose):
    """Cheap joint platform/robot proposals, still subject to full reset checks."""
    from .platform_support_contour import support_contour
    body = task._platform_obb_from_pose(spec, pose)
    support = task._platform_support_obb_from_pose(spec, pose)
    if body is None or support is None:
        return []
    center, axes, half = support
    # Coarse proposals have no selected object yet. Its vertical clearance is
    # checked during placement, rather than assuming 50 cm of empty headroom.
    contour = support_contour(spec, clearance_height=0.0)
    inner = contour.buffer(-max(.10, float(task.config.furniture_surface_margin)))
    if inner.is_empty:
        return []
    # Independent random perimeter points, including curved and long edges.
    boundary = inner.boundary
    phase = task._rng.random()
    witnesses = []
    radius = float(task.config.furniture_footprint_radius)
    offsets = task._navmesh_sampler._build_circular_footprint_offsets_xy(
        radius, task._navmesh_sampler.footprint_n_samples)
    body_center, body_axes, body_half = body
    padding = float(task.config.platform_nav_obstacle_padding)
    for fraction in (phase + np.arange(16)/16) % 1:
        p = boundary.interpolate(float(fraction)*boundary.length)
        target = center + axes @ np.asarray(p.coords[0])
        for _ in range(3):
            angle = task._rng.uniform(-np.pi, np.pi)
            distance = np.sqrt(task._rng.uniform(task.config.furniture_robot_dist_min**2,
                                                 task.config.furniture_robot_dist_max**2))
            if distance > task.config.max_target_reachable_radius:
                continue
            robot = target + distance * np.array([np.cos(angle), np.sin(angle)])
            local = (robot-body_center) @ body_axes
            if np.linalg.norm(np.maximum(abs(local)-body_half-padding, 0)) < radius:
                continue
            if not task._navmesh_sampler._is_position_valid(robot, offsets):
                continue
            witnesses.append((robot.tolist(), target.tolist()))
    return witnesses


def sample_start_witness(task):
    if (not task.config.spatial_platform_sampling_enabled
            or task._active_platform_spawn_mode != "open_random"):
        return None
    from .base_pick_task import _CHASSIS_Z, _yaw_to_quat_xyzw
    task._activate_open_seat_front_access_if_available()
    # Seat front-access has additional directional constraints; preserve its
    # inherited sampler instead of using generic all-side proposals.
    if task._active_platform_spec.seat_only:
        return None
    witnesses = list(getattr(task, "_spatial_start_witnesses", []))
    task._rng.shuffle(witnesses)
    radius = float(task.config.furniture_footprint_radius)
    offsets = task._navmesh_sampler._build_circular_footprint_offsets_xy(
        radius, task._navmesh_sampler.footprint_n_samples)
    for robot_xy, target_xy in witnesses:
        # Recheck after the target platform and context platforms became
        # navigation obstacles. A pre-placement witness is never a waiver.
        robot_xy, target_xy = np.asarray(robot_xy), np.asarray(target_xy)
        if not task._navmesh_sampler._is_position_valid(robot_xy, offsets):
            continue
        mode = task._active_platform_spec.prim_path
        z = task._furniture_sampler.get_surface_top_z(mode)
        yaw = float(np.arctan2(*(target_xy-robot_xy)[::-1]))
        sample = (np.r_[robot_xy, _CHASSIS_Z, _yaw_to_quat_xyzw(yaw)], yaw,
                  [float(target_xy[0]), float(target_xy[1]), float(z)], mode)
        return task._clamp_target_support_to_active_platform_rect(sample, context="spatial_joint")
    raise RuntimeError("spatial_platform_no_valid_start_after_context")
