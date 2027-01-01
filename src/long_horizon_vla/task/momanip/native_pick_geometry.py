"""Geometry provider for the shared Pick start/target sampler.

The preprocessing layer owns support regions and cleanup worlds.
This adapter never supplies an executable stand or path and never relocates
native furniture. Online access validation remains in the shared Pick task.
"""
import numpy as np

from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.native_placement_plans import point_options


class NativePickSurfaceSampler(FurnitureSurfaceSampler):
    def __init__(self, task):
        super().__init__([task._active_platform_spec.to_surface()])
        self.task = task
        spec = task._active_platform_spec
        center, axes, half = task._active_platform_obb
        self._oriented_rects[spec.prim_path] = (center, axes, half)
        self._surface_z[spec.prim_path] = spec.surface_z
        self._aabbs[spec.prim_path] = (
            np.r_[center-half, spec.surface_z], np.r_[center+half, spec.surface_z])
        self._approach_direction = None

    def bind_simulator(self, simulator):
        # Native USD instances have no independent rigid-body handle. Their
        # verified world-space support geometry is already bound above.
        pass

    def sample_surface_position(self, rng, prim_path, *, margin=0.):
        from shapely.geometry import shape
        import shapely
        task = self.task
        support_id = task._native_layout.target_support_id
        patch = task._native_runtime.sampler.patch_map[support_id]
        if prim_path != patch['instance_path']:
            raise ValueError('Native sample requested on another support')
        plan_id = task._native_selected_cleanup.trace[0]['placement_plan_id']
        plan = next(p for p in task._native_cleanup._support_plans(support_id)
                    if p['plan_id'] == plan_id)
        coverage_margin = getattr(getattr(task, "config", None), "native_placement_coverage_margin_m", 0.)
        key = (float(margin), float(coverage_margin))
        if not hasattr(self, '_regions'):
            self._regions = {}
        if key not in self._regions:
            region = shape(patch['support_polygon']).buffer(-max(0., margin))
            region = region.intersection(reviewed_pivot_region(
                plan, inward_margin=coverage_margin))
            triangles = list(shapely.get_parts(shapely.constrained_delaunay_triangles(region)))
            if not triangles:
                raise RuntimeError('native_shared_support_region_empty')
            vertices = np.asarray([list(t.exterior.coords)[:3] for t in triangles])
            cdf = np.cumsum([t.area for t in triangles])
            self._regions[key] = vertices, cdf / cdf[-1]
        vertices, cdf = self._regions[key]
        tri = vertices[min(int(np.searchsorted(cdf, rng.random())), len(vertices)-1)]
        u, v = rng.random(2)
        u = np.sqrt(u)
        xy = (1-u)*tri[0] + u*(1-v)*tri[1] + u*v*tri[2]
        options = point_options([plan], xy)
        directions = []
        for option in options:
            stand = option['witness'].get('stand_xy')
            if stand is None:
                continue
            direction = np.asarray(stand, dtype=float)-xy
            length = np.linalg.norm(direction)
            if length > 1e-8:
                direction /= length
                if not any(np.dot(direction, d) > np.cos(np.pi/12) for d in directions):
                    directions.append(direction)
        self._approach_direction = directions[int(rng.integers(len(directions)))] if directions else None
        # The shared sampler draws yaw and validates the full footprint later.
        return [float(xy[0]), float(xy[1]), float(patch['z'])]

    def get_front_dir_xy(self, prim_path):
        return self._approach_direction


def reviewed_pivot_region(plan, *, inward_margin=0.):
    """World-space placement-pivot region for one concrete cleanup world."""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    if not np.isfinite(inward_margin) or inward_margin < 0:
        raise ValueError('Coverage margin must be finite and nonnegative')
    region = unary_union([shape(r) for r in plan['reference_center_regions']]).intersection(
        unary_union([shape(c['polygon']) for c in plan['robot_screen']['coverage']]))
    # Inset the union, not individual witnesses: internal seams are not unsafe
    # boundaries. This is pivot settling allowance, not object-footprint erosion.
    return region.buffer(-inward_margin) if inward_margin else region


def reviewed_origin_candidates(contour, pivot_region_local, pivot_offset_local,
                               lower, upper, margin, direction, occupied, radius, clearance,
                               *, forbidden_origins=None):
    """Intersect support configuration space with reviewed *pivot* coordinates.

    The review boundary constrains a point, not an entire object footprint.
    Eroding the review polygon as if it were a tabletop would wrongly erase
    narrow but usable bands. Convert the pivot region to body origins first.
    """
    import shapely
    from shapely.affinity import translate
    from shapely.geometry import box, Point
    from long_horizon_vla.app.task.momanip.native_asset_placement import erode_by_footprint
    support_origins = erode_by_footprint(contour, box(*lower, *upper), margin)
    approved_origins = translate(pivot_region_local, *(-np.asarray(pivot_offset_local)))
    region = support_origins.intersection(approved_origins)
    # A disk is convex: if it strictly contains every polygon vertex, it
    # contains the entire candidate region, including disconnected parts.
    # Use the same strict spacing threshold as point acceptance. This proves
    # impossibility for this pose only; it never rejects the support globally.
    if occupied and not region.is_empty:
        vertices = shapely.get_coordinates(region)
        for center, other_radius in occupied:
            threshold = float(radius + other_radius + clearance) - 1e-9
            if len(vertices) and np.all(
                np.linalg.norm(vertices - np.asarray(center), axis=1) < threshold
            ):
                return []
    if forbidden_origins is not None and not forbidden_origins.is_empty:
        original = reviewed_origin_candidates(contour, pivot_region_local, pivot_offset_local,
            lower, upper, margin, direction, occupied, radius, clearance)
        # Preserve the order of existing clear proposals. Retain conservative
        # false positives at the end: only the exact runtime check rejects poses.
        clear, blocked = [], []
        for point in original:
            (blocked if forbidden_origins.covers(Point(point)) else clear).append(point)
        free = region.difference(forbidden_origins)
        if occupied:
            disks = [Point(c).buffer(
                max(0., float(radius + r + clearance)) / np.cos(np.pi / 128) + 1e-6,
                quad_segs=32) for c, r in occupied]
            free = free.difference(shapely.union_all(disks))
        extra = _sample_reviewed_origins(free, direction, occupied, radius, clearance)
        seen = {tuple(np.round(point, 8)) for point in original}
        return clear + [p for p in extra if tuple(np.round(p, 8)) not in seen] + blocked
    original = _sample_reviewed_origins(region, direction, occupied, radius, clearance)
    if not occupied:
        return original
    # Keep the existing shared placement preference. New free-space boundaries
    # supplement its candidates; subtracting first changes even the original
    # inset/rim samples and can move an already reachable second target.
    disks = [Point(c).buffer(
        max(0., float(radius + r + clearance)) / np.cos(np.pi / 128) + 1e-6,
        quad_segs=32,
    ) for c, r in occupied]
    remaining = region.difference(shapely.union_all(disks))
    extra = _sample_reviewed_origins(remaining, direction, occupied, radius, clearance)
    seen = {tuple(np.round(point, 8)) for point in original}
    return original + [point for point in extra
                       if tuple(np.round(point, 8)) not in seen]


def native_forbidden_origins(geometry, patch_id, footprint, height):
    """World-space body-origin proposals for the current retained scene.

    Uses the full rotated footprint, including an off-centre asset origin.
    The contact band conservatively retains coincident covers; exact placement
    validation remains authoritative and all old proposals remain available.
    Cache belongs to this geometry object so cleanup switches cannot reuse it.
    """
    import shapely
    from shapely.geometry import shape
    from long_horizon_vla.app.task.momanip.native_asset_placement import minkowski_obstacle
    key = patch_id, footprint.wkb, float(height)
    cache = getattr(geometry, '_pick_forbidden_origin_cache', None)
    if cache is None:
        cache = geometry._pick_forbidden_origin_cache = {}
    if key in cache:
        return cache[key]
    patch, config = geometry.patches[patch_id], geometry.config
    bounds = shape(patch['support_polygon']).buffer(config.obstacle_margin_m).bounds
    above, _ = geometry.index.projected(bounds, patch['z'] + config.surface_epsilon_m,
        patch['z'] + float(height) + config.overhead_margin_m)
    near, _ = geometry.index.excluding_instances({patch['instance_path']}).projected(
        bounds, patch['z'], patch['z'] + config.surface_epsilon_m)
    obstacles = shapely.union_all([above, near])
    forbidden = minkowski_obstacle(obstacles.buffer(config.obstacle_margin_m), footprint)
    if len(cache) >= 64:
        cache.clear()
    cache[key] = forbidden
    return forbidden


def _sample_reviewed_origins(region, direction, occupied, radius, clearance):
    import shapely
    from shapely.geometry import Point
    if region.is_empty:
        return []
    interiors = []
    for part in shapely.get_parts(region):
        if part.geom_type != 'Polygon':
            continue
        # Avoid placing exactly on a review boundary: millimetres of settling
        # can leave the cleanup coverage. Keep narrow components via an
        # adaptive inset, without relaxing the final settled coverage check.
        inset = min(.01, .25 * part.representative_point().distance(part.boundary))
        interiors.extend(shapely.get_parts(part.buffer(-max(1e-6, inset))))
    region = shapely.union_all(interiors)
    points = []
    for component in shapely.get_parts(region):
        if component.geom_type != 'Polygon':
            continue
        # Include internal review boundaries, not only the furniture rim.
        for ring in [component.exterior, *component.interiors]:
            points.extend(np.asarray(ring.interpolate(t).coords[0])
                          for t in np.linspace(0, ring.length,
                              max(24, int(np.ceil(ring.length / .035))), endpoint=False))
        points.append(np.asarray(component.representative_point().coords[0]))
        for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(component)):
            points.append(np.asarray(triangle.centroid.coords[0]))
    direction = np.asarray(direction, dtype=float)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    lateral = np.array([-direction[1], direction[0]])
    accepted, seen = [], set()
    for point in points:
        key = tuple(np.round(point, 8))
        if key in seen or not region.covers(Point(point)):
            continue
        seen.add(key)
        if any(np.linalg.norm(point-c) < radius+r+clearance-1e-9 for c, r in occupied):
            continue
        accepted.append(point)
    return sorted(accepted, key=lambda p: (-float(p @ direction), float(p @ lateral)))
