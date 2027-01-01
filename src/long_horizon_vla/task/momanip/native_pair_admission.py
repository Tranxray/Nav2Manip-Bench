"""Constructive two-object admission inside one concrete cleanup world.

This is a bounded geometric search, not a grasp/physics certificate. Rejection
means no witness was found, never proof that the surface is physically unusable.
It does not consume task RNG. A witness may seed a fallback layout, but must
pass the online geometry, shared-start, stand, route and physics checks.
"""
from copy import deepcopy

import numpy as np
import shapely
from shapely.geometry import Point


def reviewed_points(region, limit=256):
    if region.is_empty:
        return np.empty((0, 2))
    parts = [p for p in shapely.get_parts(region) if p.area > 1e-10]
    points = []
    for p in sorted(parts, key=lambda p: -p.area):
        center = np.asarray(p.representative_point().coords[0])
        points.append(center)
        ring = np.asarray(p.exterior.coords[:-1])
        # Pull extrema into the region where possible, preserving tiny islands.
        for v in ring[::max(1, len(ring)//24)]:
            q = v*.999+center*.001
            if p.covers(Point(q)):
                points.append(q)
    x0, y0, x1, y1 = region.bounds
    axis = max(2, int(np.sqrt(limit)))
    xx, yy = np.meshgrid(np.linspace(x0, x1, axis), np.linspace(y0, y1, axis))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    points.extend(grid[shapely.covers(region, shapely.points(grid))])
    points = np.unique(np.asarray(points).reshape(-1, 2), axis=0)
    if len(points) > limit:
        points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
    return points


def find_pair_witness(support, reviewed, poses, pair_constraints, *, margin=0., point_limit=256,
                      footprint_filter=None, refine_origin_candidates=False, origin_order=None):
    """Poses carry actual/metadata enclosing XY bounds relative to body origin.

    Every returned body origin has its pivot in the reviewed region, its full
    footprint on the support (including holes), and the shared pair spacing.
    Poses are a lazy iterable, so ordinary surfaces stop after the first pair.
    """
    pivots = reviewed_points(reviewed, point_limit)
    usable = support.buffer(-margin) if margin else support
    checked = 0
    previous = []
    diagnostics = dict(poses_considered=0, proposed_positions=0,
        support_valid_positions=0, obstacle_valid_positions=0,
        compatible_pose_pairs=0, incompatible_group_pairs=0,
        constraint_rejected_pairs=0, spacing_bound_rejected_pairs=0,
        distance_valid_pairs=0, footprint_clearance_rejections=0)
    for pose in poses:
        diagnostics['poses_considered'] += 1
        origins = pivots-np.asarray(pose['pivot_xy'])
        lo, hi = np.asarray(pose['lower']), np.asarray(pose['upper'])
        if refine_origin_candidates:
            from shapely.affinity import translate
            from long_horizon_vla.app.task.momanip.native_asset_placement import erode_by_footprint
            # A grid in the generic reference region can miss the thin set
            # where this particular asset actually fits. Construct that set
            # from the raw support, eroding only the support, never the already
            # reviewed pivot region. Retain original proposals first.
            feasible = erode_by_footprint(support, shapely.box(*lo, *hi), margin)
            feasible = feasible.intersection(translate(reviewed, *(-np.asarray(pose['pivot_xy']))))
            extra = reviewed_points(feasible, point_limit)
            if len(extra):
                origins = np.concatenate((origins, extra))
        footprints = shapely.box(origins[:, 0]+lo[0], origins[:, 1]+lo[1],
                                 origins[:, 0]+hi[0], origins[:, 1]+hi[1])
        valid = shapely.covers(usable, footprints)
        diagnostics['proposed_positions'] += len(valid)
        diagnostics['support_valid_positions'] += int(valid.sum())
        if footprint_filter is not None and valid.any():
            valid &= footprint_filter(pose, footprints)
        diagnostics['obstacle_valid_positions'] += int(valid.sum())
        origins = origins[valid]
        checked += len(valid)
        if not len(origins):
            continue
        if origin_order is not None:
            ordered = np.asarray(origin_order(pose, origins.copy()), dtype=float)
            # Preferences cannot insert unchecked placements or drop points.
            if (ordered.shape != origins.shape or
                    sorted(map(tuple, ordered)) != sorted(map(tuple, origins))):
                raise ValueError('origin_order must only permute admitted origins')
            origins = ordered
        # These arrays are immutable during pair search. Reuse their exact
        # extrema instead of reducing every sampled origin for every pair.
        origin_min, origin_max = origins.min(axis=0), origins.max(axis=0)
        for other, other_origins, other_min, other_max in previous:
            if other['group'] == pose['group'] or other['object_id'] == pose['object_id']:
                diagnostics['incompatible_group_pairs'] += 1
                continue
            diagnostics['compatible_pose_pairs'] += 1
            constraints = pair_constraints(other['radius'], pose['radius'])
            if constraints is None:
                diagnostics['constraint_rejected_pairs'] += 1
                continue
            clearance, minimum, maximum = constraints
            required = max(minimum, other['radius']+pose['radius']+clearance)
            span = np.maximum(np.abs(other_max-origin_min),
                              np.abs(origin_max-other_min))
            separation_upper = float(np.linalg.norm(span))
            gap = required-separation_upper
            # This is an optimistic bound over sampled origins, not a proof
            # about every point of the continuous reviewed region.
            if gap < diagnostics.get('best_sampled_spacing_gap_m', float('inf')):
                diagnostics.update(best_sampled_spacing_gap_m=float(gap),
                    best_sampled_spacing_pair=[other['object_id'], pose['object_id']],
                    best_sampled_spacing_required_m=float(required),
                    best_sampled_separation_upper_m=separation_upper)
            if separation_upper < required-1e-9:
                diagnostics['spacing_bound_rejected_pairs'] += 1
                continue
            distances = np.linalg.norm(other_origins[:, None]-origins[None, :], axis=2)
            ok = distances >= required-1e-9
            if maximum > 0:
                ok &= distances <= maximum+1e-9
            candidates = np.argwhere(ok)
            diagnostics['distance_valid_pairs'] += len(candidates)
            for i, j in candidates:
                # The explicit footprint gate also protects callers whose
                # radius convention does not enclose an offset body frame.
                a, b = other_origins[i], origins[j]
                ar = shapely.box(*(a+other['lower']), *(a+other['upper']))
                br = shapely.box(*(b+lo), *(b+hi))
                if ar.distance(br)+1e-9 < clearance:
                    diagnostics['footprint_clearance_rejections'] += 1
                    continue
                def record(p, origin):
                    return dict(object_id=p['object_id'], group=p['group'], yaw_rad=p['yaw_rad'],
                        origin_xy=origin.tolist(), pivot_xy=(origin+p['pivot_xy']).tolist(),
                        footprint_lower_xy=(origin+p['lower']).tolist(),
                        footprint_upper_xy=(origin+p['upper']).tolist())
                return dict(passed=True, reason='constructive_pair_witness', checked_positions=checked,
                    search_diagnostics=diagnostics,
                    objects=[record(other, a), record(pose, b)],
                    origin_distance_m=float(distances[i, j]), clearance_m=float(clearance),
                    minimum_distance_m=float(minimum), maximum_distance_m=float(maximum))
        previous.append((pose, origins, origin_min, origin_max))
    return dict(passed=False, reason='no_constructive_pair_witness', checked_positions=checked,
                search_diagnostics=diagnostics,
                searched_pose_count=len(previous), proof_of_impossibility=False)


def task_pair_poses(task, assets, eligible, *, pose_cache=None):
    """Yield unchanged poses lazily; an optional cache belongs to one fixed catalog.

    The cleanup controller owns the cache alongside its per-support admission
    cache. Only compact pose bounds are retained, never rotated mesh arrays.
    Callers must discard both caches if the task specs or runtime assets change.
    """
    from .momanip_clutter_layout import object_footprint_offsets
    # Prefer small footprints but retain the entire eligible catalog and all
    # confusion groups; admission must not silently substitute a smaller pool.
    for i in sorted(eligible, key=lambda i: (task._object_planar_radius(task._object_specs[i]), i)):
        spec = task._object_specs[i]
        geometry = assets[spec.object_id].geometry
        for yaw_index, yaw in enumerate(np.arange(8)*np.pi/4):
            key = (i, yaw_index)
            if pose_cache is not None and key in pose_cache:
                yield deepcopy(pose_cache[key])
                continue
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s], [s, c]])
            vertices = geometry.vertices[:, :2]@rotation.T
            quaternion = [0., 0., np.sin(yaw/2), np.cos(yaw/2)]
            lower, upper, radius = object_footprint_offsets(spec, quaternion, np.eye(2))
            lower = np.minimum(lower, vertices.min(axis=0))
            upper = np.maximum(upper, vertices.max(axis=0))
            pose = dict(object_id=spec.object_id, group=spec.instruction_taxonomy.confusion_group,
                yaw_rad=float(yaw), pivot_xy=geometry.pivot[:2]@rotation.T,
                height_m=float(max(geometry.dimensions[2], spec.dimensions[2] if spec.dimensions else 0.)),
                lower=lower, upper=upper, radius=max(radius, float(np.linalg.norm(vertices, axis=1).max())))

            if pose_cache is not None:
                pose_cache[key] = deepcopy(pose)
            yield pose
