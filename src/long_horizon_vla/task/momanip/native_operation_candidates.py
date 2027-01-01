"""Prefer layouts with an unobstructed reviewed approach for every target.

This is proposal ordering only. A planar corridor is not an arm collision
certificate; all placement, stand, route and full manipulation checks remain.
"""
import numpy as np


def rank_operation_candidates(candidates, occupied, radius, approaches, *, padding):
    if not occupied or not candidates:
        return candidates, []
    old = [(np.asarray(p, dtype=float), float(r)) for p, r in occupied]
    def blocked_count(target, obstacles):
        ends = np.asarray(approaches(target), dtype=float).reshape(-1, 2)
        if not len(ends):
            return 0  # No reviewed direction: do not invent a hard exclusion.
        ends = np.unique(ends, axis=0)
        vectors = ends - target
        lengths2 = np.sum(vectors * vectors, axis=1)
        counts = np.zeros(len(ends), dtype=int)
        for point, size in obstacles:
            t = np.clip(np.sum((point-target)*vectors, axis=1) / np.maximum(lengths2, 1e-12), 0., 1.)
            distances = np.linalg.norm(point - (target + t[:, None]*vectors), axis=1)
            counts += distances < size + padding
        return float(np.mean(counts > 0))
    rows = []
    for i, candidate in enumerate(candidates):
        point = np.asarray(candidate, dtype=float)
        score = blocked_count(point, old)
        for j, (other, _) in enumerate(old):
            score += blocked_count(other, old[:j]+old[j+1:]+[(point, radius)])
        rows.append((score, i))
    order = sorted(rows)  # Stable ties preserve original spatial proposal order.
    return [candidates[i] for _, i in order], [score for score, _ in order]


def compile_reviewed_approaches(plan, center, axes):
    """Compile point_options geometry once; preserve its distance tolerance."""
    import shapely
    from shapely.geometry import shape, Point
    from long_horizon_vla.task.native_robot_support import ROBOT_SUPPORT_POLICY
    screen = plan['robot_screen']
    polygons = [shape(c['polygon']) for c in screen['coverage']]
    indices = np.asarray([c['witness_index'] for c in screen['coverage']], dtype=int)
    tolerance = ROBOT_SUPPORT_POLICY['witness_lookup_tolerance_m']
    center, axes = np.asarray(center), np.asarray(axes)
    cache = {}
    def query(local):
        key = tuple(np.asarray(local, dtype=float))
        if key not in cache:
            point = Point(center + axes @ np.asarray(local))
            distances = np.asarray(shapely.distance(polygons, point))
            witnesses = sorted(set(indices[distances <= tolerance]))
            cache[key] = [(np.asarray(screen['witnesses'][i]['stand_xy'])-center) @ axes
                          for i in witnesses if screen['witnesses'][i].get('stand_xy') is not None]
        return cache[key]
    return query
