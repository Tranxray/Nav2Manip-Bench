"""Sample native starts on navigable area before expensive route validation."""
import time

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import triangulate, unary_union


def sample_native_start(sampler, center_xy, *, dist_min, dist_max,
                        excluded_disks=(), rng=None, footprint_radius=None,
                        max_attempts=None, angle_center=None, angle_half=None,
                        position_validator=None, deadline=None, diagnostics=None):
    """Preserve distance/footprint checks; treat furniture direction as preference.

    Spawn direction is not a grasp stand restriction. The caller still checks
    routes to every target and all original access constraints. Sample triangle
    interiors by area so long thin domains do not collapse to a fixed witness.
    """
    report = diagnostics if diagnostics is not None else {}
    report.update(strategy='navmesh_joint_distance_domain', candidates=0,
                  preferred_direction_skipped=0, collision_rejected=0)
    center = np.asarray(center_xy, dtype=float)[:2]
    if not (0 <= dist_min < dist_max and np.isfinite(dist_max)):
        raise ValueError('Invalid native spawn distance interval')
    rng = sampler._rng if rng is None else rng
    attempts = sampler.max_attempts if max_attempts is None else int(max_attempts)
    expired = lambda: deadline is not None and time.monotonic() >= deadline
    if attempts <= 0 or expired():
        return None
    # Inscribed outer circle and circumscribed inner circles produce a subset
    # of the exact annulus. Exact distances are also checked before acceptance.
    domain = Point(center).buffer(dist_max, quad_segs=64)
    disks = [(center, dist_min), *excluded_disks]
    for xy, radius in disks:
        if radius > 0:
            domain = domain.difference(Point(xy).buffer(radius / np.cos(np.pi/256), quad_segs=64))
    lo, hi = center-dist_max, center+dist_max
    ids = np.flatnonzero(np.all(sampler._triangle_bounds_max_xy >= lo,axis=1)
                       & np.all(sampler._triangle_bounds_min_xy <= hi,axis=1))
    parts = []
    for index in ids:
        if expired():
            report['timeout_stage'] = 'spawn_domain'
            return None
        piece = Polygon(sampler._triangles_xy[index]).intersection(domain)
        if not piece.is_empty and piece.area > 0:
            parts.append(piece)
    if not parts:
        report['domain_area_m2'] = 0.
        return None
    domain = unary_union(parts)
    triangles = [t for t in triangulate(domain) if t.area > 1e-12 and domain.covers(t)]
    report['domain_area_m2'] = float(sum(t.area for t in triangles))
    if not triangles or expired():
        return None
    areas = np.array([t.area for t in triangles]); probabilities = areas/areas.sum()
    vertices = np.array([np.asarray(t.exterior.coords)[:3] for t in triangles])
    preferred_budget = attempts//4 if angle_center is not None and angle_half is not None else 0
    for attempt in range(attempts):
        if expired():
            report['timeout_stage'] = 'spawn_validation'
            return None
        triangle = vertices[int(rng.choice(len(vertices),p=probabilities))]
        u,v = rng.random(2);u = np.sqrt(u)
        xy = (1-u)*triangle[0] + u*(1-v)*triangle[1] + u*v*triangle[2]
        report['candidates'] += 1
        delta = xy-center
        if attempt < preferred_budget:
            angle = np.arctan2(delta[1],delta[0])-angle_center
            if abs(np.arctan2(np.sin(angle),np.cos(angle))) > angle_half:
                report['preferred_direction_skipped'] += 1
                continue
        distance = np.linalg.norm(delta)
        if not dist_min <= distance <= dist_max or any(np.linalg.norm(xy-p) < r for p,r in disks):
            continue
        if not sampler.is_position_valid(xy,footprint_radius=footprint_radius):
            report['collision_rejected'] += 1
            continue
        if position_validator is None or position_validator(xy):
            report['accepted_outside_preferred_direction'] = bool(preferred_budget and
                abs(np.arctan2(np.sin(np.arctan2(delta[1],delta[0])-angle_center),
                               np.cos(np.arctan2(delta[1],delta[0])-angle_center))) > angle_half)
            return xy
    return None
