"""Order placement proposals using the original local support surface.

This is a geometric preference, not a stability certificate. Missing ray hits
remain candidates, and no footprint, reachability or physical check is waived.
"""
import numpy as np

# Treat sub-10-micrometre variation across a 10cm footprint as level.
# USD transforms leave ~2.7e-6 slopes on the visually flat0057 vanity;
# ranking those differences perturbed valid draws without useful benefit.
LEVEL_SCORE_TOLERANCE = 1e-4


def bottom_probe_offsets(vertices):
    """Sample the rotated object's bottom footprint, including its boundary."""
    from shapely.geometry import MultiPoint, Point

    vertices = np.asarray(vertices, dtype=float)
    bottom = vertices[vertices[:, 2] <= vertices[:, 2].min() + .001]
    hull = MultiPoint(bottom[:, :2]).convex_hull
    if hull.geom_type != 'Polygon' or hull.area < 1e-10:
        return None
    lo = np.asarray(hull.bounds[:2])
    hi = np.asarray(hull.bounds[2:])
    points = [np.asarray(hull.exterior.interpolate(t).coords[0])
              for t in np.linspace(0., hull.length, 16, endpoint=False)]
    points += [np.array([x, y]) for x in np.linspace(lo[0], hi[0], 5)
               for y in np.linspace(lo[1], hi[1], 5) if hull.covers(Point(x, y))]
    return np.unique(np.round(points, 10), axis=0)


def surface_probe(triangles, points, *, lower_z, upper_z):
    """Highest original-triangle ray hit in the selected support height band."""
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    points = np.asarray(points, dtype=float)
    if not len(triangles) or len(points) < 3:
        return None
    a = triangles[:, 0]
    e1 = triangles[:, 1] - a
    e2 = triangles[:, 2] - a
    det = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
    valid = np.abs(det) > 1e-14
    heights = []
    for point in points:
        delta = point - a[:, :2]
        u = np.divide(delta[:, 0]*e2[:, 1] - delta[:, 1]*e2[:, 0], det,
                      out=np.zeros_like(det), where=valid)
        v = np.divide(e1[:, 0]*delta[:, 1] - e1[:, 1]*delta[:, 0], det,
                      out=np.zeros_like(det), where=valid)
        z = a[:, 2] + u*e1[:, 2] + v*e2[:, 2]
        hit = valid & (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
        hit &= (z >= lower_z) & (z <= upper_z)
        if not hit.any():
            return None
        heights.append(float(z[hit].max()))
    # Center XY before fitting to avoid sensitivity to large world coordinates.
    xy = points - points.mean(axis=0)
    design = np.column_stack([xy, np.ones(len(xy))])
    coefficients, _, rank, _ = np.linalg.lstsq(design, heights, rcond=None)
    if rank < 3:
        return None
    residual = float(np.max(np.abs(design @ coefficients - heights)))
    slope = float(np.linalg.norm(coefficients[:2]))
    span = float(np.max(np.ptp(points, axis=0)))
    # A flat fitted plane spanning a ridge must not receive a zero score.
    return dict(score=slope + 2*residual/max(span, 1e-9),
                fitted_slope_deg=float(np.degrees(np.arctan(slope))),
                plane_residual_max_m=residual, surface_z_min=min(heights),
                surface_z_max=max(heights), ray_count=len(points))


def rank_surface_candidates(candidates, index, owner, vertices, center, axes,
                            *, surface_z, height_band):
    """Stable ordering only; local candidate origins and all inputs unchanged."""
    offsets = bottom_probe_offsets(vertices)
    if offsets is None:
        return candidates, [None for _ in candidates]
    center, axes = np.asarray(center), np.asarray(axes)
    if not candidates:
        return candidates, []
    origins = center + np.asarray(candidates) @ axes.T
    region_lower = np.r_[origins.min(axis=0)+offsets.min(axis=0), surface_z-height_band]
    region_upper = np.r_[origins.max(axis=0)+offsets.max(axis=0), surface_z+height_band]
    parts = []
    for mesh, (lo, hi) in zip(index.meshes, index.bounds):
        if mesh.instance_path == owner:
            hit = (lo <= region_upper).all(axis=1) & (hi >= region_lower).all(axis=1)
            if hit.any():
                parts.append((mesh.triangles[hit], lo[hit], hi[hit]))
    rows = []
    for i, candidate in enumerate(candidates):
        points = center + axes @ np.asarray(candidate) + offsets
        lower = np.r_[points.min(axis=0), surface_z-height_band]
        upper = np.r_[points.max(axis=0), surface_z+height_band]
        pieces = []
        for triangles, lo, hi in parts:
            hit = (lo <= upper).all(axis=1) & (hi >= lower).all(axis=1)
            if hit.any():
                pieces.append(triangles[hit])
        detail = surface_probe(np.concatenate(pieces) if pieces else [], points,
                               lower_z=lower[2], upper_z=upper[2])
        rows.append((float('inf') if detail is None else detail['score'], i, detail))
    # Ignore numerical plane-fit noise so equally flat proposals retain their
    # original spatial ordering, including after world-coordinate translation.
    rows.sort(key=lambda row: (
        0.0 if row[0] <= LEVEL_SCORE_TOLERANCE else round(row[0], 10), row[1]))
    return [candidates[i] for _, i, _ in rows], [detail for _, _, detail in rows]
