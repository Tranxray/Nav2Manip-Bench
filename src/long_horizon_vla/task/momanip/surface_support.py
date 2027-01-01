"""Translation-invariant, axis-aligned square certificates on polygon unions."""
from __future__ import annotations

import numpy as np


def square_witness(surface, side_m=0.002):
    """Return a fully covered square, preserving holes and disconnected pieces.

    Search configuration-space boundary events, not a sampled placement grid.
    At a boundary a square vertex meets a surface edge, or a surface vertex
    meets a square edge. Noding these finite event segments supplies vertices
    of every feasible translation cell (including zero-width exact fits).
    Every candidate is checked against the WHOLE square, not just its corners.
    The 1e-14 m² subtraction tolerance matches the existing cell certificate.
    """
    import shapely

    if not np.isfinite(side_m) or side_m <= 0:
        raise ValueError("invalid_support_square_size")
    if surface.is_empty:
        return None
    lo_x, lo_z, hi_x, hi_z = surface.bounds
    if hi_x - lo_x < side_m - 1e-12 or hi_z - lo_z < side_m - 1e-12:
        return None
    half = side_m / 2
    offsets = np.array([[-half, -half], [half, -half],
                        [half, half], [-half, half]])
    segments = []
    for polygon in shapely.get_parts(surface):
        if polygon.geom_type != "Polygon":
            continue
        for ring in [polygon.exterior, *polygon.interiors]:
            vertices = np.asarray(ring.coords)
            for a, b in zip(vertices[:-1], vertices[1:]):
                for offset in offsets:
                    segments.append(shapely.LineString([a - offset, b - offset]))
                for i in range(4):
                    segments.append(shapely.LineString(
                        [a - offsets[i], a - offsets[(i + 1) % 4]]))
    if not segments:
        return None
    events = shapely.union_all(segments)
    centers = np.unique(shapely.get_coordinates(events), axis=0)
    centers = centers[(centers[:, 0] >= lo_x + half - 1e-12)
                      & (centers[:, 0] <= hi_x - half + 1e-12)
                      & (centers[:, 1] >= lo_z + half - 1e-12)
                      & (centers[:, 1] <= hi_z - half + 1e-12)]
    for start in range(0, len(centers), 256):
        xy = centers[start:start + 256]
        boxes = shapely.box(xy[:, 0] - half, xy[:, 1] - half,
                            xy[:, 0] + half, xy[:, 1] + half)
        hits = np.flatnonzero(shapely.area(shapely.difference(boxes, surface)) <= 1e-14)
        if len(hits):
            return list(boxes[int(hits[0])].bounds)
    return None
