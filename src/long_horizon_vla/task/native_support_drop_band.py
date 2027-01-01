"""Check retained geometry hidden below a height-banded support's nominal top."""

import numpy as np
import shapely
from shapely.geometry import MultiPoint

from long_horizon_vla.app.task.momanip.native_support_surfaces import clip_polygon_z


def obstructed_drop_band(index, patch, footprint, owners):
    """Reject foreign geometry above the local supporting surface.

    Existing checks handle the nominal top and everything above it. Here we
    only inspect the band's lower part. A foreign triangle is harmless if its
    entire XY overlap is covered by assigned support geometry above it. Using
    the foreign triangle's maximum height is conservative for sloping geometry;
    it never certifies an obstruction as safely underneath a support.
    """
    bottom, top = float(patch.get("z_min", patch["z"])), float(patch["z"])
    if top - bottom <= 1e-8 or not index.meshes:
        return False
    lower = np.r_[footprint.bounds[:2], bottom]
    upper = np.r_[footprint.bounds[2:], top]
    hit = (index.maxs >= lower).all(axis=1) & (index.mins <= upper).all(axis=1)
    support = None
    for idx in np.flatnonzero(hit):
        mesh = index.meshes[idx]
        if mesh.instance_path in owners:
            continue
        lo, hi = index.bounds[idx]
        take = (hi >= lower).all(axis=1) & (lo <= upper).all(axis=1)
        for triangle in mesh.triangles[take]:
            clipped = clip_polygon_z(triangle, bottom, True)
            if len(clipped):
                clipped = clip_polygon_z(clipped, top, False)
            if not len(clipped):
                continue
            clipped = np.asarray(clipped)
            overlap = MultiPoint(clipped[:, :2]).convex_hull.intersection(footprint)
            if overlap.is_empty:
                continue
            if support is None:
                support = index.excluding_instances(
                    {m.instance_path for m in index.meshes} - set(owners)
                )
            # Require a strictly higher intervening support; coincident foreign
            # surfaces are still foreign contacts, as in the existing top band.
            shield_lower = np.r_[overlap.bounds[:2], float(clipped[:, 2].max()) + 1e-8]
            shield_upper = np.r_[overlap.bounds[2:], top + 1e-8]
            pieces = []
            for owner_mesh, (owner_lo, owner_hi) in zip(support.meshes, support.bounds):
                take = ((owner_hi >= shield_lower).all(axis=1)
                        & (owner_lo <= shield_upper).all(axis=1))
                for owner_triangle in owner_mesh.triangles[take]:
                    part = clip_polygon_z(owner_triangle, shield_lower[2], True)
                    if len(part):
                        part = clip_polygon_z(part, shield_upper[2], False)
                    if len(part):
                        pieces.append(MultiPoint(np.asarray(part)[:, :2]).convex_hull)
            # Do not use the obstacle projection's outward rounding for a
            # shielding surface: expanding it could hide real gaps.
            shield = shapely.union_all(pieces)
            if not shield.covers(overlap):
                return True
    return False
