"""Identify portable items supported by one connected upholstered surface.

This relaxed surface is only used for cleanup ownership. Placement continues to
use the original support patches and all retained collision geometry.
"""
import numpy as np
import shapely
from shapely.geometry import GeometryCollection, Polygon, box, shape
from shapely.ops import unary_union
from shapely.errors import GEOSException

from long_horizon_vla.app.task.momanip.native_support_surfaces import clip_polygon_z, polygons

SEAT_CATEGORIES = frozenset({'sofa', 'couch', 'chair', 'bed', 'bedding', 'cushion'})


def slab_projection(triangles, bottom, top):
    if not len(triangles):
        return GeometryCollection()
    low, high = triangles[:, :, 2].min(axis=1), triangles[:, :, 2].max(axis=1)
    selected = triangles[(high >= bottom) & (low <= top)]
    if not len(selected):
        return GeometryCollection()
    full = ((selected[:, :, 2].min(axis=1) >= bottom)
            & (selected[:, :, 2].max(axis=1) <= top))
    pieces = list(shapely.polygons(selected[full, :, :2]))
    for triangle in selected[~full]:
        clipped = clip_polygon_z(triangle, bottom, True)
        if len(clipped):
            clipped = clip_polygon_z(clipped, top, False)
        if len(clipped) >= 3:
            pieces.append(Polygon(clipped[:, :2]))
    pieces = [p for p in pieces if p.is_valid and p.area > 1e-12]
    try:
        return unary_union(pieces)
    except GEOSException:
        # Nearly coincident triangle edges can defeat floating-point noding.
        # Snap only this exceptional union to a nanometre grid, then erode by
        # twice that precision so rounding cannot enlarge cleanup ownership.
        return shapely.union_all(pieces, grid_size=1e-9).buffer(-2e-9)


class SeatCleanupWorkspace:
    def __init__(self, groups, config):
        self.groups = groups
        self.config = config
        self.upward = {}
        self.levels = {}
        self.contacts = {}
        self.footprints = {}

    def evidence(self, patch, item):
        c = self.config
        if not c.group_fragmented_seat_surfaces:
            return None
        parts = self.groups.get(patch['instance_path'], ())
        if not parts or parts[0].category not in SEAT_CATEGORIES:
            return None
        z = patch['z']
        tolerance = c.support_contact_tolerance_m
        if abs(item.lower[2] - z) > tolerance:
            return None
        support = patch['instance_path']
        if support not in self.upward:
            chosen = []
            for part in parts:
                t = part.triangles
                normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * part.winding_sign
                norm = np.linalg.norm(normals, axis=1)
                chosen.append(t[(norm > 1e-10) & (normals[:, 2] >= norm * np.cos(
                    np.deg2rad(c.seat_workspace_max_slope_deg)))])
            self.upward[support] = np.concatenate(chosen)
        key = (support, z)
        if key not in self.levels:
            self.levels[key] = slab_projection(self.upward[support], z-tolerance, z+tolerance)
        selected = shape(patch['support_polygon'])
        # Keep actual connected polygons, including holes. Never fill the space
        # between separate seats or use the furniture's bounding rectangle.
        components = [p for p in polygons(self.levels[key]) if p.intersection(selected).area > 1e-8]
        workspace = unary_union(components)
        if workspace.is_empty:
            return None
        footprint = box(*item.lower[:2], *item.upper[:2])
        if footprint.area <= 1e-8:
            return None
        coverage = workspace.intersection(footprint).area / footprint.area
        footprint_source = 'aabb'
        if coverage < c.support_overlap_fraction:
            # A rotated cushion's bounding rectangle includes empty corners.
            # Recheck actual geometry before rejecting ownership; the bottom
            # contact and connected-seat requirements below still apply.
            if item.path not in self.footprints:
                triangles = np.concatenate([p.triangles for p in self.groups[item.path]])
                self.footprints[item.path] = slab_projection(
                    triangles, item.lower[2], item.upper[2])
            footprint = self.footprints[item.path]
            if footprint.is_empty or footprint.area <= 1e-8:
                return None
            coverage = workspace.intersection(footprint).area / footprint.area
            footprint_source = 'mesh_projection'
        if coverage < c.support_overlap_fraction:
            return None
        if item.path not in self.contacts:
            triangles = np.concatenate([p.triangles for p in self.groups[item.path]])
            self.contacts[item.path] = slab_projection(triangles, item.lower[2], item.lower[2]+tolerance)
        contact = self.contacts[item.path]
        # Also check the item's lowest geometry against upward support geometry
        # at its own contact height, rather than treating a large AABB as proof.
        contact_key = (support, item.lower[2])
        if contact_key not in self.levels:
            self.levels[contact_key] = slab_projection(
                self.upward[support], item.lower[2]-tolerance, item.lower[2]+tolerance)
        contact_level = self.levels[contact_key].intersection(workspace)
        contact_coverage = contact.intersection(contact_level).area / contact.area if contact.area > 1e-8 else 0.
        if contact_coverage < c.support_overlap_fraction:
            return None
        return dict(instance_path=item.path, rule='connected_same_instance_seat_contact',
                    workspace_area_m2=workspace.area, footprint_coverage=coverage,
                    footprint_source=footprint_source,
                    bottom_contact_coverage=contact_coverage)
