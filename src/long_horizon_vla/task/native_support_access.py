"""Static entry screening using a swept upright envelope and retained geometry.

This is a conservative two-height connectivity test, not arm IK or navigation.
Closed doors are obstacles even when they belong to the supporting instance.
"""
import hashlib
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

from long_horizon_vla.app.task.momanip.native_support_surfaces import floor_candidates, polygons

ACCESS_POLICY = dict(search_margin_m=1.2, hand_margin_m=.03, elevated_transit_m=.35,
                     rule='floor_seeded_swept_envelope_connectivity', opens_doors=False)


def load_access_input(scene_dir, config):
    scene_dir = Path(scene_dir)
    _, xy = floor_candidates(scene_dir, config)
    return dict(floor_xy=xy.tolist(), freemap_sha256=hashlib.sha256(
        (scene_file(scene_dir, 'freemap')).read_bytes()).hexdigest())


def accessible_regions(patch, regions, index, config, floor_xy, *, radius=None, height=None):
    """Return centers connected to exterior floor seeds, horizontally or via lift.

    Polygon connectivity allows curved entries. The elevated route also requires
    a collision-free vertical descent; a cabinet roof cannot be jumped through.
    Search boundaries themselves never count as entry origins.
    """
    surface = shape(patch['support_polygon'])
    candidate = unary_union(regions)
    radius = max(config.object_radius_m, radius or 0.) + ACCESS_POLICY['hand_margin_m']
    clearance = (radius + config.obstacle_margin_m)/np.cos(np.pi/64)
    height = max(config.object_height_m, height or 0.) + config.overhead_margin_m
    margin = ACCESS_POLICY['search_margin_m']
    x0,y0,x1,y1 = surface.bounds
    domain = box(x0-margin,y0-margin,x1+margin,y1+margin)
    floor = np.asarray(floor_xy, dtype=float).reshape(-1,2)
    if len(floor):
        take = shapely.contains_xy(domain, floor[:,0],floor[:,1])
        take &= ~shapely.intersects_xy(surface.buffer(radius), floor[:,0],floor[:,1])
        floor = floor[take]
    evidence = dict(origin_count=len(floor), before_area_m2=candidate.area,
                    envelope_radius_m=radius, envelope_height_m=height,
                    horizontal_area_m2=0., elevated_area_m2=0.)
    if not len(floor):
        return [], 'access_origin_unavailable', evidence
    z = patch['z']

    def blocked(bottom, top):
        # Include triangles just outside the domain whose clearance enters it.
        obstacles, _ = index.projected(domain.buffer(clearance).bounds, bottom, top)
        return obstacles.buffer(clearance, quad_segs=16)

    def reachable(obstacles):
        return unary_union([p for p in polygons(domain.difference(obstacles))
                            if np.any(shapely.contains_xy(p, floor[:,0],floor[:,1]))])

    bottom = z + config.surface_epsilon_m
    horizontal = candidate.intersection(reachable(blocked(bottom,z+height)))
    evidence['horizontal_area_m2'] = horizontal.area
    remaining = candidate.difference(horizontal)
    elevated = shapely.GeometryCollection()
    if remaining.area >= config.min_center_region_area_m2:
        lift = ACCESS_POLICY['elevated_transit_m']
        descent = remaining.difference(blocked(bottom,z+lift+height))
        if not descent.is_empty:
            elevated = descent.intersection(reachable(blocked(bottom+lift,z+lift+height)))
    evidence['elevated_area_m2'] = elevated.area
    result = [p for p in polygons(unary_union([horizontal,elevated]))
              if p.area >= config.min_center_region_area_m2]
    evidence['after_area_m2'] = sum(p.area for p in result)
    return result, None if result else 'no_external_access', evidence
