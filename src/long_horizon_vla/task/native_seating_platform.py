"""Contextual screening of narrow raised ledges on seating furniture.

Small or fragmented seats are not rejected by size alone. Instance-level source
labels do not provide part semantics, so uncertain surfaces keep their existing
geometry/entry verdict. This screen only rejects a narrow raised side strip when
nearby, broader lower geometry supplies supporting evidence.
"""
from collections import defaultdict

import numpy as np
from shapely.geometry import shape

SEATING_PLATFORM_POLICY = dict(
    categories=['chair', 'couch', 'sofa'],
    rule='narrow_raised_side_strip_with_lower_broad_surface',
    max_strip_width_m=.25,
    max_strip_aspect_ratio=.40,
    lower_surface_min_area_m2=.04,
    lower_surface_min_aspect_ratio=.55,
    lower_surface_width_ratio=1.5,
    min_height_gap_m=.07,
    max_height_gap_m=.65,
    max_neighbor_distance_m=.20,
    coplanar_tolerance_m=.025,
    coplanar_gap_m=.03,
    projection_margin_m=.02,
)


class SeatingPlatformReviewer:
    def __init__(self, patches):
        self.groups = defaultdict(list)
        self.records = {}
        for patch in patches:
            if patch['category'] not in SEATING_PLATFORM_POLICY['categories']:
                continue
            surface = shape(patch['support_polygon'])
            if not surface.is_valid or surface.is_empty or surface.area <= 0:
                continue
            rectangle = surface.minimum_rotated_rectangle
            if rectangle.geom_type != 'Polygon':
                continue
            xy = np.asarray(rectangle.exterior.coords)
            edges = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            short, long = float(edges.min()), float(edges.max())
            record = dict(patch=patch, surface=surface, rectangle=rectangle,
                          width=short, aspect=short / long if long else 0)
            self.records[patch['patch_id']] = record
            self.groups[patch['instance_path']].append(record)

    def review(self, patch):
        """Return exclusion evidence, or None to keep the geometric verdict."""
        current = self.records.get(patch['patch_id'])
        if current is None:
            return None
        c = SEATING_PLATFORM_POLICY
        if current['width'] > c['max_strip_width_m'] or current['aspect'] > c['max_strip_aspect_ratio']:
            return None
        surface = current['surface']
        lower = []
        for other in self.groups[patch['instance_path']]:
            if other is current:
                continue
            if (other['surface'].area < c['lower_surface_min_area_m2']
                    or other['aspect'] < c['lower_surface_min_aspect_ratio']
                    or other['width'] < current['width'] * c['lower_surface_width_ratio']):
                continue
            dz = patch['z'] - other['patch']['z']
            distance = surface.distance(other['surface'])
            # A thin scan fragment beside a broad coplanar seat is part of the
            # seat context; it must not become an armrest merely by its width.
            if abs(dz) <= c['coplanar_tolerance_m'] and distance <= c['coplanar_gap_m']:
                return None
            if not c['min_height_gap_m'] <= dz <= c['max_height_gap_m']:
                continue
            if distance > c['max_neighbor_distance_m']:
                continue
            # Keep fragments over the lower seat's footprint, including curved
            # or raised upholstery. Side ledges lie outside that footprint.
            if other['rectangle'].buffer(c['projection_margin_m']).covers(surface.centroid):
                return None
            lower.append(dict(patch_id=other['patch']['patch_id'], height_gap_m=dz,
                              width_m=other['width'], distance_m=distance))
        if not lower:
            return None
        return dict(rule=c['rule'], strip_width_m=current['width'],
                    strip_aspect_ratio=current['aspect'], lower_broad_surfaces=lower)
