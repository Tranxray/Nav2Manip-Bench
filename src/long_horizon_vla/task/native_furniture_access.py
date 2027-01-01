"""Supplemental seating access and bounded table cleanup, independent of base audits.

A supplemental review may replace approach proposals, never geometry decisions.
"""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from shapely.geometry import Point, LineString, Polygon, shape, mapping
from shapely.ops import unary_union

from long_horizon_vla.task.native_scene_cleanup import NativeCleanupPlanner, SURFACE_ITEMS
from long_horizon_vla.task.native_support_audit import digest
from long_horizon_vla.task.native_approach_barriers import visible_region
from long_horizon_vla.app.task.momanip.native_support_surfaces import polygons, ObstacleIndex

POLICY = dict(schema=2, max_candidate_roots=24, max_generated_worlds=18,
              table_categories=['table', 'desk', 'dining_table', 'night_stand'], table_max_extent_m=2.2, table_max_height_m=1.1,
              seat_obstruction_bottom_m=.06, seat_obstruction_top_m=.8,
              approach_radius_m=.08, open_edge_max_blocked_fraction=.6,
              open_edge_strip_m=.12, approach_half_angle_deg=45., seating_categories=['chair', 'sofa', 'stool', 'couch', 'bench', 'cushion'])


class FurnitureCleanupPlanner(NativeCleanupPlanner):
    def __init__(self, meshes, config=None):
        from long_horizon_vla.task.native_scene_cleanup import NativeCleanupConfig
        config = config or NativeCleanupConfig()
        if config.clear_workspace and config.group_approach_dependents:
            config = replace(config, max_approach_candidates=64)
        super().__init__(meshes, config)
        self._table_portable = {}

    def propose(self, inventory, patch):
        proposal = super().propose(inventory, patch)
        if not self.config.group_approach_dependents or not self.config.clear_workspace:
            return proposal
        region = shape(patch['support_polygon'])
        owner = self.by_path[patch['instance_path']]
        candidates = list(proposal.approach_candidates)
        groups = list(proposal.approach_groups)
        selected = {i.path for i in proposal.surface_items}
        for item in self.instances:
            extent = np.asarray(item.upper)-item.lower
            if (item.category not in POLICY['table_categories'] or item.path == owner.path or item.lower[2] > .15
                or max(extent[:2]) > POLICY['table_max_extent_m']
                or extent[2] > POLICY['table_max_height_m']
                or region.distance(self.footprints[item.path]) > self.config.approach_distance_m):
                continue
            # A table that carries the selected asset must stay.
            if self.footprints[item.path].intersection(self.footprints[owner.path]).area > 1e-6:
                continue
            tops = [p for p in inventory['patches'] if p['instance_path'] == item.path
                    and abs(p['z']-item.upper[2]) < .05]
            if not tops:
                continue
            if item.path not in self._table_portable:
                portable = set()
                for top in tops:
                    portable.update(i.path for i in super().propose(inventory, top).surface_items)
                # Include portable contents on lower shelves inside the table too.
                for other in self.instances:
                    size = np.asarray(other.upper)-other.lower
                    fp = self.footprints[other.path]
                    if (other.category in SURFACE_ITEMS
                        and item.lower[2]+.05 < other.lower[2] <= item.upper[2]+self.config.support_contact_tolerance_m
                        and max(size[:2]) <= self.config.max_item_xy_extent_m
                        and size[2] <= self.config.max_item_height_m
                        and self.footprints[item.path].intersection(fp).area / max(fp.area, 1e-8)
                            >= self.config.support_overlap_fraction):
                        portable.add(other.path)
                self._table_portable[item.path] = frozenset(portable)
            portable = set(self._table_portable[item.path])
            group = {item.path} | portable
            pending = list(group)
            blocked = False
            while pending and not blocked:
                for child in self.supported_dependents(self.by_path[pending.pop()]):
                    if child.path in group:
                        continue
                    if child.path == owner.path or child.path not in portable | selected:
                        blocked = True
                        break
                    group.add(child.path)
                    pending.append(child.path)
            # Reject ambiguous overhanging/structural loads too, not only items
            # whose footprint passes supported_dependents' contact threshold.
            for other in self.instances:
                if other.path in group | selected or other.path == owner.path:
                    continue
                if (item.lower[2]+.05 < other.lower[2] <= item.upper[2]+self.config.support_contact_tolerance_m
                    and self.footprints[item.path].intersection(self.footprints[other.path]).area > 1e-6):
                    blocked = True
            if not blocked:
                candidates.append(item)
                groups.append(dict(root=item.path, paths=sorted(group),
                                   rule='bounded_table_with_reviewed_surface_dependents'))
        # Keep spatial diversity when more furniture is nearby than the budget.
        from long_horizon_vla.task.native_edge_approach import support_edges
        edges = support_edges(patch)
        queues = [sorted(candidates, key=lambda i: (
            self.footprints[i.path].distance(LineString([e['a'], e['b']])), i.path)) for e in edges]
        kept, seen = [], set()
        for rank in range(len(candidates)):
            for queue in queues:
                item = queue[rank]
                if item.path not in seen:
                    seen.add(item.path); kept.append(item)
            if len(kept) >= POLICY['max_candidate_roots']:
                break
        kept = kept[:POLICY['max_candidate_roots']]
        roots = {i.path for i in kept}
        return replace(proposal, approach_candidates=tuple(kept),
                       config=replace(proposal.config, max_approach_candidates=POLICY['max_candidate_roots']),
                       approach_groups=tuple(g for g in groups if g['root'] in roots))


def seat_open_directions(patch, clean_index):
    """Detect open edges on the whole carrier, including multi-cushion sofas."""
    owners = {patch['instance_path']}
    if patch['category'] == 'cushion':
        center = np.asarray(shape(patch['support_polygon']).centroid.coords[0])
        for m in clean_index.meshes:
            if m.category not in {'sofa', 'couch', 'chair', 'bench'}:
                continue
            lo, hi = m.triangles.min(axis=(0,1)), m.triangles.max(axis=(0,1))
            if lo[2] < patch['z']-.1 and np.all(lo[:2] <= center) and np.all(center <= hi[:2]):
                owners.add(m.instance_path)
    meshes = [m for m in clean_index.meshes if m.instance_path in owners]
    if not meshes:
        return []
    triangles = np.concatenate([m.triangles for m in meshes])
    lo = triangles.min(axis=(0,1)); hi = triangles.max(axis=(0,1))
    index = ObstacleIndex(meshes)
    footprint, _ = index.projected((*lo[:2], *hi[:2]), lo[2]-.01, hi[2]+.01)
    raised, _ = index.projected((*lo[:2], *hi[:2]), patch['z']+POLICY['seat_obstruction_bottom_m'], hi[2]+.01)
    rect = footprint.minimum_rotated_rectangle
    if rect.geom_type != 'Polygon' or rect.area < 1e-8:
        return []
    center = np.asarray(rect.centroid.coords[0]); coords = np.asarray(rect.exterior.coords)
    result = []
    for a,b in zip(coords[:-1],coords[1:]):
        tangent = (b-a)/np.linalg.norm(b-a)
        normal = np.array([-tangent[1], tangent[0]])
        midpoint = (a+b)/2
        if np.dot(normal, midpoint-center) < 0:
            normal = -normal
        # Probe slightly inside the carrier outline, avoiding tiny projecting trim.
        edge = LineString([a-.04*normal, b-.04*normal])
        blocked = edge.intersection(raised.buffer(POLICY['open_edge_strip_m'])).length / edge.length
        if blocked <= POLICY['open_edge_max_blocked_fraction']:
            result.append(normal)
    return result


def open_direction_region(region, origin, directions):
    # A 90 degree cone pointing into each open edge excludes long diagonals
    # across another seat or around an armrest. Retain all plausible open edges.
    cones = []
    origin = np.asarray(origin)
    for outward in directions:
        tangent = np.array([-outward[1], outward[0]]) * round(float(np.tan(np.deg2rad(POLICY['approach_half_angle_deg']))), 12)
        cones.append(Polygon([origin, origin+20*(-outward+tangent), origin+20*(-outward-tangent)]))
    return region.intersection(unary_union(cones))


def screen_seating_open_side(plan, patch, clean_index):
    """Require a broad open approach to seats; do not infer reach over armrests.

    This is intentionally an approximate access envelope, not per-point IK.
    """
    if patch['category'] not in POLICY['seating_categories']:
        return plan
    directions = seat_open_directions(patch, clean_index)
    if not directions:
        return None
    screen = plan['robot_screen']
    region = unary_union([shape(p) for p in plan['reference_center_regions']])
    bounds = unary_union([region, *[Point(w['stand_xy']) for w in screen['witnesses']]]).buffer(.1).bounds
    obstacle, _ = clean_index.projected(bounds, patch['z']+POLICY['seat_obstruction_bottom_m'],
                                        patch['z']+POLICY['seat_obstruction_top_m'])
    obstacle = obstacle.buffer(POLICY['approach_radius_m'])
    witnesses, coverage, used, cache = [], [], {}, {}
    for c in screen['coverage']:
        old = c['witness_index']; w = screen['witnesses'][old]
        part = open_direction_region(shape(c['polygon']), w['stand_xy'], directions); key = (tuple(w['stand_xy']), part.wkb)
        if key not in cache:
            cache[key] = unary_union(list(polygons(visible_region(part, w['stand_xy'], obstacle))))
        kept = cache[key]
        if kept.area < .0001:
            continue
        if old not in used:
            used[old] = len(witnesses); witnesses.append(dict(w, seating_access_policy=POLICY))
        coverage.append(dict(c, witness_index=used[old], polygon=mapping(kept)))
    if not coverage:
        return None
    union = unary_union([shape(c['polygon']) for c in coverage])
    return dict(plan, reference_center_regions=[mapping(p) for p in polygons(union)],
                robot_screen=dict(screen, witnesses=witnesses, coverage=coverage, after_area_m2=union.area,
                                  seating_access_policy=POLICY))


def implementation_digest():
    root = Path(__file__).resolve().parents[3]
    paths = [Path(__file__), Path(__file__).with_name('native_furniture_variant.py'),
             Path(__file__).with_name('native_furniture_candidates.py'),
             root/'scripts/review_momanip_furniture_access.py']
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def load_supplement(path, base, report=None):
    path = Path(path).with_suffix('.furniture.json')
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (data['base_digest'] != base['digest'] or data['audit_id'] != base['audit_id']
        or data['implementation_digest'] != implementation_digest()
        or data['digest'] != digest({k:v for k,v in data.items() if k != 'digest'})):
        raise ValueError('Supplemental furniture access review is stale')
    if report is not None:
        from long_horizon_vla.task.native_placement_plans import eligible_plan_rows
        if set(data['patches']) - {p['patch_id'] for p in eligible_plan_rows(report)}:
            raise ValueError('Furniture review cannot override geometry/semantic exclusions')
    return data
