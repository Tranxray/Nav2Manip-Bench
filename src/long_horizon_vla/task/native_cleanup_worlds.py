"""Losslessly group approach proposals that materialize the same scene."""
from shapely.geometry import Point, mapping, shape
from shapely.ops import unary_union

from long_horizon_vla.app.task.momanip.native_support_surfaces import polygons
from long_horizon_vla.task.native_placement_plans import load_placement_plans

# Shared with the native execution planner. Leave modest room for the offset
# between a sampled object reference center and its resolved grasp point.
NATIVE_REACH_HARD_MAX_M = 1.03
NATIVE_REACH_REFERENCE_MARGIN_M = 0.03


def clip_worlds_to_runtime_reach(worlds):
    """Re-screen every witness, including signed older/furniture proposals.

    Rebuild the union from surviving individual coverages. Clipping only the
    aggregate region would leave witnesses claiming unreachable positions.
    Source proposals remain immutable; the loader digest binds this final review.
    """
    result = {}
    radius = NATIVE_REACH_HARD_MAX_M - NATIVE_REACH_REFERENCE_MARGIN_M
    for pid, plans in worlds.items():
        kept = []
        for plan in plans:
            screen = plan['robot_screen']
            witnesses, coverage = [], []
            remap = {}
            allowed = unary_union([shape(p) for p in plan['reference_center_regions']])
            for item in screen['coverage']:
                old = item['witness_index']
                witness = screen['witnesses'][old]
                disk = Point(witness['stand_xy']).buffer(radius, quad_segs=64)
                part = unary_union(list(polygons(shape(item['polygon']).intersection(disk).intersection(allowed))))
                if part.area <= 1e-9:
                    continue
                if old not in remap:
                    remap[old] = len(witnesses)
                    witnesses.append(dict(witness, runtime_reach_limit_m=NATIVE_REACH_HARD_MAX_M,
                        reference_center_reach_limit_m=radius))
                coverage.append(dict(item, witness_index=remap[old], polygon=mapping(part)))
            if not coverage:
                continue
            union = unary_union([shape(c['polygon']) for c in coverage])
            kept.append(dict(plan, reference_center_regions=[mapping(p) for p in polygons(union)],
                robot_screen=dict(screen, witnesses=witnesses, coverage=coverage,
                    after_area_m2=union.area, runtime_reach_review=dict(
                        hard_max_distance_m=NATIVE_REACH_HARD_MAX_M,
                        reference_margin_m=NATIVE_REACH_REFERENCE_MARGIN_M,
                        before_area_m2=allowed.area, after_area_m2=union.area))))
        result[pid] = kept
    return result


def merge_cleanup_worlds(proposals):
    import shapely
    result = {}
    for pid, plans in proposals.items():
        normalized = []
        for plan in plans:
            coverage = [dict(c, polygon=mapping(shapely.set_precision(shape(c['polygon']), 1e-8)))
                        for c in plan['robot_screen']['coverage']]
            union = shapely.union_all([shape(r) for r in plan['reference_center_regions']], grid_size=1e-8)
            normalized.append(dict(plan, reference_center_regions=[mapping(p) for p in polygons(union)],
                robot_screen=dict(plan['robot_screen'], coverage=coverage, after_area_m2=union.area)))
        plans = normalized
        groups = {}
        for plan in plans:
            key = (tuple(sorted(plan['removed_surface'])), tuple(sorted(plan['removed_approach'])))
            groups.setdefault(key, []).append(plan)
        worlds = []
        for group in groups.values():
            if len(group) == 1:
                worlds.append(group[0])
                continue
            witnesses, coverage_by_pose, poses = [], {}, {}
            for plan in group:
                for item in plan['robot_screen']['coverage']:
                    w = plan['robot_screen']['witnesses'][item['witness_index']]
                    key = (tuple(w['stand_xy']), w['yaw_rad'], w['family'],
                           w.get('tool_extra_margin_m', 0.), w.get('workspace_interior_margin_m', 0.))
                    if key not in poses:
                        poses[key] = len(witnesses)
                        witnesses.append(w)
                    coverage_by_pose.setdefault(poses[key], []).append(shape(item['polygon']))
            coverage = [dict(witness_index=i, polygon=mapping(shapely.union_all(parts, grid_size=1e-8)))
                        for i, parts in coverage_by_pose.items()]
            region = shapely.union_all([shape(r) for p in group for r in p['reference_center_regions']], grid_size=1e-8)
            screen = dict(group[0]['robot_screen'], witnesses=witnesses, coverage=coverage,
                          after_area_m2=region.area)
            edges={e['edge_id']:e for p in group for e in p.get('approach_edges', [])}
            worlds.append(dict(group[0], source_plan_ids=[p['plan_id'] for p in group],
                approach_edges=list(edges.values()), cleanup_scope='merged_identical_scene',
                reference_center_regions=[mapping(p) for p in polygons(region)], robot_screen=screen))
        result[pid] = worlds
    return result


def clip_worlds_to_geometry(worlds, report):
    """Reapply authoritative bounds after unions, including numerical slivers."""
    rows = {p['patch_id']:p for p in report['patches']}
    result = {}
    for pid, plans in worlds.items():
        row = rows[pid]
        allowed = unary_union([shape(p) for p in row.get('pre_robot_center_regions', row['reference_center_regions'])])
        kept = []
        for plan in plans:
            region = unary_union([shape(p) for p in plan['reference_center_regions']]).intersection(allowed)
            # Remove floating-point collinear vertices introduced by repeated
            # overlays. One nanometre is below all geometry/lookup tolerances.
            region = region.simplify(1e-9, preserve_topology=True)
            if region.is_empty:
                continue
            coverage = []
            for item in plan['robot_screen']['coverage']:
                part = shape(item['polygon']).intersection(region)
                # GEOS intersections can retain detached boundary lines. They
                # have no placement area and explode when unions are reclipped.
                part = unary_union(list(polygons(part))).simplify(1e-9, preserve_topology=True)
                if part.area > 0:
                    coverage.append(dict(item, polygon=mapping(part)))
            if not coverage:
                continue
            kept.append(dict(plan, reference_center_regions=[mapping(p) for p in polygons(region)],
                robot_screen=dict(plan['robot_screen'],coverage=coverage,after_area_m2=region.area)))
        result[pid] = kept
    return result


def normalize_world_boundaries(worlds, report):
    """Remove nanometre numerical seams without filling physical obstacles.

    Each snapped coverage is clipped to the authoritative unsnapped geometry.
    Runtime and the viewer share this operation and record this module's hash.
    """
    import shapely
    rows = {p['patch_id']: p for p in report['patches']}
    result = {}
    for pid, plans in worlds.items():
        allowed = unary_union([shape(p) for p in rows[pid].get('pre_robot_center_regions', rows[pid]['reference_center_regions'])])
        kept = []
        for plan in plans:
            coverage = []
            for c in plan['robot_screen']['coverage']:
                part = shapely.set_precision(shape(c['polygon']), 1e-8).intersection(allowed)
                part = unary_union(list(polygons(part)))
                if part.area > 1e-9:
                    coverage.append(dict(c, polygon=mapping(part)))
            if not coverage:
                continue
            region = shapely.union_all([shape(r) for r in plan['reference_center_regions']], grid_size=1e-8).intersection(allowed)
            kept.append(dict(plan, reference_center_regions=[mapping(p) for p in polygons(region)],
                robot_screen=dict(plan['robot_screen'], coverage=coverage, after_area_m2=region.area)))
        result[pid] = kept
    return result


def load_placement_worlds(path, report):
    import json
    from pathlib import Path
    from long_horizon_vla.task.native_furniture_access import load_supplement
    plans = load_placement_plans(path, report)
    if Path(path).exists():
        extra = load_supplement(path, json.loads(Path(path).read_text()), report)
        if extra is not None:
            plans.update(extra['patches'])
    return clip_worlds_to_runtime_reach(normalize_world_boundaries(
        clip_worlds_to_geometry(merge_cleanup_worlds(plans), report), report))
