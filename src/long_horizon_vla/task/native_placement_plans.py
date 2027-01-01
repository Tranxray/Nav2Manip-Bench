"""Optional, audit-bound alternatives for joint placement and approach cleanup."""
import hashlib
import json
import math
from pathlib import Path

from shapely.geometry import Point, shape

from long_horizon_vla.task.native_robot_support import ROBOT_SUPPORT_POLICY
from long_horizon_vla.task.native_support_audit import digest


def implementation_digest():
    root = Path(__file__).resolve().parents[3]
    paths = [Path(__file__), Path(__file__).with_name('native_edge_approach.py'),
             Path(__file__).with_name('native_approach_barriers.py'),
             root / 'scripts/build_momanip_placement_plans.py']
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def eligible_plan_rows(report):
    """Only revisit supports that passed geometry/semantics before robot review."""
    allowed = set(report['allowed_support_ids'])
    return [p for p in report['patches'] if p['patch_id'] in allowed or
            (p.get('pre_robot_center_regions') and
             p.get('reasons') == ['no_sampled_safe_route_and_grasp_potential'])]


def effective_support_regions(report, plans):
    regions = {p['patch_id']:p['reference_center_regions'] for p in report['patches']
               if p['patch_id'] in report['allowed_support_ids']}
    eligible = {p['patch_id'] for p in eligible_plan_rows(report)}
    if set(plans) - eligible:
        raise ValueError('Placement plans cannot override a geometric or semantic rejection')
    for pid, alternatives in plans.items():
        regions.pop(pid, None)
        values = [r for plan in alternatives for r in plan['reference_center_regions']]
        if values:
            regions[pid] = values
    return regions


def load_placement_plans(path, report):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if (data['audit_id'] != report['audit_id'] or
            data['implementation_digest'] != implementation_digest() or
            data['digest'] != digest({k: v for k, v in data.items() if k != 'digest'})):
        raise ValueError('Placement alternatives are stale; rebuild their review')
    return data['patches']


def point_options(plans, xy):
    """Return all covering route/cleanup alternatives; do not prefer fewer removals."""
    point = Point(xy)
    found = []
    for plan in plans:
        screen = plan['robot_screen']
        indices = set()
        for coverage in screen['coverage']:
            if shape(coverage['polygon']).distance(point) <= ROBOT_SUPPORT_POLICY['witness_lookup_tolerance_m']:
                indices.add(coverage['witness_index'])
        for index in sorted(indices):
            found.append(dict(plan_id=plan['plan_id'], witness_index=index,
                              witness=screen['witnesses'][index],
                              removed_surface=plan['removed_surface'],
                              removed_approach=plan['removed_approach']))
    return found


def option_score(option, xy):
    """Rank geometric operating margin and reach, never the removal count."""
    w = option['witness']
    dx, dy = xy[0]-w['stand_xy'][0], xy[1]-w['stand_xy'][1]
    c, s = math.cos(w['yaw_rad']), math.sin(w['yaw_rad'])
    return (abs(dx*c+dy*s-.65) + .8*abs(-dx*s+dy*c)
            + .3*max(0., .10-w.get('navigation_translation_margin_m', 0.))
            + (.5 if w.get('navigation_translation_margin_m', 0.) < .04 else 0.)
            + (0. if w.get('approach_kind') == 'support_edge' else 100.))
