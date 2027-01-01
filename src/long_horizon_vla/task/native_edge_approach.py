"""Support-edge approach candidates with overlapping, independently checked coverage."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import affinity
from shapely.geometry import Point, LineString, box, mapping, shape
from shapely.ops import unary_union

from long_horizon_vla.app.task.momanip.native_support_surfaces import polygons
from long_horizon_vla.task.native_robot_support import RobotSupportReviewer, ROBOT_SUPPORT_POLICY


def translation_margin(valid, dx, dy):
    """Lower bound to the boundary of invalid grid cells, from valid cell centers.

    The navigation mask already inflates the robot by a cell half-diagonal,
    so each valid cell certifies its interior. EDT measures center-to-center
    distance; subtract the invalid cell's half-diagonal, not a full diagonal.
    """
    distance = distance_transform_edt(np.pad(valid, 1), sampling=(abs(dy), abs(dx)))[1:-1, 1:-1]
    return np.maximum(0., distance - np.hypot(dx, dy)/2)


def support_edges(patch):
    surface = shape(patch['support_polygon'])
    corners = np.asarray(surface.minimum_rotated_rectangle.exterior.coords)[:4]
    center = np.asarray(surface.centroid.coords[0])
    edges = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        tangent = (b-a) / np.linalg.norm(b-a)
        outward = np.array([-tangent[1], tangent[0]])
        if np.dot(outward, (a+b)/2-center) < 0:
            outward = -outward
        edges.append(dict(a=a.tolist(), b=b.tolist(), outward=outward.tolist()))
    # Stable labels independent of GEOS's rectangle start vertex.
    edges.sort(key=lambda e: float(np.arctan2(e['outward'][1], e['outward'][0])))
    return [dict(e, edge_id=f'edge_{i}') for i, e in enumerate(edges)]


def approach_candidates(patch, edges, nav, seeds=()):
    """Include edge ends/corners and recheck previously safe poses as seeds."""
    center = np.asarray(shape(patch['support_polygon']).centroid.coords[0])
    candidates = []
    for edge in edges:
        a,b,n = (np.asarray(edge[k]) for k in ['a','b','outward'])
        length = np.linalg.norm(b-a)
        count = max(3, int(np.ceil(length/.22))+1)
        for t in np.r_[-.25/length, 0., np.linspace(.08,.92,count), 1., 1.+.25/length]:
            for offset in [.30,.42,.55,.68,.85,1.0]:
                xy = a+(b-a)*t+n*offset
                direction = center-xy if t < 0 or t > 1 else -n
                base = int(np.round(np.arctan2(direction[1],direction[0])*16/(2*np.pi)))
                for step in [0,-1,1]:
                    candidates.append((xy,(base+step)%16,edge,'edge_or_corner'))
    for seed in seeds:
        xy = np.asarray(seed['stand_xy'])
        edge = min(support_edges(patch),key=lambda e:LineString([e['a'],e['b']]).distance(Point(xy)))
        candidates.append((xy,round(seed['yaw_rad']*16/(2*np.pi))%16,edge,'audited_seed'))
    seen = set()
    for xy,yaw_index,edge,source in candidates:
        c,r = int(np.argmin(abs(nav.xs-xy[0]))),int(np.argmin(abs(nav.ys-xy[1])))
        key=(r,c,yaw_index)
        if key not in seen:
            seen.add(key)
            yield r,c,yaw_index,edge,source


class EdgeApproachReviewer(RobotSupportReviewer):
    def workspace(self, z, family):
        """Approximate height-specific reach; missing IK seeds are not holes.

        The hull stays inside the sampled XY bounds. It is a proposal envelope,
        not a certificate for an object's pose or an arm trajectory.
        """
        sampled, ids = super().workspace(z, family)
        return sampled.convex_hull, ids

    def screen_edges(self, patch, regions, index, removed, edges, *,
                     seeds=(), min_translation_margin=.04, tool_extra_margin=.03,
                     workspace_interior_margin=.02, min_coverage_area=.002, min_stand_distance=.25):
        whole = unary_union(regions)
        if whole.is_empty:
            return [], dict(status='no_witness', witnesses=[], coverage=[])
        nav = self.navigation
        lo, bo, hi, to = whole.bounds
        bounds = (lo-1.5, bo-1.5, hi+1.5, to+1.5)
        modes = []
        # Extra tool space and a small interior workspace margin, above the base audit.
        radius = ROBOT_SUPPORT_POLICY['tool_radius_m'] + tool_extra_margin
        for family, offset in [('side', .10), ('top', .18)]:
            workspace, ids = self.workspace(patch['z']+offset, family)
            workspace = workspace.buffer(-workspace_interior_margin)
            if workspace.is_empty:
                continue
            lift = .22 if family == 'top' else 0.
            obstacle, _ = index.projected(bounds, patch['z']+offset+lift-radius, patch['z']+offset+lift+radius)
            descent = None
            if lift:
                descent, _ = index.projected(bounds, patch['z']+offset-radius, patch['z']+offset+lift+radius)
                descent = descent.buffer(radius)
            modes.append((family, workspace, ids, obstacle.buffer(radius), descent))
        witnesses, coverage, accepted = [], [], []
        checked = 0
        masks = {}
        for r,c,yaw_index,edge,source in approach_candidates(patch,edges,nav,seeds):
            yaw = yaw_index*2*np.pi/16
            if yaw_index not in masks:
                valid, _ = nav.state(removed,yaw_index)
                masks[yaw_index] = valid, translation_margin(valid,nav.dx,nav.dy)
            valid, slack = masks[yaw_index]
            checked += 1
            if not valid[r,c] or slack[r,c] < min_translation_margin:
                continue
            xy = np.array([nav.xs[c],nav.ys[r]])
            if shape(patch['support_polygon']).distance(Point(xy)) < min_stand_distance:
                continue
            route = None
            for family, workspace, ids, obstacle, descent in modes:
                # Each stand gets its full coverage. Never subtract an earlier stand.
                reach = affinity.translate(affinity.rotate(workspace,yaw,origin=(0,0),use_radians=True),*xy).intersection(whole)
                if descent is not None:
                    reach = reach.difference(descent)
                origin = Point(xy)
                if reach.is_empty or obstacle.intersects(origin):
                    continue
                parts = []
                for part in polygons(reach):
                    if not obstacle.intersects(unary_union([origin,part]).convex_hull):
                        parts.append(part)
                        continue
                    # Split only when actual retained geometry blocks the corridor.
                    x0,y0,x1,y1 = part.bounds
                    for x in np.arange(np.floor(x0/.05)*.05,x1,.05):
                        for y in np.arange(np.floor(y0/.05)*.05,y1,.05):
                            piece = part.intersection(box(x,y,x+.05,y+.05))
                            if piece.area > 1e-7 and not obstacle.intersects(unary_union([origin,piece]).convex_hull):
                                parts.append(piece)
                kept = unary_union(parts)
                if kept.area < min_coverage_area:
                    continue
                if route is None:
                    route = nav.route(removed,yaw_index,r,c)
                if route is None:
                    break
                wi = len(witnesses)
                witnesses.append(dict(route, family=family, workspace_sample_ids=ids,
                    approach_kind='support_edge', edge_id=edge['edge_id'],
                    edge=edge, candidate_source=source, navigation_translation_margin_m=float(slack[r,c]),
                    tool_extra_margin_m=tool_extra_margin, workspace_interior_margin_m=workspace_interior_margin,
                    reach_model='height_conditioned_sample_hull',
                    role='preprocessing_example_only'))
                coverage.append(dict(witness_index=wi,polygon=mapping(kept)))
                accepted.append(kept)
        result = list(polygons(unary_union(accepted)))
        return result, dict(status='passed' if result else 'no_witness', witnesses=witnesses, coverage=coverage,
            after_area_m2=sum(p.area for p in result), checked_stands=checked,
            coverage_model='overlapping_approximate_reach_envelopes',
            runtime_stand_fixed=False, runtime_grasp_family_fixed=False,
            object_specific_grasp_validated=False, whole_arm_motion_validated=False)


def edge_cleanup_choices(edges, roots, groups, planner, budget, preferred_roots=()):
    """Clear an approach strip and its shoulders, retaining a broad fallback."""
    choices = []
    for edge in edges:
        a,b,n = (np.asarray(edge[k]) for k in ['a','b','outward'])
        line = LineString([a,b])
        selected = [r for r in roots if planner.footprints[r].distance(line) < .95
                    and np.dot(np.asarray(planner.footprints[r].centroid.coords[0])-(a+b)/2,n) > -.15]
        if len(selected) <= budget:
            choices.append((selected, [edge], 'approach_strip'))
    choices.extend([(roots[:budget], edges, 'broad_clearance'), (roots[-budget:], edges, 'broad_clearance'), ([],edges,'surface_only')])
    if len(preferred_roots) <= budget:
        choices.append((list(preferred_roots),edges,'audited_cleanup'))
    merged = {}
    for roots, edges, label in choices:
        key = tuple(sorted(roots))
        entry = merged.setdefault(key, dict(edges={}, label=label))
        entry['edges'].update({e['edge_id']:e for e in edges})
    for roots, entry in merged.items():
        yield list(roots), list(entry['edges'].values()), entry['label']


def qualify_multiple_options(plans, original, *, require_multiple=True):
    """Keep points with two cleanup sets and two stands separated by >=18 cm."""
    by_stand, by_cleanup = {}, {}
    for plan in plans:
        key = tuple(sorted(plan['removed_approach']))
        by_cleanup.setdefault(key, []).extend(shape(p) for p in plan['reference_center_regions'])
        for coverage in plan['robot_screen']['coverage']:
            w = plan['robot_screen']['witnesses'][coverage['witness_index']]
            xy = tuple(w['stand_xy'])
            by_stand.setdefault(xy, []).append(shape(coverage['polygon']))
    stands = [(xy, unary_union(parts)) for xy, parts in by_stand.items()]
    cleanups = [unary_union(parts) for parts in by_cleanup.values()]
    if not require_multiple:
        # Different navigation approaches often share an identical cleanup.
        # Preserve potential reach even when only one safe example was found.
        qualified = original.intersection(unary_union(cleanups))
        multi_cleanup = unary_union([a.intersection(b) for i,a in enumerate(cleanups) for b in cleanups[i+1:]])
        return plans, dict(original_area_m2=original.area, qualified_area_m2=qualified.area,
            min_cleanup_combinations=1 if plans else 0, min_separated_stands=1 if plans else 0,
            stand_separation_m=0., navigation_translation_margin_m=0., tool_extra_margin_m=0.,
            navigation_base_margin_m=ROBOT_SUPPORT_POLICY['navigation_margin_m'],
            tool_radius_m=ROBOT_SUPPORT_POLICY['tool_radius_m'],
            multiple_cleanup_area_m2=multi_cleanup.intersection(qualified).area,
            distinct_stand_count=len(stands), distinct_cleanup_count=len(cleanups),
            retention_policy='potential_reach_with_optional_alternatives',
            withheld_regions=[mapping(p) for p in polygons(original.difference(qualified))],
            reason='no_safe_edge_approach_found' if not plans else 'potential_reach_retained')
    multi_stand = unary_union([a.intersection(b) for i,(xy,a) in enumerate(stands)
        for uv,b in stands[i+1:] if np.linalg.norm(np.asarray(xy)-uv) >= .18])
    multi_cleanup = unary_union([a.intersection(b) for i,a in enumerate(cleanups) for b in cleanups[i+1:]])
    qualified = original.intersection(multi_stand).intersection(multi_cleanup)
    qualified = unary_union([p for p in polygons(qualified) if p.area >= .0004])
    result = []
    for plan in plans:
        regions = unary_union([shape(p) for p in plan['reference_center_regions']]).intersection(qualified)
        if regions.area < 1e-7:
            continue
        coverage = []
        for item in plan['robot_screen']['coverage']:
            part = shape(item['polygon']).intersection(qualified)
            if part.area > 1e-9:
                coverage.append(dict(item, polygon=mapping(part)))
        screen = dict(plan['robot_screen'], coverage=coverage, after_area_m2=regions.area)
        result.append(dict(plan, robot_screen=screen, reference_center_regions=[mapping(p) for p in polygons(regions)]))
    quality = dict(original_area_m2=original.area, qualified_area_m2=qualified.area,
                   min_cleanup_combinations=2, min_separated_stands=2, stand_separation_m=.18,
                   navigation_translation_margin_m=.04, tool_extra_margin_m=.03,
                   withheld_regions=[mapping(p) for p in polygons(original.difference(qualified))],
                   reason='insufficient_multiple_robust_edge_approaches')
    return result, quality
