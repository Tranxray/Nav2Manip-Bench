"""Conservative approach visibility through retained furniture above a support.

The complete vertical band is checked, so a thin high TCP transit slice cannot
justify reaching through a backrest below it. This is an approach proposal test,
not an articulated arm trajectory certificate.
"""
import numpy as np
import shapely
from shapely.geometry import Point, shape, mapping
from shapely.ops import unary_union

from long_horizon_vla.app.task.momanip.native_support_surfaces import polygons

BARRIER_POLICY = dict(schema=1, bottom_above_support_m=.20,
                      top_above_support_m=.65, radius_m=.04,
                      shadow_precision_m=.00001,
                      model='continuous_height_band_visibility')


def visible_region(region, xy, obstacle):
    """Subtract exact planar shadows of buffered obstacles from a coverage."""
    origin = Point(xy)
    beam = region.union(origin).convex_hull
    if not obstacle.intersects(beam):
        return region
    blocker = obstacle.intersection(beam)
    distance = blocker.distance(origin)
    if distance <= 1e-9:
        return region.difference(region)
    corners = np.asarray(beam.exterior.coords)
    factor = 2. + np.linalg.norm(corners-np.asarray(xy), axis=1).max()/distance
    quads = []
    for poly in polygons(blocker):
        for ring in [poly.exterior, *poly.interiors]:
            a = np.asarray(ring.coords)[:-1]
            b = np.roll(a, -1, axis=0)
            far_a = np.asarray(xy)+(a-np.asarray(xy))*factor
            far_b = np.asarray(xy)+(b-np.asarray(xy))*factor
            quads.extend(np.stack([a,b,far_b,far_a], axis=1))
    if not quads:
        return region.difference(blocker)
    shadows = shapely.polygons(np.asarray(quads))
    shadows = shadows[shapely.area(shadows)>1e-12]
    # Adjacent radial wedges have nearly coincident edges. Snap their union to
    # 10 microns, then expand the shadow before simplifying so rounding cannot
    # create visibility through an obstacle. Clip back to the original region.
    eps = BARRIER_POLICY['shadow_precision_m']
    shadow = shapely.union_all([blocker, shapely.union_all(shadows, grid_size=eps)], grid_size=eps)
    kept = region.difference(shadow.buffer(2*eps, quad_segs=1))
    return kept.simplify(eps, preserve_topology=True).intersection(region)


def screen_approach_barriers(plan, patch, clean_index):
    """Check the arm approach band above the 20 cm reference placement object.

    The existing low tool and descent checks still apply. Low armrests below
    this band may be approached from above; tall backs and rails may not be
    bypassed just by passing a thin TCP slice through a gap in their mesh.
    """
    screen = plan['robot_screen']
    region = unary_union([shape(p) for p in plan['reference_center_regions']])
    origins = [Point(w['stand_xy']) for w in screen['witnesses']]
    bounds = unary_union([region, *origins]).buffer(BARRIER_POLICY['radius_m']).bounds
    obstacle, _ = clean_index.projected(bounds,
        patch['z']+BARRIER_POLICY['bottom_above_support_m'],
        patch['z']+BARRIER_POLICY['top_above_support_m'])
    obstacle = obstacle.buffer(BARRIER_POLICY['radius_m'])
    shapely.prepare(obstacle)
    witnesses, coverage, used, cache = [], [], {}, {}
    for item in screen['coverage']:
        old = item['witness_index']
        w = screen['witnesses'][old]
        part = unary_union(list(polygons(shape(item['polygon']))))
        key = (tuple(w['stand_xy']), part.wkb)
        if key not in cache:
            cache[key] = visible_region(part, w['stand_xy'], obstacle)
        kept = unary_union(list(polygons(cache[key])))
        if kept.area <= 1e-9:
            continue
        if old not in used:
            used[old] = len(witnesses)
            witnesses.append(dict(w, approach_barrier_policy=BARRIER_POLICY))
        coverage.append(dict(item, witness_index=used[old], polygon=mapping(kept)))
    if not coverage:
        return None
    region = unary_union([shape(c['polygon']) for c in coverage])
    return dict(plan, reference_center_regions=[mapping(p) for p in polygons(region)],
        robot_screen=dict(screen, witnesses=witnesses, coverage=coverage,
            after_area_m2=region.area, approach_barrier_policy=BARRIER_POLICY))
