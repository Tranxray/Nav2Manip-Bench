"""Support contours from the same convex collision surfaces MuJoCo executes."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import unary_union


def _clip_height(vertices, level, keep_above):
    output = []
    if not len(vertices):
        return np.empty((0, 3))
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        inside_a = a[2] >= level if keep_above else a[2] <= level
        inside_b = b[2] >= level if keep_above else b[2] <= level
        if inside_a:
            output.append(a)
        if inside_a != inside_b:
            output.append(a + (b-a) * ((level-a[2]) / (b[2]-a[2])))
    return np.asarray(output)


@lru_cache(maxsize=256)
def _collision_hulls(path, stamp):
    import mujoco
    from scipy.spatial import ConvexHull

    model = mujoco.MjModel.from_xml_path(path)
    if model.njnt:
        raise ValueError('Support contour requires a fixed platform asset')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hulls = []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        kind = model.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            start = model.mesh_vertadr[mid]
            points = model.mesh_vert[start:start + model.mesh_vertnum[mid]]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            from itertools import product
            points = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[g]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            theta = np.arange(128) * (2 * np.pi / 128)
            ring = np.column_stack((np.cos(theta), np.sin(theta))) * model.geom_size[g, 0]
            points = np.vstack([np.column_stack((ring, np.full(128, z)))
                                for z in (-model.geom_size[g, 1], model.geom_size[g, 1])])
        else:
            raise ValueError(f'Unsupported platform collision geom: {kind}')
        points = points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        hull = ConvexHull(points)
        hulls.append((points, hull.simplices, hull.equations))
    return tuple(hulls)


@lru_cache(maxsize=2048)
def _collision_top(path, stamp, height, clearance_height=.5):
    support, blockers = [], []
    for points, simplices, equations in _collision_hulls(path, stamp):
        slab_vertices = []
        for indices, equation in zip(simplices, equations):
            triangle = points[indices]
            # Clip sloped/large triangles to the allowed height slab. Testing
            # only whole triangles loses valid patches; projecting a whole
            # overhanging triangle erases unrelated support below it.
            if equation[2] > np.cos(np.deg2rad(15)):
                patch = _clip_height(_clip_height(triangle, height-.015, True), height+.015, False)
                if len(patch) >= 3:
                    polygon = Polygon(patch[:, :2])
                    if polygon.area > 1e-10:
                        support.append(polygon)
            if clearance_height > .01501:
                patch = _clip_height(
                    _clip_height(triangle, height+.01501, True),
                    height+clearance_height, False,
                )
                slab_vertices.extend(patch)
        # Project the clipped solid, including cross-sections of tall posts.
        # Projecting only nonvertical faces misses a post spanning the slab.
        if len(slab_vertices) >= 3:
            polygon = MultiPoint(np.asarray(slab_vertices)[:, :2]).convex_hull
            if polygon.area > 1e-10:
                blockers.append(polygon)
    result = unary_union(support)
    if result.is_empty or not result.is_valid or result.area < 1e-5:
        raise ValueError('No usable collision support at the annotated height')
    if blockers:
        result = result.difference(unary_union(blockers))
    # Join numerical seams between coplanar hull triangles; do not close holes.
    result = result.buffer(1e-7).buffer(-1e-7)
    return result


def support_contour(spec, *, clearance_height=.5):
    """Support with free space up to the requested height above the surface.

    Zero returns physical support alone. Placement callers provide the object's
    vertical span plus its spawn clearance; robot access is checked separately.
    """
    if not np.isfinite(clearance_height) or clearance_height < 0:
        raise ValueError('Support clearance height must be finite and nonnegative')
    if not spec.mjcf_path or spec.surface_local_z is None:
        raise ValueError('Support contour needs an MJCF and annotated local height')
    path = Path(spec.mjcf_path).resolve()
    polygon = _collision_top(str(path), path.stat().st_mtime_ns,
                             float(spec.surface_local_z), float(clearance_height))
    center = np.asarray(spec.geometry_center or (0., 0., 0.))[:2]
    center = center + np.asarray(spec.surface_local_center_xy or (0., 0.))
    return affinity.translate(polygon, xoff=-center[0], yoff=-center[1])


def footprint_fits(contour, point, lower, upper, margin):
    """The full conservative oriented-footprint rectangle must be supported."""
    point, lower, upper = np.asarray(point), np.asarray(lower), np.asarray(upper)
    footprint = box(*(point + lower), *(point + upper))
    return contour.buffer(-float(margin)).covers(footprint)


def _rectangle_center_region(safe, lower, upper):
    """Centers whose whole footprint rectangle stays inside safe support."""
    from shapely import constrained_delaunay_triangles

    if safe.is_empty:
        return Polygon()
    lower, upper = np.asarray(lower), np.asarray(upper)
    lo, hi = np.asarray(safe.bounds[:2])-lower, np.asarray(safe.bounds[2:])-upper
    if np.any(hi <= lo):
        return Polygon()
    centers = box(*lo, *hi)
    corners = np.array([[lower[0], lower[1]], [lower[0], upper[1]],
                        [upper[0], lower[1]], [upper[0], upper[1]]])
    if safe.equals(safe.convex_hull):
        # Corner containment proves rectangle containment only for convex support.
        for corner in corners:
            centers = centers.intersection(affinity.translate(
                safe, xoff=-corner[0], yoff=-corner[1]))
    else:
        # Each triangle outside support forbids its Minkowski sum with the
        # reflected footprint. This also excludes rectangles bridging holes
        # or concavities even when their four corners happen to be supported.
        outside = box(*safe.bounds).difference(safe)
        blocked = []
        for triangle in constrained_delaunay_triangles(outside).geoms:
            vertices = np.asarray(triangle.exterior.coords)[:3]
            blocked.append(MultiPoint(
                (vertices[:, None, :] - corners[None, :, :]).reshape(-1, 2)
            ).convex_hull)
        if blocked:
            centers = centers.difference(unary_union(blocked))
    return centers.buffer(-1e-6)


def contour_candidates(contour, lower, upper, margin, direction, occupied, radius, clearance):
    """Propose points along the actual boundary, including concavities and holes."""
    safe = contour.buffer(-float(margin))
    if safe.is_empty:
        return []
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    centers = _rectangle_center_region(safe, lower, upper)
    if centers.is_empty:
        return []
    components = list(centers.geoms) if centers.geom_type == 'MultiPolygon' else [centers]
    proposals = []
    for component in components:
        for ring in [component.exterior, *component.interiors]:
            for t in np.linspace(0, ring.length, max(24, int(ring.length / .035)), endpoint=False):
                point = np.asarray(ring.interpolate(t).coords[0])
                # Approach the local edge from outside. A center-to-point
                # vector is only a normal on a circle: on a long rectangular
                # edge it incorrectly removes otherwise usable end sections.
                delta = min(.001, ring.length / 1000)
                before = np.asarray(ring.interpolate((t-delta) % ring.length).coords[0])
                after = np.asarray(ring.interpolate((t+delta) % ring.length).coords[0])
                tangent = after - before
                length = float(np.linalg.norm(tangent))
                if length < 1e-10:
                    continue
                normal = np.array([tangent[1], -tangent[0]]) / length
                if component.covers(Point(point + normal * 1e-5)):
                    normal = -normal
                if float(np.dot(normal, direction)) < .4:
                    continue
                if not safe.covers(box(*(point + lower), *(point + upper))):
                    continue
                if any(np.linalg.norm(point-c) < radius+r+clearance-1e-9 for c, r in occupied):
                    continue
                proposals.append(point)
    lateral = np.array([-direction[1], direction[0]])
    return sorted(proposals, key=lambda p: (-float(p @ direction), float(p @ lateral)))
