"""Conservative XY footprints of the installed static MuJoCo collision world.

Convex mesh geoms remain convex, while rigid flex surfaces retain their holes.
This is an obstacle query, not a certificate for an articulated robot route.
"""
from itertools import product

import mujoco
import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point, box
from shapely.strtree import STRtree


def _static_body(model, bid):
    while bid:
        if model.body_jntnum[bid] or model.body_mocapid[bid] >= 0:
            return False
        bid = int(model.body_parentid[bid])
    return True


class StaticCollisionFootprints:
    _FLEX_CHUNK_SIZE = 65536

    def __init__(self, polygons, heights=None, navigation_zmax=float('inf'), radii=None):
        self.polygons = np.asarray(polygons, dtype=object)
        self.heights = np.asarray(heights if heights is not None else
                                  [[-np.inf, np.inf]]*len(polygons), dtype=float).reshape(-1,2)
        self.tree = STRtree(self.polygons)
        self.radii = np.zeros(len(polygons)) if radii is None else np.asarray(radii,dtype=float)
        self.max_radius = float(self.radii.max(initial=0.))
        self.navigation_zmax = float(navigation_zmax)
        keep = self.heights[:,0]-self.radii <= navigation_zmax
        self.navigation_polygons = self.polygons[keep]
        self.navigation_radii = self.radii[keep]
        self.navigation_tree = STRtree(self.navigation_polygons)

    def clearance(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Invalid static footprint position')
        if not len(self.navigation_polygons):
            return float('inf')
        point = Point(xy)
        indices, distances = self.navigation_tree.query_nearest(point, return_distance=True)
        distance = float(np.min(distances))
        if self.max_radius:
            # A slightly farther triangle with a physical skin can be closer
            # than an unskinned box. Refine every possible nearest contender.
            indices = self.navigation_tree.query(point, predicate='dwithin',
                distance=distance+self.max_radius+1e-12)
        return min((
            -float(self.navigation_polygons[i].boundary.distance(point))
            if self.navigation_polygons[i].contains(point)
            else float(self.navigation_polygons[i].distance(point))
            )-self.navigation_radii[i] for i in indices)

    def clearance_batch(self, xy):
        """Same signed footprint distances as clearance, evaluated in a batch."""
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Invalid static footprint positions')
        result = np.full(len(xy), np.inf)
        if not len(xy) or not len(self.navigation_polygons):
            return result
        points = shapely.points(xy)
        ids, dist = self.navigation_tree.query_nearest(points, return_distance=True)
        if self.max_radius:
            nearest = np.full(len(points), np.inf)
            np.minimum.at(nearest, ids[0], dist)
            ids = self.navigation_tree.query(
                points, predicate='dwithin', distance=nearest+self.max_radius+1e-12)
        pi, gi = ids
        polygons, selected = self.navigation_polygons[gi], points[pi]
        distances = shapely.distance(polygons, selected)
        inside = shapely.contains(polygons, selected)
        distances[inside] = -shapely.distance(
            shapely.boundary(polygons[inside]), selected[inside])
        distances -= self.navigation_radii[gi]
        np.minimum.at(result, pi, distances)
        return result

    def sphere_clearance(self, center, radius):
        """Keep overhead geometry for articulated link queries at its real height."""
        center = np.asarray(center, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius < 0:
            raise ValueError('Invalid static sphere query')
        search = radius+self.max_radius
        ids = self.tree.query(box(*(center[:2]-search), *(center[:2]+search)))
        point = Point(center[:2]); best = float('inf')
        for i in ids:
            lo, hi = self.heights[i]
            dz = max(lo-center[2], center[2]-hi)
            if dz > radius+self.radii[i]:
                continue
            polygon = self.polygons[i]
            dx = -polygon.boundary.distance(point) if polygon.contains(point) else polygon.distance(point)
            distance = np.hypot(max(dx,0),max(dz,0)) + min(max(dx,dz),0)
            best = min(best, float(distance-radius-self.radii[i]))
        return best

    @classmethod
    def from_model(cls, model, data, *, floor_z=.05, navigation_zmax=float('inf')):
        polygons, heights, radii = [], [], []
        def add(vertices, radius=0.):
            if not np.isfinite(vertices).all():
                raise ValueError('Nonfinite static collision vertices')
            if float(vertices[:, 2].max()) + radius <= floor_z:
                return
            polygon = MultiPoint(vertices[:, :2]).convex_hull
            polygons.append(polygon)
            heights.append([float(vertices[:,2].min()), float(vertices[:,2].max())])
            radii.append(radius)

        for gid in range(model.ngeom):
            if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            if not _static_body(model, int(model.geom_bodyid[gid])):
                continue
            kind = model.geom_type[gid]
            name = model.geom(gid).name or ''
            if kind == mujoco.mjtGeom.mjGEOM_PLANE:
                # Only horizontal ground below the existing navigation floor
                # band can be excluded. Unknown planes are not silently ignored.
                normal = data.geom_xmat[gid].reshape(3, 3)[:, 2]
                if abs(normal[2]) > 1-1e-8 and data.geom_xpos[gid, 2] <= floor_z:
                    continue
                raise ValueError(f'Unsupported static plane: {name}')
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mid = model.geom_dataid[gid]
                start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                local = model.mesh_vert[start:start+count]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                local = np.asarray(list(product((-1., 1.), repeat=3))) * model.geom_size[gid]
            else:
                raise ValueError(f'Unsupported static footprint primitive: {name}')
            add(local @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid])
        polygon_chunks = [np.asarray(polygons, dtype=object)]
        height_chunks = [np.asarray(heights, dtype=float).reshape(-1, 2)]
        radius_chunks = [np.asarray(radii, dtype=float)]
        for fid in range(model.nflex):
            if not (model.flex_contype[fid] or model.flex_conaffinity[fid]):
                continue
            start, count = model.flex_vertadr[fid], model.flex_vertnum[fid]
            if not all(_static_body(model, int(bid)) for bid in model.flex_vertbodyid[start:start+count]):
                raise ValueError('Moving flex cannot be registered as static navigation geometry')
            if model.flex_dim[fid] != 2:
                raise ValueError('Only static triangle flex navigation geometry is supported')
            vertices = data.flexvert_xpos[start:start+count]
            begin, count = model.flex_elemdataadr[fid], model.flex_elemnum[fid]
            elements = model.flex_elem[begin:begin+3*count].reshape(-1, 3)
            radius = float(model.flex_radius[fid])
            # Bound temporary GEOS multipoints and NumPy gathers. Keep heights
            # and radii as array blocks instead of millions of Python row views
            # and scalar objects. Triangle order and each exact hull stay intact.
            for offset in range(0, count, cls._FLEX_CHUNK_SIZE):
                triangles = vertices[elements[offset:offset+cls._FLEX_CHUNK_SIZE]]
                zmin = triangles[:,:,2].min(axis=1)
                zmax = triangles[:,:,2].max(axis=1)
                keep = zmax+radius > floor_z
                triangles = triangles[keep]
                polygon_chunks.append(shapely.convex_hull(shapely.multipoints(triangles[:,:,:2])))
                height_chunks.append(np.column_stack((zmin[keep],zmax[keep])))
                radius_chunks.append(np.full(len(triangles),radius))
        return cls(np.concatenate(polygon_chunks), np.concatenate(height_chunks),
                   navigation_zmax, np.concatenate(radius_chunks))


def robot_height_bound(model, base_body, chassis_z, margin=0.):
    """Bound all robot configurations by link lengths, not a chosen nominal pose.

    Horizontal chassis translation/yaw live on the root and do not affect this
    bound. Descendant slide joints must have finite limits; unsupported free
    motion fails closed. Hinge pivot offsets receive their full rotation bound.
    """
    root = model.body(base_body).id
    reach = {root: 0.}
    for bid in range(root+1, model.nbody):
        parent = int(model.body_parentid[bid])
        if parent not in reach:
            continue
        length = float(np.linalg.norm(model.body_pos[bid]))
        for jid in range(model.body_jntadr[bid], model.body_jntadr[bid]+model.body_jntnum[bid]):
            kind = model.jnt_type[jid]
            if kind == mujoco.mjtJoint.mjJNT_SLIDE:
                if not model.jnt_limited[jid]:
                    raise ValueError('Unbounded robot slide joint')
                reference = model.qpos0[model.jnt_qposadr[jid]]
                length += float(np.max(np.abs(model.jnt_range[jid]-reference)))
            elif kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_BALL):
                length += 2*float(np.linalg.norm(model.jnt_pos[jid]))
            else:
                raise ValueError('Unsupported free motion below robot base')
        reach[bid] = reach[parent]+length
    limits = [reach[int(model.geom_bodyid[g])]+np.linalg.norm(model.geom_pos[g])+model.geom_rbound[g]
              for g in range(model.ngeom) if int(model.geom_bodyid[g]) in reach
              and (model.geom_contype[g] or model.geom_conaffinity[g])]
    if not limits:
        raise ValueError('Robot has no collision geometry for height bound')
    return float(chassis_z+max(limits)+margin)


def robot_posture_height_bound(model, data, base_body, chassis_z, *,
                              joint_positions, margin=0.):
    """Height for a 2D navigation proposal in current/nominal travel postures.

    This is NOT an all-articulations collision certificate. Full-height static
    geometry remains in sphere_clearance, and callers must retain articulated
    path and physical collision validation. Projecting the maximum theoretical
    arm reach onto every floor cell falsely blocks travel beneath ceilings.

    geom_rbound encloses each compiled collision geom irrespective of its
    orientation. Mutate only qpos temporarily, restoring derived kinematics too.
    Caller holds the simulator lock.
    """
    root = model.body(base_body).id
    bodies = {root}
    for bid in range(root+1, model.nbody):
        if int(model.body_parentid[bid]) in bodies:
            bodies.add(bid)
    geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    if not geoms:
        raise ValueError('Robot has no collision geometry for posture height')
    saved = data.qpos.copy()
    def height():
        return float(chassis_z-data.xpos[root,2]+np.max(
            data.geom_xpos[geoms,2]+model.geom_rbound[geoms])+margin)
    try:
        mujoco.mj_kinematics(model, data)
        current = height()
        for name, value in joint_positions.items():
            jid = model.joint(name).id
            if model.jnt_type[jid] not in (mujoco.mjtJoint.mjJNT_HINGE,
                                          mujoco.mjtJoint.mjJNT_SLIDE):
                raise ValueError('Navigation posture requires scalar joints')
            if not np.isfinite(value):
                raise ValueError('Nonfinite navigation posture')
            data.qpos[model.jnt_qposadr[jid]] = value
        mujoco.mj_kinematics(model, data)
        return max(current, height())
    finally:
        data.qpos[:] = saved
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
