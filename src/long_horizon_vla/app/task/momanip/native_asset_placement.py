"""Asset-specific native placement geometry and isolated MuJoCo drop checks.

The broad phase uses the convex XY projection of the actual runtime colliders.
It is conservative for concave objects. Physics uses the compound colliders,
and local USD triangles individually extruded into thin convex prisms: never a
convex hull of an entire piece of furniture. No production scene is modified.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np
import shapely
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Polygon, box, shape

from .native_support_surfaces import conservative_union, polygons


def rotation(yaw):
    return Rotation.from_euler("z", yaw, degrees=True).as_matrix()


@dataclass
class PlacementAsset:
    object_id: str
    name: str
    mjcf_path: str
    body_name: str
    vertices: np.ndarray
    triangles: np.ndarray
    pivot: np.ndarray
    dimensions: np.ndarray
    mass: float
    metadata_dimensions: tuple

    def footprint(self, yaw):
        xyz = (self.vertices - self.pivot) @ rotation(yaw).T
        return MultiPoint(xyz[:, :2]).convex_hull

    def payload(self):
        return {
            "object_id": self.object_id,
            "name": self.name,
            "mjcf_path": self.mjcf_path,
            "body_name": self.body_name,
            "dimensions_m": self.dimensions.tolist(),
            "metadata_dimensions_m": list(self.metadata_dimensions),
            "mass_kg": self.mass,
            "pivot_local": self.pivot.tolist(),
            "collision_triangles_local": self.triangles.reshape(-1, 3).tolist(),
            "footprint_method": "runtime_collision_xy_convex_hull",
            "collision_model": "asset_runtime_compound_meshes",
        }


def read_asset(spec) -> PlacementAsset:
    """Use compiled mesh scales/poses, including MuJoCo's mesh recentering."""
    model = mujoco.MjModel.from_xml_path(str(spec.mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    contact_ids = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    roots = {}
    for gid in contact_ids:
        bid = int(model.geom_bodyid[gid])
        while model.body_parentid[bid] != 0:
            bid = int(model.body_parentid[bid])
        roots.setdefault(bid, []).append(gid)
    if len(roots) != 1 or model.njnt:
        raise ValueError("Asset must be one rigid collision subtree without joints")
    bid, gids = next(iter(roots.items()))
    origin, frame = data.xpos[bid], data.xmat[bid].reshape(3, 3)
    pieces, vertices = [], []
    for gid in gids:
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("Pilot requires genuine mesh colliders, not box fallback")
        mesh = model.geom_dataid[gid]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[start : start + count].astype(float)
        world = local @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        root = (world - origin) @ frame
        # MuJoCo collides against each mesh's convex hull, not its visual faces.
        hull = ConvexHull(root)
        vertices.append(root[hull.vertices])
        pieces.append(root[hull.simplices])
    points = np.concatenate(vertices)
    lo, hi = points.min(axis=0), points.max(axis=0)
    pivot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    if not np.isfinite(points).all() or np.any(hi - lo <= 0):
        raise ValueError("Invalid collision bounds")
    return PlacementAsset(
        spec.object_id,
        spec.object_name_zh,
        str(spec.mjcf_path),
        model.body(bid).name,
        points,
        np.concatenate(pieces),
        pivot,
        hi - lo,
        float(model.body_subtreemass[bid]),
        tuple(spec.dimensions),
    )


def minkowski_obstacle(obstacle, footprint):
    """Dilation by a reflected convex footprint; holes remain outside obstacles."""
    if obstacle.is_empty:
        return Polygon()
    vertices = -np.asarray(footprint.exterior.coords[:-1])
    parts = []
    for polygon in polygons(obstacle):
        for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
            points = np.asarray(tri.exterior.coords[:-1])
            parts.append(
                MultiPoint((points[:, None] + vertices).reshape(-1, 2)).convex_hull
            )
    return conservative_union(parts, obstacle=True)


def erode_by_footprint(support, footprint, margin):
    """Exact configuration-space construction (apart from conservative grid offsets).

    Erode the actual polygon including holes via the Minkowski sum of its
    complement. Testing only footprint vertices would miss holes/concavities.
    """
    support = support.buffer(-margin)
    if support.is_empty:
        return Polygon()
    reach = np.abs(np.asarray(footprint.exterior.coords)).max() + 0.05
    x0, y0, x1, y1 = support.bounds
    frame = box(x0 - 2 * reach, y0 - 2 * reach, x1 + 2 * reach, y1 + 2 * reach)
    forbidden = minkowski_obstacle(frame.difference(support), footprint)
    return support.difference(forbidden)


def asset_center_regions(patch, index, asset, yaw, config):
    footprint = asset.footprint(yaw)
    support = shape(patch["support_polygon"])
    centers = erode_by_footprint(support, footprint, config.edge_margin_m)
    if centers.is_empty:
        return [], "asset_footprint_does_not_fit"
    obstacles, _ = index.projected(
        support.bounds,
        patch["z"] + config.surface_epsilon_m,
        patch["z"] + float(asset.dimensions[2]) + config.overhead_margin_m,
    )
    if not obstacles.is_empty:
        forbidden = minkowski_obstacle(
            obstacles.buffer(config.obstacle_margin_m), footprint
        )
        centers = centers.difference(forbidden)
    regions = sorted(
        (p for p in polygons(centers) if p.area >= config.min_center_region_area_m2),
        key=lambda p: (*p.bounds, p.area),
    )
    return regions, None if regions else "asset_obstructed_or_low_clearance"


def local_triangles(index, center, half_extent, z_min, z_max):
    lower = np.array([center[0] - half_extent, center[1] - half_extent, z_min])
    upper = np.array([center[0] + half_extent, center[1] + half_extent, z_max])
    result, owners = [], []
    hit = np.all(index.maxs >= lower, axis=1) & np.all(index.mins <= upper, axis=1)
    for i in np.flatnonzero(hit):
        lo, hi = index.bounds[i]
        selected = index.meshes[i].triangles[
            np.all(hi >= lower, axis=1) & np.all(lo <= upper, axis=1)
        ]
        result.extend(selected)
        owners.extend([index.meshes[i].instance_path] * len(selected))
    return np.asarray(result), owners


def native_convex_faces(triangles, owners, *, merge_coplanar=False):
    """Merge only coplanar faces whose union is exactly one convex polygon.

    No curved surface, hole, disconnected component or concavity is convexified.
    Plane grouping is a candidate lookup; all vertices must additionally agree
    with the representative plane within 0.1 micrometre before a merge is used.
    """
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    if len(triangles) != len(owners):
        raise ValueError("Triangle ownership count mismatch")
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.flatnonzero(lengths >= 1e-10)
    if not len(valid):
        return
    if not merge_coplanar:
        for i in valid:
            yield int(i), triangles[i], normals[i] / lengths[i], owners[i]
        return
    normals = normals[valid] / lengths[valid, None]
    axes = np.abs(normals).argmax(axis=1)
    normals *= np.where(normals[np.arange(len(valid)), axes] < 0, -1, 1)[:, None]
    distances = np.einsum("ij,ij->i", normals, triangles[valid, 0])
    owner_codes = {}
    codes = np.array(
        [owner_codes.setdefault(owners[i], len(owner_codes)) for i in valid]
    )
    keys = np.column_stack((codes, np.round(normals, 7), np.round(distances, 6)))
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    start = 0
    for count in counts:
        selected = order[start : start + count]
        start += count
        ids = valid[selected]
        first = int(ids[0])
        normal, distance = normals[selected[0]], distances[selected[0]]
        merged = None
        if count > 1 and np.max(np.abs(triangles[ids] @ normal - distance)) <= 1e-7:
            drop = int(np.abs(normal).argmax())
            keep = [axis for axis in range(3) if axis != drop]
            try:
                union = shapely.union_all(shapely.polygons(triangles[ids][:, :, keep]))
                if isinstance(union, Polygon) and not union.interiors:
                    hull = union.convex_hull
                    if hull.equals(union):
                        xy = np.asarray(hull.exterior.coords)[:-1]
                        merged = np.empty((len(xy), 3))
                        merged[:, keep] = xy
                        merged[:, drop] = (distance - xy @ normal[keep]) / normal[drop]
            except shapely.errors.GEOSException:
                pass  # Retain the original faces when exact union is unavailable.
        if merged is not None:
            yield first, merged, normal, owners[first]
        else:
            for local, i in zip(selected, ids, strict=True):
                yield int(i), triangles[i], normals[local], owners[i]


def add_triangle_colliders(
    spec,
    triangles,
    owners,
    offset,
    thickness=0.002,
    *,
    owner_bodies=False,
    contype=1,
    conaffinity=2,
    merge_coplanar=False,
    attachment_batch_size=256,
    balanced_attachments=False,
):
    """Batch-parse exact triangle prisms, preserving holes and ownership.

    MjSpec mesh additions (including the XML parser) become expensive in one
    large spec. Parse bounded chunks and attach them without simplifying the
    geometry. Each source face keeps its original, globally unique name.
    Balanced attachment avoids repeatedly traversing the entire growing world;
    all intermediate frames are identity transforms and retain owner bodies.
    """
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ownership = {}
    bodies = {}
    chunk = 0
    levels = []

    def attach(child):
        if not balanced_attachments:
            spec.attach(child, prefix="", frame=spec.worldbody.add_frame())
            return
        level = 0
        while level < len(levels) and levels[level] is not None:
            earlier = levels[level]
            earlier.attach(child, prefix="", frame=earlier.worldbody.add_frame())
            child, levels[level] = earlier, None
            level += 1
        if level == len(levels):
            levels.append(child)
        else:
            levels[level] = child

    for i, face, normal, owner in native_convex_faces(
        triangles, owners, merge_coplanar=merge_coplanar
    ):
        normal = normal * (thickness / 2)
        points = np.vstack([face + normal, face - normal]) - offset
        name = f"native_triangle_{i}"
        # Shift each prism near its local origin for robust tiny-mesh compilation.
        center = points.mean(axis=0)
        ET.SubElement(
            assets,
            "mesh",
            name=name,
            vertex=" ".join(map(str, (points - center).ravel())),
        )
        parent = world
        if owner_bodies:
            if owner not in bodies:
                bodies[owner] = ET.SubElement(
                    world, "body", name=f"{owner}/native_chunk_{chunk}"
                )
            parent = bodies[owner]
        ET.SubElement(
            parent,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            pos=" ".join(map(str, center)),
            contype=str(contype),
            conaffinity=str(conaffinity),
            friction="0.6 0.005 0.0001",
            condim="4",
            solref="0.004 1",
            solimp="0.99 0.999 0.001 0.5 2",
        )
        ownership[name] = owner
        if len(assets) == attachment_batch_size:
            child = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
            attach(child)
            assets.clear()
            world.clear()
            bodies.clear()
            chunk += 1
    if len(assets):
        child = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        attach(child)
    if balanced_attachments:
        for child in reversed(levels):
            if child is not None:
                spec.attach(child, prefix="", frame=spec.worldbody.add_frame())
    return ownership


def settle_trial(asset, row, patch, index, *, duration=2.5, max_triangles=12000):
    """One sampled pose only; passing never certifies the whole center polygon."""
    started = time.monotonic()
    center = np.asarray(row["example_center_xyz"], dtype=float)
    extent = float(np.linalg.norm(asset.dimensions)) + 0.15
    triangles, owners = local_triangles(
        index,
        center,
        extent,
        center[2] - 0.25,
        center[2] + asset.dimensions[2] + 0.15,
    )
    common = {
        "scope": "one_example_pose",
        "scene_collision": "local_usd_triangle_prisms",
        "scene_triangle_count": len(triangles),
        "triangle_thickness_m": 0.002,
        "surface_material": "rigid",
        "multiccd_enabled": True,
        "mujoco_version": mujoco.__version__,
        "friction": 0.6,
        "soft_material_deformation_validated": False,
        "duration_s": duration,
        "stability_window_s": 0.5,
        "linear_speed_limit_m_s": 0.015,
        "linear_speed_frame": "object_subtree_center_of_mass_world",
        "angular_speed_limit_rad_s": 0.15,
        "drop_clearance_m": 0.01,
    }
    if len(triangles) > max_triangles:
        return {**common, "status": "not_tested", "reason": "local_triangle_budget"}
    spec = mujoco.MjSpec.from_file(asset.mjcf_path)
    for geom in list(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            spec.delete(geom)
        else:
            geom.contype, geom.conaffinity = 2, 1
            geom.friction = [0.6, 0.005, 0.0001]
            geom.condim = 4
            geom.solref = [0.004, 1.0]
            geom.solimp = [0.99, 0.999, 0.001, 0.5, 2]
    body = spec.body(asset.body_name)
    yaw = row["object_yaw_deg"]
    body.pos = -rotation(yaw) @ asset.pivot + [0, 0, 0.01]
    body.quat = Rotation.from_euler("z", yaw, degrees=True).as_quat(scalar_first=True)
    body.add_freejoint(name="native_object_free")
    ownership = add_triangle_colliders(spec, triangles, owners, center)
    spec.option.timestep = 0.002
    spec.option.gravity = [0, 0, -9.81]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 50
    spec.option.noslip_iterations = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    model = spec.compile()
    data = mujoco.MjData(model)
    bid = model.body(asset.body_name).id
    jid = model.joint("native_object_free").id
    adr, dof = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    initial = data.qpos[adr : adr + 7].copy()
    history, poses = [], []
    com_jacobian = np.zeros((3, model.nv))
    minimum_distance = 0.0
    reason = None
    for step in range(round(duration / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            reason = "nonfinite_state"
            break
        if step % 10 == 0:
            # A free joint's translation velocity refers to the asset origin.
            # Measure the rigid object's COM instead: asset origins can lie far
            # outside their collision geometry and amplify rotational jitter.
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_jacSubtreeCom(model, data, com_jacobian, bid)
            history.append(
                (
                    np.linalg.norm(com_jacobian @ data.qvel),
                    np.linalg.norm(data.qvel[dof + 3 : dof + 6]),
                )
            )
            poses.append(
                [
                    float(data.time),
                    *(data.qpos[adr : adr + 3] + center).tolist(),
                    *data.qpos[adr + 3 : adr + 7].tolist(),
                ]
            )
        current_pivot = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ asset.pivot
        if current_pivot[2] < -0.2:
            reason = "fell_below_support"
            break
    mujoco.mj_forward(model, data)
    contacts = set()
    for c in data.contact:
        minimum_distance = min(minimum_distance, float(c.dist))
        for gid in (c.geom1, c.geom2):
            owner = ownership.get(model.geom(gid).name)
            if owner:
                contacts.add(owner)
    final = data.qpos[adr : adr + 7].copy()
    final_rot = Rotation.from_quat(final[3:], scalar_first=True).as_matrix()
    pivot = final[:3] + final_rot @ asset.pivot + center
    tilt = float(np.rad2deg(np.arccos(np.clip(final_rot[2, 2], -1, 1))))
    displacement = float(np.linalg.norm(pivot[:2] - center[:2]))
    speeds = np.asarray(history[-25:])
    stable = len(speeds) >= 25 and bool(
        np.all(speeds[:, 0] < 0.015) and np.all(speeds[:, 1] < 0.15)
    )
    transformed = asset.vertices @ final_rot.T + final[:3] + center
    final_footprint = MultiPoint(transformed[:, :2]).convex_hull
    fits = shape(patch["support_polygon"]).covers(final_footprint)
    warnings = {str(i): int(w.number) for i, w in enumerate(data.warning) if w.number}
    reasons = [reason] if reason else []
    if warnings:
        reasons.append("mujoco_warning")
    if not stable:
        reasons.append("not_settled")
    if patch["instance_path"] not in contacts:
        reasons.append("no_contact_with_intended_support")
    if minimum_distance < -0.003:
        reasons.append("penetration")
    if tilt > 15:
        reasons.append("tipped")
    if displacement > 0.05 or not fits:
        reasons.append("left_placement_surface")
    return {
        **common,
        "status": "passed" if not reasons else "failed",
        "reasons": reasons,
        "settled": stable,
        "window_max_linear_speed_m_s": float(speeds[:, 0].max())
        if len(speeds)
        else None,
        "window_max_angular_speed_rad_s": float(speeds[:, 1].max())
        if len(speeds)
        else None,
        "tilt_deg": tilt,
        "xy_drift_m": displacement,
        "final_min_contact_distance_m": minimum_distance,
        "contact_instances": sorted(contacts),
        "warnings": warnings,
        "initial_body_position_world": (initial[:3] + center).tolist(),
        "initial_body_quaternion_wxyz": initial[3:].tolist(),
        "final_body_position_world": (final[:3] + center).tolist(),
        "final_body_quaternion_wxyz": final[3:].tolist(),
        "final_pivot_world": pivot.tolist(),
        "trajectory": poses,
        "elapsed_s": time.monotonic() - started,
    }
