"""Offline discovery of native USD support surfaces; no simulation assets are changed.

Polygons describe admissible *object centers* for a stated cylindrical envelope,
not object-specific stability or robot reachability. USD is an optional dependency.
"""

from __future__ import annotations

import re
import hashlib
from dataclasses import asdict, dataclass
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPoint, Polygon, mapping

RIGID_CATEGORIES = frozenset(
    {
        "table",
        "dining_table",
        "desk",
        "cabinet",
        "shelf",
        "night_stand",
        "bench",
        "stool",
        "counter",
        "countertop",
        "other_furniture",
    }
)
SOFT_CATEGORIES = frozenset({"bed", "sofa", "couch", "chair", "bedding", "cushion"})
# Unknown and fixture surfaces are inventoried separately, never silently approved.
REVIEW_CATEGORIES = frozenset(
    {
        "unknown",
        "storage",
        "washing_machine",
        "electric_appliance",
        "fridge",
        "window",
        "wall",
        "doorsill",
        "basin",
        "bathtub",
        "piano",
        "tablecloth",
        "builtin_oven",
        "microwave",
        "dish_washer",
        "other_cooker",
    }
)


@dataclass(frozen=True)
class DiscoveryConfig:
    min_height_m: float = 0.25
    max_height_m: float = 1.40
    max_slope_deg: float = 5.0
    plane_band_m: float = 0.008
    surface_epsilon_m: float = 0.003
    object_radius_m: float = 0.05
    object_height_m: float = 0.20
    edge_margin_m: float = 0.02
    obstacle_margin_m: float = 0.01
    overhead_margin_m: float = 0.05
    min_patch_area_m2: float = 0.015
    min_center_region_area_m2: float = 0.0025
    sample_spacing_m: float = 0.04
    base_radius_m: float = 0.30
    nearby_floor_distance_m: float = 0.90

    def __post_init__(self):
        positive = (
            self.plane_band_m,
            self.surface_epsilon_m,
            self.object_radius_m,
            self.object_height_m,
            self.min_patch_area_m2,
            self.min_center_region_area_m2,
            self.sample_spacing_m,
            self.base_radius_m,
            self.nearby_floor_distance_m,
        )
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError(
                "lengths, areas and resolution must be positive and finite"
            )
        if not 0 <= self.max_slope_deg < 45:
            raise ValueError("max_slope_deg must be in [0, 45)")
        if not 0 <= self.min_height_m < self.max_height_m:
            raise ValueError("invalid support height interval")
        for x in (self.edge_margin_m, self.obstacle_margin_m, self.overhead_margin_m):
            if not np.isfinite(x) or x < 0:
                raise ValueError("margins must be finite and nonnegative")


@dataclass
class MeshGeometry:
    prim_path: str
    instance_path: str
    category: str
    triangles: np.ndarray
    winding_sign: float = 1.0
    # Mesh-local geometry identifies reviewed assets despite scene transforms
    # and instance renaming. It does not replace the original category label.
    asset_part_digest: str | None = None

    @property
    def instance(self):
        return self.instance_path.rsplit("/", 1)[-1]


def stage_integrity(stage):
    """Do not call missing/unsupported geometry empty, collision-free space."""
    from pxr import Usd

    unsupported_types = {
        "PointInstancer",
        "Sphere",
        "Cylinder",
        "Cone",
        "Capsule",
        "BasisCurves",
        "NurbsCurves",
        "NurbsPatch",
        "Points",
    }
    unsupported = [
        {"path": str(p.GetPath()), "type": p.GetTypeName()}
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if p.GetTypeName() in unsupported_types
    ]
    errors = [str(e) for e in stage.GetCompositionErrors()]
    return {
        "composition_errors": errors,
        "unsupported_primitives": unsupported,
        "geometry_source_complete": not errors and not unsupported,
    }


def audit_source(scene_dir: Path):
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene_file(scene_dir, 'usd')))
    if stage is None:
        raise ValueError(f"Cannot open USD stage: {scene_dir}")
    return stage_integrity(stage)


def read_usd_geometry(path: Path) -> tuple[list[MeshGeometry], dict]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Cannot open USD stage: {path}")
    unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    axis = str(UsdGeom.GetStageUpAxis(stage))
    if axis != "Z":
        raise ValueError(f"Expected Astra Z-up stage, got {axis}: {path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    records = []
    skipped = {"invisible": 0, "non_surface_purpose": 0, "empty": 0}
    # TraverseInstanceProxies preserves composed transforms for instanceable assets.
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        is_cube = prim.IsA(UsdGeom.Cube)
        if not prim.IsA(UsdGeom.Mesh) and not is_cube:
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            skipped["invisible"] += 1
            continue
        if imageable.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            skipped["non_surface_purpose"] += 1
            continue
        if is_cube:
            cube = UsdGeom.Cube(prim)
            size = float(cube.GetSizeAttr().Get())
            if not np.isfinite(size) or size <= 0:
                raise ValueError(f"Invalid USD cube size: {prim.GetPath()}")
            vertices = (
                np.asarray(
                    [
                        [x, y, z]
                        for x in (-0.5, 0.5)
                        for y in (-0.5, 0.5)
                        for z in (-0.5, 0.5)
                    ]
                )
                * size
            )
            faces = np.asarray(
                [
                    [0, 1, 3],
                    [0, 3, 2],
                    [4, 6, 7],
                    [4, 7, 5],
                    [0, 4, 5],
                    [0, 5, 1],
                    [2, 3, 7],
                    [2, 7, 6],
                    [0, 2, 6],
                    [0, 6, 4],
                    [1, 5, 7],
                    [1, 7, 3],
                ],
                dtype=np.int64,
            )
            counts, indices, holes = np.full(12, 3), faces.ravel(), set()
            orientation = cube.GetOrientationAttr().Get()
        else:
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            holes = set(mesh.GetHoleIndicesAttr().Get() or [])
            orientation = mesh.GetOrientationAttr().Get()
        if vertices.size == 0 or counts.size == 0:
            skipped["empty"] += 1
            continue
        if (
            counts.sum() != len(indices)
            or indices.min() < 0
            or indices.max() >= len(vertices)
        ):
            raise ValueError(f"Invalid face topology: {prim.GetPath()}")
        if np.all(counts == 3) and not holes:
            faces = indices.reshape(-1, 3)
        else:
            # USD polygons are tessellated in their plane; concave n-gons need
            # constrained triangulation, never a fan that bridges their holes.
            faces = []
            offset = 0
            for face_id, count in enumerate(counts):
                face = indices[offset : offset + count]
                offset += count
                if face_id in holes or count < 3:
                    continue
                if count == 3:
                    faces.append(face)
                else:
                    from scipy.spatial import cKDTree

                    points = vertices[face]
                    normal = np.cross(points[1] - points[0], points[2] - points[0])
                    keep = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
                    poly = Polygon(points[:, keep])
                    if not poly.is_valid or poly.area < 1e-12:
                        continue
                    from shapely.ops import triangulate

                    tree = cKDTree(points[:, keep])
                    for tri in triangulate(poly):
                        if not poly.covers(tri):
                            continue
                        idx = tree.query(np.asarray(tri.exterior.coords)[:3])[1]
                        out = face[idx]
                        if (
                            np.dot(
                                np.cross(
                                    vertices[out[1]] - vertices[out[0]],
                                    vertices[out[2]] - vertices[out[0]],
                                ),
                                normal,
                            )
                            < 0
                        ):
                            out = out[::-1]
                        faces.append(out)
            faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        asset_hash = hashlib.sha256()
        asset_hash.update(np.asarray(vertices, dtype='<f8').tobytes())
        asset_hash.update(np.asarray(faces, dtype='<i8').tobytes())
        world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        vertices = (vertices @ world[:3, :3] + world[3, :3]) * unit
        path_parts = str(prim.GetPath()).split("/")
        if len(path_parts) < 5 or path_parts[2] not in {"Meshes", "Rendering"}:
            if not is_cube:
                raise ValueError(f"Unrecognized Astra instance path: {prim.GetPath()}")
            instance_path, category = str(prim.GetPath()), "unknown"
        else:
            instance_path = "/".join(path_parts[:5])
            category = re.sub(r"(_\d+)+$", "", path_parts[4]).lower()
        winding = -1.0 if orientation == "leftHanded" else 1.0
        winding *= np.sign(np.linalg.det(world[:3, :3]))
        records.append(
            MeshGeometry(
                str(prim.GetPath()), instance_path, category, vertices[faces], winding,
                asset_hash.hexdigest(),
            )
        )
    return records, {
        "meters_per_unit": unit,
        "up_axis": axis,
        "mesh_count": len(records),
        "skipped_meshes": skipped,
        "triangle_count": sum(len(m.triangles) for m in records),
        **stage_integrity(stage),
    }


def polygons(geometry):
    if isinstance(geometry, Polygon):
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def conservative_union(geometries, *, obstacle):
    """Integer overlay with a conservative offset; retain collapsed obstacles.

    Floating GEOS overlay can silently drop an overhead shelf (see the real
    0117 regression fixture). Integer Clipper avoids that overlay operation.
    Inputs are convex triangle projections, never arbitrary polygons with holes.
    The 2 mm offset adds a conservative allowance for the 0.1 mm grid
    and the bounded-depth hierarchy. Holes stay attached to their shells.
    """
    import pyclipper
    from shapely.geometry import MultiPolygon

    scale = 10_000
    closed, collapsed = [], []
    seen = set()
    geometries = np.asarray(geometries, dtype=object)
    coordinates = shapely.get_coordinates(geometries)
    if not np.isfinite(coordinates).all() or (
        coordinates.size and np.abs(coordinates).max() > 1e6
    ):
        raise ValueError("Non-finite or out-of-range geometry coordinates")
    coordinates = np.rint(coordinates * scale).astype(np.int64)
    counts = shapely.get_num_coordinates(geometries)
    boundaries = np.concatenate([[0], np.cumsum(counts)])
    for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        if begin == end:
            continue
        path = coordinates[begin:end].tolist()
        key = tuple(sorted(set(map(tuple, path))))
        if key in seen:
            continue
        seen.add(key)
        if len(path) >= 3 and abs(pyclipper.Area(path)) > 0:
            if not pyclipper.Orientation(path):
                path.reverse()
            closed.append(path)
        elif obstacle:
            collapsed.append(list(key))
    offset = pyclipper.PyclipperOffset(arc_tolerance=0.25)
    prebuffered = False
    if closed:
        # Keep complete polygon sets together: flattening intermediate holes
        # across batches can turn an isolated negative ring into a filled shell.
        def dissolve(paths):
            pc = pyclipper.Pyclipper()
            pc.AddPaths(paths, pyclipper.PT_SUBJECT, True)
            return pc.Execute(
                pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO
            )

        groups = []
        for start in range(0, len(closed), 256):
            paths = dissolve(closed[start : start + 256])
            if obstacle:
                early = pyclipper.PyclipperOffset(arc_tolerance=0.25)
                early.AddPaths(paths, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
                paths = early.Execute(10)
                prebuffered = True
            if paths:
                groups.append(paths)
        if len(groups) > 65536:
            raise ValueError("Overlay exceeds the supported 16-level union depth")
        while len(groups) > 1:
            groups = [
                dissolve(groups[i] + groups[i + 1])
                if i + 1 < len(groups)
                else groups[i]
                for i in range(0, len(groups), 2)
            ]
        if groups:
            offset.AddPaths(groups[0], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    if not closed and not collapsed:
        return GeometryCollection()
    padded = (
        offset.Execute((10 if prebuffered else 20) if obstacle else -20)
        if closed
        else []
    )
    # Offset degenerate triangle projections in bounded batches too. Feeding
    # thousands of overlapping short lines into one offset has quadratic cost.
    for start in range(0, len(collapsed), 256):
        line_offset = pyclipper.PyclipperOffset(arc_tolerance=0.25)
        for line in collapsed[start : start + 256]:
            line_offset.AddPath(line, pyclipper.JT_ROUND, pyclipper.ET_OPENROUND)
        padded.extend(line_offset.Execute(20))
    if not padded:
        return GeometryCollection()
    clipper = pyclipper.Pyclipper()
    clipper.AddPaths(padded, pyclipper.PT_SUBJECT, True)
    tree = clipper.Execute2(
        pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO
    )
    result = []

    def visit(node):
        if node.Contour and not node.IsHole:
            shell = np.asarray(node.Contour, dtype=float) / scale
            holes = [
                np.asarray(child.Contour, dtype=float) / scale
                for child in node.Childs
                if child.IsHole
            ]
            polygon = Polygon(shell, holes)
            # Clipper allows a hole to touch its shell at a point. Normalize
            # that representation into OGC polygons without filling the hole.
            if polygon.is_valid:
                result.append(polygon)
            else:
                result.extend(polygons(shapely.make_valid(polygon)))
        for child in node.Childs:
            visit(child)

    visit(tree)
    return MultiPolygon(result) if result else GeometryCollection()


def horizontal_patches(meshes: list[MeshGeometry], config: DiscoveryConfig):
    """Yield bounded-height connected patches, preserving holes and mesh identity."""
    groups = {}
    for mesh in meshes:
        if mesh.category not in RIGID_CATEGORIES | SOFT_CATEGORIES | REVIEW_CATEGORIES:
            continue
        t = mesh.triangles
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * mesh.winding_sign
        norm = np.linalg.norm(normal, axis=1)
        lo, hi = t[:, :, 2].min(axis=1), t[:, :, 2].max(axis=1)
        valid = (
            (normal[:, 2] >= np.cos(np.deg2rad(config.max_slope_deg)) * norm)
            & (norm > 1e-10)
            & (lo >= config.min_height_m)
            & (hi <= config.max_height_m)
            & (hi - lo <= config.plane_band_m)
        )
        if valid.any():
            groups.setdefault((mesh.instance_path, mesh.category), []).append(
                (t[valid], mesh.prim_path)
            )
    for (instance, category), entries in sorted(groups.items()):
        triangles = np.concatenate([t for t, _ in entries])
        ids = np.concatenate(
            [np.full(len(t), i, dtype=int) for i, (t, _) in enumerate(entries)]
        )
        order = np.argsort(triangles[:, :, 2].min(axis=1), kind="stable")
        triangles, ids = triangles[order], ids[order]
        lo, hi = triangles[:, :, 2].min(axis=1), triangles[:, :, 2].max(axis=1)
        start = 0
        while start < len(triangles):
            end = start + 1
            top = hi[start]
            while (
                end < len(triangles)
                and max(top, hi[end]) - lo[start] <= config.plane_band_m
            ):
                top = max(top, hi[end])
                end += 1
            batch = triangles[start:end]
            geometry = conservative_union(
                shapely.polygons(batch[:, :, :2]), obstacle=False
            )
            for patch in polygons(geometry):
                if patch.area >= config.min_patch_area_m2:
                    # Use the complete band's upper bound: slightly conservative
                    # for sloping patches; flatness/stability still needs physics.
                    yield {
                        "instance_path": instance,
                        "instance": instance.rsplit("/", 1)[-1],
                        "category": category,
                        "z": float(top),
                        "z_min": float(lo[start]),
                        "support": patch,
                        "mesh_paths": sorted({entries[i][1] for i in ids[start:end]}),
                    }
            start = end


def clip_polygon_z(vertices, height, above):
    result = []
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)]
        ia, ib = (
            (a[2] >= height, b[2] >= height)
            if above
            else (a[2] <= height, b[2] <= height)
        )
        if ia:
            result.append(a)
        if ia != ib:
            result.append(a + (b - a) * ((height - a[2]) / (b[2] - a[2])))
    return np.asarray(result)


class ObstacleIndex:
    """Per-mesh broadphase; triangles are clipped to the object's vertical slab."""

    def __init__(self, meshes):
        self.meshes = [m for m in meshes if len(m.triangles)]
        self.bounds = [
            (m.triangles.min(axis=1), m.triangles.max(axis=1)) for m in self.meshes
        ]
        self.mins = np.asarray([lo.min(axis=0) for lo, hi in self.bounds])
        self.maxs = np.asarray([hi.max(axis=0) for lo, hi in self.bounds])

    def excluding_instances(self, removed):
        """Share immutable mesh bounds when probing a limited removal set."""
        removed = set(removed)
        selected = [
            i for i, mesh in enumerate(self.meshes) if mesh.instance_path not in removed
        ]
        subset = object.__new__(type(self))
        subset.meshes = [self.meshes[i] for i in selected]
        subset.bounds = [self.bounds[i] for i in selected]
        subset.mins = self.mins[selected]
        subset.maxs = self.maxs[selected]
        return subset

    def projected(self, bounds, bottom, top):
        if not self.meshes:
            return GeometryCollection(), []
        xmin, ymin, xmax, ymax = bounds
        lower, upper = np.array([xmin, ymin, bottom]), np.array([xmax, ymax, top])
        hit = np.all(self.maxs >= lower, axis=1) & np.all(self.mins <= upper, axis=1)
        geometries, paths = [], []
        for idx in np.flatnonzero(hit):
            lo, hi = self.bounds[idx]
            take = np.all(hi >= lower, axis=1) & np.all(lo <= upper, axis=1)
            tris = self.meshes[idx].triangles[take]
            if not len(tris):
                continue
            full = (tris[:, :, 2].min(axis=1) >= bottom) & (
                tris[:, :, 2].max(axis=1) <= top
            )
            if full.any():
                t = tris[full, :, :2]
                cross = np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
                if (cross > 1e-12).any():
                    geometries.extend(shapely.polygons(t[cross > 1e-12]))
                for tri in t[cross <= 1e-12]:
                    geometries.append(MultiPoint(tri).convex_hull)
            for tri in tris[~full]:
                clipped = clip_polygon_z(tri, bottom, True)
                if len(clipped):
                    clipped = clip_polygon_z(clipped, top, False)
                if len(clipped):
                    geometries.append(MultiPoint(clipped[:, :2]).convex_hull)
            paths.append(self.meshes[idx].prim_path)
        if not geometries:
            return GeometryCollection(), paths
        result = conservative_union(geometries, obstacle=True)
        return result, paths


def filter_patch(patch, index: ObstacleIndex, config: DiscoveryConfig):
    surface = patch["support"]
    inset = (config.object_radius_m + config.edge_margin_m) / np.cos(np.pi / 64)
    center = surface.buffer(-inset, quad_segs=16)
    if center.is_empty:
        return [], "insufficient_footprint", 0
    obstacle, paths = index.projected(
        surface.bounds,
        patch["z"] + config.surface_epsilon_m,
        patch["z"] + config.object_height_m + config.overhead_margin_m,
    )
    if not obstacle.is_empty:
        # A circular buffer approximated by segments must circumscribe the
        # requested clearance (ordinary inscribed buffers under-clear corners).
        radius = (config.object_radius_m + config.obstacle_margin_m) / np.cos(
            np.pi / 64
        )
        center = center.difference(obstacle.buffer(radius, quad_segs=16))
    center_components = list(polygons(center))
    regions = sorted(
        (p for p in center_components if p.area >= config.min_center_region_area_m2),
        key=lambda p: (*p.bounds, p.area),
    )
    reason = None
    if not regions:
        reason = (
            "insufficient_center_region_area"
            if any(p.area > 0 for p in center_components)
            else "occupied_or_low_clearance"
        )
    return regions, reason, len(paths)


def sample_region(region, spacing):
    x0, y0, x1, y1 = region.bounds
    xx, yy = np.meshgrid(
        np.arange(x0, x1 + spacing / 2, spacing),
        np.arange(y0, y1 + spacing / 2, spacing),
    )
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    xy = xy[shapely.contains_xy(region, xy[:, 0], xy[:, 1])]
    p = region.representative_point()
    return np.vstack([xy, [p.x, p.y]])


def floor_candidates(scene_dir: Path, config):
    """Only a proximity hint, not a navigation/IK feasibility decision."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    path = scene_file(scene_dir, 'freemap')
    grid = np.load(path)
    xs, ys, free = grid[0, 1:], grid[1:, 0], grid[1:, 1:] == 1
    dx, dy = np.abs(np.diff(xs)), np.abs(np.diff(ys))
    if not (
        len(dx)
        and len(dy)
        and np.allclose(dx, dx[0], atol=1e-5)
        and np.allclose(dy, dy[0], atol=1e-5)
        and dx[0] > 0
        and dy[0] > 0
    ):
        raise ValueError(f"Non-uniform freemap coordinates: {path}")
    # Padding treats the outside as blocked; subtract half-cell diagonal because
    # EDT measures center distance, not distance to occupied cell boundaries.
    distance = distance_transform_edt(np.pad(free, 1), sampling=(dy[0], dx[0]))[
        1:-1, 1:-1
    ]
    valid = free & (distance >= config.base_radius_m + np.hypot(dx[0], dy[0]) / 2)
    row, col = np.nonzero(valid)
    xy = np.column_stack([xs[col], ys[row]])
    return cKDTree(xy) if len(xy) else None, xy


def discover_scene(scene_dir: Path, config: DiscoveryConfig):
    import json
    import time
    from collections import Counter

    started = time.time()
    meshes, source = read_usd_geometry(
        scene_file(scene_dir, 'usd')
    )
    index = ObstacleIndex(meshes)
    graph_path = scene_dir / "SceneGraph" / "object_dict.json"
    graph = json.loads(graph_path.read_text()) if graph_path.exists() else {}
    tree, floor_xy = floor_candidates(scene_dir, config)
    patches, regions, rejected = [], [], Counter()
    for candidate in horizontal_patches(meshes, config):
        patch_id = f"s{len(patches):04d}"
        good, reason, obstacle_count = filter_patch(candidate, index, config)
        category = candidate["category"]
        tier = (
            "rigid_candidate"
            if category in RIGID_CATEGORIES
            else (
                "soft_or_seating_review"
                if category in SOFT_CATEGORIES
                else "semantic_review"
            )
        )
        row = {k: v for k, v in candidate.items() if k != "support"}
        row.update(
            patch_id=patch_id,
            room=graph.get(candidate["instance"] + "/Meshes", {}).get("room"),
            tier=tier,
            support_polygon=mapping(candidate["support"]),
            support_area_m2=candidate["support"].area,
            rejection=reason,
            nearby_obstacle_mesh_count=obstacle_count,
            region_ids=[],
        )
        if reason:
            rejected[reason] += 1
        for region in good:
            samples = sample_region(region, config.sample_spacing_m)
            distances, nearest = (
                tree.query(samples)
                if tree is not None
                else (np.full(len(samples), np.inf), np.zeros(len(samples), dtype=int))
            )
            best = int(np.argmin(distances))
            nearby = distances <= config.nearby_floor_distance_m
            rid = f"r{len(regions):04d}"
            row["region_ids"].append(rid)
            # Distance between two actual feasible centers, never a bounding-box
            # diagonal. A witness is required even for this coarse pair hint.
            a = samples[np.argmax(np.linalg.norm(samples - samples[0], axis=1))]
            b = samples[np.argmax(np.linalg.norm(samples - a, axis=1))]
            pair = (
                np.linalg.norm(a - b)
                >= 2 * config.object_radius_m + 2 * config.edge_margin_m
            )
            regions.append(
                {
                    "region_id": rid,
                    "patch_id": patch_id,
                    "instance": candidate["instance"],
                    "instance_path": candidate["instance_path"],
                    "category": category,
                    "room": row["room"],
                    "tier": tier,
                    "support_z_m": candidate["z"],
                    "center_area_m2": region.area,
                    "center_polygon": mapping(region),
                    "example_center_xyz": [*samples[best].tolist(), candidate["z"]],
                    "nearby_floor_distance_m": float(distances[best])
                    if tree is not None
                    else None,
                    "nearby_floor_xy": floor_xy[nearest[best]].tolist()
                    if tree is not None
                    else None,
                    "sampled_center_count": len(samples),
                    "nearby_floor_center_count": int(nearby.sum()),
                    "access_hint": "nearby_floor_only"
                    if nearby.any()
                    else "no_nearby_floor",
                    "geometry_source_complete": source["geometry_source_complete"],
                    "two_object_witness_xy": [a.tolist(), b.tolist()] if pair else None,
                    "navigation_validated": False,
                    "grasp_validated": False,
                    "physical_support_validated": False,
                }
            )
        patches.append(row)
    manifest = scene_file(scene_dir, 'manifest')
    converted = json.loads(manifest.read_text()) if manifest.exists() else {}
    categories = Counter(m.category for m in meshes)
    excluded = {
        k: v
        for k, v in sorted(categories.items())
        if k not in RIGID_CATEGORIES | SOFT_CATEGORIES | REVIEW_CATEGORIES
    }
    return {
        "schema_version": 1,
        "scene": scene_dir.name,
        "source": source,
        "config": asdict(config),
        "elapsed_s": time.time() - started,
        "collision_model": {
            "navmesh_source": converted.get("statistics", {}).get("navmesh_source"),
            "freemap_obstacle_rectangles": converted.get("statistics", {}).get(
                "freemap_obstacle_rectangles"
            ),
            "native_support_collision_ready": False,
        },
        "excluded_category_mesh_counts": excluded,
        "summary": {
            "patch_count": len(patches),
            "region_count": len(regions),
            "geometry_source_complete": source["geometry_source_complete"],
            "instance_count": len({r["instance_path"] for r in regions}),
            "center_area_m2": sum(r["center_area_m2"] for r in regions),
            "by_tier": dict(Counter(r["tier"] for r in regions)),
            "by_category": dict(Counter(r["category"] for r in regions)),
            "rejections": dict(rejected),
            "rigid_nearby_floor_region_count": sum(
                r["tier"] == "rigid_candidate" and r["nearby_floor_center_count"] > 0
                for r in regions
            ),
            "nearby_floor_region_count": sum(
                r["nearby_floor_center_count"] > 0 for r in regions
            ),
        },
        "overlay_grid_m": 1e-4,
        "overlay_conservative_offset_m": 2e-3,
        "patches": patches,
        "regions": regions,
    }
