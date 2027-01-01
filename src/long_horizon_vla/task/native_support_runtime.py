"""Native USD geometry shared by layout sampling and the live MuJoCo world.

The navigation proxy is retained outside the exact local collision coverage.
Inside that coverage proxy columns are replaced, retaining their outside parts. Native
triangles keep furniture body names so existing contact QC can resolve support.
"""

from __future__ import annotations

import json
import hashlib
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import shape

from long_horizon_vla.app.task.momanip.native_asset_placement import (
    add_triangle_colliders,
    read_asset,
)
from long_horizon_vla.app.task.momanip.native_support_surfaces import (
    ObstacleIndex,
    read_usd_geometry,
)
from long_horizon_vla.task.native_support_layout import (
    LayoutAsset,
    NativeLayoutSampler,
    NativeLayoutSamplingError,
)


def install_compiled_native_model(simulator, model):
    """Release registry data bindings before allocating a replacement MjData."""
    from long_horizon_vla.task.native_static_flex_cache import release_static_flex_cache

    from long_horizon_vla.env.momanip_physics import prepare_candidate_sleep

    with simulator.lock:
        # This path supplies a precompiled model instead of calling the normal
        # compiler hook. Apply its shared sleep policy before reset creates data.
        prepare_candidate_sleep(model)
        release_static_flex_cache()
        original = simulator._compile_mujoco_model
        try:
            simulator._compile_mujoco_model = lambda: model
            # reset clears simulator.model/data, but the registry otherwise
            # keeps the old MjData alive through the replacement allocation.
            # Keep instances/configuration; initialize rebinds them normally.
            for store in (*simulator._object_stores(), simulator._sensors):
                for entry in store.values():
                    instance = entry['instance']
                    for field in ('model', 'data'):
                        if hasattr(instance, field):
                            setattr(instance, field, None)
            simulator.reset(reload_world=True)
        finally:
            simulator._compile_mujoco_model = original


class NativeSphereCollision:
    """Broadphase exact triangle surfaces, expanded by the physical prism width.

    Only the existing navigation floor band is omitted. Closed furniture is not
    replaced by a solid AABB: table openings and space above shelves stay free.
    """

    def __init__(self, triangles, *, floor_z=0.05, thickness=0.002):
        from rtree import index

        triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        valid = (
            np.linalg.norm(
                np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                ),
                axis=1,
            )
            >= 1e-10
        )
        self.triangles = triangles[valid & (triangles[:, :, 2].max(axis=1) > floor_z)]
        self.triangles.setflags(write=False)
        self.triangle_mins = self.triangles.min(axis=1)
        self.triangle_maxs = self.triangles.max(axis=1)
        self.half_thickness = thickness / 2
        self.block_size = 256
        props = index.Property(dimension=3)
        starts = np.arange(0, len(self.triangles), self.block_size)
        bounds = (
            np.column_stack(
                (
                    np.minimum.reduceat(self.triangle_mins, starts),
                    np.maximum.reduceat(self.triangle_maxs, starts),
                )
            )
            if len(starts)
            else np.empty((0, 6))
        )
        self.tree = (
            index.Index(
                ((i, tuple(bound), None) for i, bound in enumerate(bounds)),
                properties=props,
            )
            if len(bounds)
            else index.Index(properties=props)
        )

    def clearance(self, center, radius):
        from trimesh.triangles import closest_point

        center = np.asarray(center, dtype=float)
        expanded = float(radius) + self.half_thickness
        blocks = list(
            self.tree.intersection(tuple(np.r_[center - expanded, center + expanded]))
        )
        if not blocks:
            return float("inf")
        # The tree stores contiguous mesh-face blocks, avoiding millions of
        # Python-to-C stream callbacks. Refine with the exact old triangle AABB
        # predicate before computing distances; no geometry is simplified.
        ids = (
            np.asarray(blocks)[:, None] * self.block_size + np.arange(self.block_size)
        ).ravel()
        ids = ids[ids < len(self.triangles)]
        hit = np.all(self.triangle_maxs[ids] >= center - expanded, axis=1) & np.all(
            self.triangle_mins[ids] <= center + expanded, axis=1
        )
        triangles = self.triangles[ids[hit]]
        if not len(triangles):
            return float("inf")
        points = closest_point(triangles, np.broadcast_to(center, (len(triangles), 3)))
        return float(np.linalg.norm(points - center, axis=1).min() - expanded)


def triangles_in_boxes(index, boxes):
    selected = [np.zeros(len(m.triangles), dtype=bool) for m in index.meshes]
    if not selected:
        return np.empty((0, 3, 3)), []
    for lower, upper in boxes:
        hits = np.all(index.maxs >= lower, axis=1) & np.all(index.mins <= upper, axis=1)
        for i in np.flatnonzero(hits):
            lo, hi = index.bounds[i]
            selected[i] |= np.all(hi >= lower, axis=1) & np.all(lo <= upper, axis=1)
    triangles, owners = [], []
    for mesh, mask in zip(index.meshes, selected, strict=True):
        count = int(mask.sum())
        if count:
            triangles.append(mesh.triangles[mask])
            owners.extend([mesh.instance_path] * count)
    return (np.concatenate(triangles) if triangles else np.empty((0, 3, 3))), owners


def native_line_of_sight(index, start, goal, *, tolerance=0.05):
    """Double-sided segment ray against the original scene, not freemap columns."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    delta = goal - start
    distance = float(np.linalg.norm(delta))
    nearest, owner = distance, None
    if distance > 1e-8 and index.meshes:
        direction = delta / distance
        lower, upper = np.minimum(start, goal), np.maximum(start, goal)
        hits = np.all(index.maxs >= lower, axis=1) & np.all(index.mins <= upper, axis=1)
        for i in np.flatnonzero(hits):
            lo, hi = index.bounds[i]
            mask = np.all(hi >= lower, axis=1) & np.all(lo <= upper, axis=1)
            tri = index.meshes[i].triangles[mask]
            edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            h = np.cross(direction, edge2)
            det = np.einsum("ij,ij->i", edge1, h)
            valid = np.abs(det) > 1e-12
            inverse = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
            offset = start - tri[:, 0]
            u = inverse * np.einsum("ij,ij->i", offset, h)
            q = np.cross(offset, edge1)
            v = inverse * (q @ direction)
            t = inverse * np.einsum("ij,ij->i", edge2, q)
            valid &= (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-8) & (t < nearest)
            if valid.any():
                nearest = float(t[valid].min())
                owner = index.meshes[i].instance_path
    return nearest >= distance - tolerance, {
        "method": "original_usd_triangle_ray",
        "ray_distance_m": distance,
        "hit_distance_m": nearest if owner is not None else None,
        "hit_instance_path": owner,
    }


def proxy_bounds(model, data):
    """Read navigation columns, including disabled columns from a prior group."""
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if "collision_freemap_obstacle_" not in name:
            continue
        if "_native_residual_" in name:
            continue
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            raise RuntimeError("Unexpected Astra navigation proxy geometry")
        mid = model.geom_dataid[gid]
        start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        points = (
            model.mesh_vert[start : start + count] @ data.geom_xmat[gid].reshape(3, 3).T
            + data.geom_xpos[gid]
        )
        lower, upper = points.min(axis=0), points.max(axis=0)
        if (
            not np.all(
                np.isclose(points, lower, atol=1e-5, rtol=0)
                | np.isclose(points, upper, atol=1e-5, rtol=0)
            )
            or len(np.unique(points.round(5), axis=0)) != 8
        ):
            raise RuntimeError("Native proxy splitting requires an axis-aligned box")
        yield name, lower, upper


def cover_intersecting_proxies(model, data, coverage):
    """Cover the whole proxy before replacing it, even at an ROI boundary."""
    additions = []
    for _, lo, hi in proxy_bounds(model, data):
        if any(
            np.all(hi >= lower) and np.all(lo <= upper) for lower, upper in coverage
        ):
            if not any(
                np.all(lo >= lower) and np.all(hi <= upper) for lower, upper in coverage
            ):
                additions.append((lo - 1e-5, hi + 1e-5))
    return [*coverage, *additions]


def subtract_boxes(lower, upper, coverage):
    """Exact disjoint AABB difference; never discard the outside of an ROI."""
    pieces = [(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))]
    for cut_lo, cut_hi in coverage:
        remaining = []
        for lo, hi in pieces:
            overlap_lo, overlap_hi = np.maximum(lo, cut_lo), np.minimum(hi, cut_hi)
            if np.any(overlap_hi <= overlap_lo):
                remaining.append((lo, hi))
                continue
            core_lo, core_hi = lo.copy(), hi.copy()
            for axis in range(3):
                if core_lo[axis] < overlap_lo[axis]:
                    slab_hi = core_hi.copy()
                    slab_hi[axis] = overlap_lo[axis]
                    remaining.append((core_lo.copy(), slab_hi))
                    core_lo[axis] = overlap_lo[axis]
                if core_hi[axis] > overlap_hi[axis]:
                    slab_lo = core_lo.copy()
                    slab_lo[axis] = overlap_hi[axis]
                    remaining.append((slab_lo, core_hi.copy()))
                    core_hi[axis] = overlap_hi[axis]
        pieces = remaining
    return pieces


_PROXY_ATTRIBUTES = (
    "contype",
    "conaffinity",
    "friction",
    "condim",
    "solref",
    "solimp",
    "margin",
    "gap",
    "priority",
    "group",
    "rgba",
)


@lru_cache(maxsize=8)
def _navigation_proxy_templates(xml):
    """Cache static proxy transforms/defaults, never a live collision model.

    The complete XML is the key, including scene variant and object registry.
    Repeated layouts need one final world compile rather than also recompiling
    the same baseline just to rediscover its static navigation columns.
    """
    baseline = mujoco.MjSpec.from_string(xml).compile()
    data = mujoco.MjData(baseline)
    mujoco.mj_forward(baseline, data)
    return _proxy_templates_from_model(baseline, data)


def _proxy_templates_from_model(baseline, data, *, defaults=None):
    result = []
    bounds = list(proxy_bounds(baseline, data))
    if defaults is not None:
        expected = {
            geom.name
            for geom in defaults.geoms
            if "collision_freemap_obstacle_" in (geom.name or "")
            and "_native_residual_" not in geom.name
        }
        if {row[0] for row in bounds} != expected:
            raise ValueError("Live navigation proxies do not match the scene XML")
    for name, lo, hi in bounds:
        gid = baseline.geom(name).id
        bid = int(baseline.geom_bodyid[gid])
        ancestor = bid
        while ancestor:
            if baseline.body_jntnum[ancestor] or baseline.body_mocapid[ancestor] >= 0:
                raise ValueError(
                    "Native navigation proxy must belong to static scenery"
                )
            ancestor = int(baseline.body_parentid[ancestor])
        result.append(
            (
                name,
                lo,
                hi,
                None if bid == 0 else baseline.body(bid).name,
                data.xmat[bid].reshape(3, 3).T.copy(),
                data.xpos[bid].copy(),
                {
                    key: np.array(
                        getattr(baseline, f"geom_{key}")[gid]
                        if defaults is None
                        else getattr(defaults.geom(name), key),
                        copy=True,
                    )
                    for key in _PROXY_ATTRIBUTES
                },
            )
        )
    return tuple(result)


def compile_native_world(
    xml,
    triangles,
    owners,
    coverage,
    *,
    navigation_model=None,
    navigation_data=None,
    collision_backend="prisms",
):
    """Compile an existing world plus native surfaces; preserve all joints."""
    stage_started = time.monotonic()
    stage_timing = {}

    def finish_stage(name):
        nonlocal stage_started
        now = time.monotonic()
        stage_timing[name] = now - stage_started
        stage_started = now

    spec = mujoco.MjSpec.from_string(xml)
    finish_stage("parse_xml")
    # Defaults come from immutable XML, never the mutable active-pool masks.
    if navigation_model is None:
        proxies = _navigation_proxy_templates(xml)
    else:
        if navigation_data is None:
            raise ValueError("Live navigation model requires its corresponding data")
        # The task has already compiled this static scene (or the previous
        # native layout over it). Read only its unchanged proxy geometry; get
        # every physical default from fresh XML, not mutable live masks.
        proxies = _proxy_templates_from_model(
            navigation_model,
            navigation_data,
            defaults=spec,
        )
    finish_stage("navigation_proxy_templates")
    disabled = []
    residual_count = 0
    for name, lo, hi, body_name, inverse, body_pos, attributes in proxies:
        if any(np.all(hi > lower) and np.all(lo < upper) for lower, upper in coverage):
            geom = spec.geom(name)
            geom.contype = geom.conaffinity = 0
            disabled.append(name)
            body = spec.worldbody if body_name is None else spec.body(body_name)
            for i, (piece_lo, piece_hi) in enumerate(subtract_boxes(lo, hi, coverage)):
                residual = body.add_geom(
                    name=f"{name}_native_residual_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(piece_hi - piece_lo) / 2,
                    pos=inverse @ ((piece_lo + piece_hi) / 2 - body_pos),
                    quat=Rotation.from_matrix(inverse).as_quat(scalar_first=True),
                )
                for key, value in attributes.items():
                    setattr(residual, key, value)
                residual_count += 1
    finish_stage("replace_proxy_columns")
    from .native_source_collision import replace_source_overlap, clip_triangles_to_boxes, is_source_collider
    source_report = {"disabled_source_colliders": [], "source_residual_parts": 0}
    if any(is_source_collider(g.name or "") and (g.contype or g.conaffinity) for g in spec.geoms):
        if navigation_model is None:
            navigation_model = mujoco.MjSpec.from_string(xml).compile()
            navigation_data = mujoco.MjData(navigation_model)
            mujoco.mj_forward(navigation_model, navigation_data)
        source_report = replace_source_overlap(
            spec, navigation_model, navigation_data, coverage, _PROXY_ATTRIBUTES)
        triangles, owners = clip_triangles_to_boxes(triangles, owners, coverage)
    finish_stage("replace_source_overlap")
    if collision_backend == "rigid_flex":
        from long_horizon_vla.task.native_rigid_collision import (
            add_rigid_triangle_colliders,
        )

        ownership = add_rigid_triangle_colliders(spec, triangles, owners)
    elif collision_backend == "prisms":
        ownership = add_triangle_colliders(
            spec,
            triangles,
            owners,
            np.zeros(3),
            owner_bodies=True,
            contype=1,
            conaffinity=1,
            merge_coplanar=True,
            balanced_attachments=True,
        )
    else:
        raise ValueError(f"Unknown native collision backend: {collision_backend}")
    finish_stage("build_native_colliders")
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    model = spec.compile()
    finish_stage("compile_mujoco_spec")
    if collision_backend == "rigid_flex":
        from long_horizon_vla.task.native_rigid_collision import (
            normalize_static_collision_masks,
        )

        normalize_static_collision_masks(model)
    finish_stage("normalize_collision_masks")
    return model, {
        "compile_stage_timing_s": stage_timing,
        **source_report,
        "triangle_count": len(triangles),
        "collision_backend": collision_backend,
        "convex_prism_count": len(ownership) if collision_backend == "prisms" else 0,
        "rigid_flex_count": len(ownership) if collision_backend == "rigid_flex" else 0,
        "disabled_proxy_columns": disabled,
        "residual_proxy_parts": residual_count,
        "native_geom_owners": ownership,
        "multiccd_enabled": True,
    }


class NativeSupportRuntime:
    def __init__(
        self,
        inventory,
        source_usd,
        object_specs,
        config,
        *,
        radius=2.0,
        max_triangles=300000,
        shared_assets=None,
        collision_backend="prisms",
        static_flex_cache=False,
        compact_candidate_dofs=False,
        shared_scene_index=None,
    ):
        self.inventory_path = Path(inventory)
        self.inventory = json.loads(self.inventory_path.read_text())
        meshes, source = read_usd_geometry(Path(source_usd))
        if source != self.inventory["source"] or not source["geometry_source_complete"]:
            raise ValueError(
                "Native runtime USD does not match the complete frozen scan"
            )
        self.geometry_sharing = None
        if shared_scene_index is None:
            self.index = ObstacleIndex(meshes)
        else:
            from .native_memory import share_scene_geometry_index
            self.index, self.geometry_sharing = share_scene_geometry_index(meshes, shared_scene_index)
        del meshes
        self.asset_specs = tuple(object_specs)
        shared = shared_assets or {}
        self.assets = {}
        self.unavailable_assets = {}
        for spec in self.asset_specs:
            cached = shared.get(spec.object_id)
            if (
                cached is not None
                and cached.prim_path == spec.prim_path
                and Path(cached.geometry.mjcf_path).resolve()
                == Path(spec.mjcf_path).resolve()
            ):
                self.assets[spec.object_id] = cached
                continue
            try:
                asset = LayoutAsset(
                    read_asset(spec),
                    spec.prim_path,
                    spec.instruction_taxonomy.confusion_group,
                )
                self.assets[spec.object_id] = asset
            except ValueError as exc:
                # Unsupported collision formats are explicit asset capability
                # limits, never inferred region/asset feasibility rejections.
                self.unavailable_assets[spec.object_id] = str(exc)
        self.sampler = NativeLayoutSampler(
            self.inventory, list(self.assets.values()), self.index, config
        )
        self.radius, self.max_triangles = radius, max_triangles
        self.collision_backend = collision_backend
        self.static_flex_cache = static_flex_cache
        self.compact_candidate_dofs = compact_candidate_dofs
        if static_flex_cache and collision_backend != "rigid_flex":
            raise ValueError("Static flex cache requires rigid_flex collisions")
        self._installed_world_key = None
        self.installed_layout_id = None
        self.model = None
        self.collision_info = {}
        self.planning_triangles = np.empty((0, 3, 3))
        self.planning_bounds = None
        self.collision_triangles = np.empty((0, 3, 3))
        self._sphere_collision = None

    def install(self, env, layout, *, navigation_coverage=False):
        simulator = env._require_simulator()
        visual_backgrounds = bool(getattr(getattr(env, 'task', None), 'native_background_visual_only', False))
        started = time.monotonic()
        targets = [o for o in layout.objects if o.role == "target_candidate"]
        patch = self.sampler.patch_map.get(layout.target_support_id)
        if patch is not None and layout.source_choice.source == "native":
            bounds = np.asarray(shape(patch["support_polygon"]).bounds)
            # The shared sampler has not drawn objects yet. Anchor both worlds
            # to the support and the available asset pool, so installing the
            # finalized group never needs another collision compilation.
            padding = max(0.5, max(float(np.linalg.norm(a.geometry.dimensions))
                                  for a in self.assets.values()) + 0.1)
            if navigation_coverage:
                # Include the existing local planning neighborhood in physical
                # replacement, not only the object drop footprint. Otherwise
                # enclosing source boxes still fill nearby approach space.
                # Outside this volume published colliders remain untouched.
                padding = max(padding, self.radius)
            coverage = [(np.r_[bounds[:2] - padding, -0.1],
                         np.r_[bounds[2:] + padding, 3.0])]
            lower = np.r_[bounds[:2] - self.radius, -0.1]
            upper = np.r_[bounds[2:] + self.radius, 3.0]
        else:
            if not targets:
                raise ValueError("A non-native collision world requires target positions")
            positions = np.asarray([o.center_xyz for o in targets])
            lower = positions.min(axis=0) - [self.radius, self.radius, 0]
            upper = positions.max(axis=0) + [self.radius, self.radius, 0]
            lower[2], upper[2] = -0.10, 3.0
            coverage = [(lower, upper)]
        for obj in layout.objects:
            if obj.role == "target_candidate" or (visual_backgrounds and obj.role == "scene_background"):
                continue
            asset = self.assets[obj.object_id].geometry
            radius = float(np.linalg.norm(asset.dimensions)) + 0.2
            point = np.asarray(obj.center_xyz)
            lo, hi = point - [radius, radius, 0], point + [radius, radius, 0]
            # Backgrounds only need a drop/settling volume. The full asset
            # diagonal allows any orientation; target manipulation keeps its
            # full-height ROI above. Original proxy portions remain outside.
            lo[2], hi[2] = (
                -0.10,
                point[2] + radius + self.sampler.config.furniture_drop_offset,
            )
            coverage.append((lo, hi))
        # Split navigation proxy columns at ROI boundaries instead of expanding
        # native coverage along a whole wall into unrelated rooms and ceilings.
        # Runtime geometry is immutable; exact boxes (no rounding) and base XML
        # identify the compiled world independently of dynamic object poses.
        xml = simulator.world.get_xml()
        compaction = None
        background_prims = {obj.prim_path for obj in layout.objects
                            if visual_backgrounds and obj.role == 'scene_background'}
        if getattr(self, 'compact_candidate_dofs', False) or background_prims:
            from .native_candidate_dofs import compact_inactive_candidate_dofs
            active_prims = {obj.prim_path for obj in layout.objects}
            inactive_roots = []
            for asset in self.assets.values():
                if (asset.prim_path in background_prims or
                        (self.compact_candidate_dofs and asset.prim_path not in active_prims)):
                    obj = simulator.get_object(asset.prim_path)
                    inactive_roots.append(obj._resolve_prefixed_name(
                        obj.logical_root_body_name, 'body'))
            xml, compaction = compact_inactive_candidate_dofs(xml, inactive_roots,
                preserve_jacobian=not self.compact_candidate_dofs)
        world_key = (
            layout.scan_fingerprint, self.collision_backend,
            hashlib.sha256(xml.encode()).hexdigest(),
            tuple(tuple(np.r_[lo, hi]) for lo, hi in coverage),
        )
        if (self.model is simulator.model._model
                and self._installed_world_key == world_key):
            if self.installed_layout_id != layout.layout_id:
                # Match a rebuild's dynamic reset without allocating another
                # large MjData. This also resets controllers through the normal
                # simulator hooks; callers then restore poses/masks/snapshots.
                simulator.reset(reload_world=False)
            self.installed_layout_id = layout.layout_id
            # Planning ROI can change without changing physical coverage.
            if (self.planning_bounds is None
                    or not np.array_equal(self.planning_bounds[0], lower)
                    or not np.array_equal(self.planning_bounds[1], upper)):
                self.planning_triangles, _ = triangles_in_boxes(self.index, [(lower, upper)])
                self.planning_bounds = (lower, upper)
            self.collision_info.update(layout_id=layout.layout_id,
                model_reused=True, compile_s=0.0, compile_stage_timing_s={},
                install_s=time.monotonic()-started)
            self._attach_static_cache(simulator)
            # Callers still restore candidate masks, contacts and dynamic state.
            return
        triangles, owners = triangles_in_boxes(self.index, coverage)
        if self.max_triangles is not None and len(triangles) > self.max_triangles:
            raise NativeLayoutSamplingError(
                "native_collision_budget",
                {
                    "triangles": len(triangles),
                    "limit": self.max_triangles,
                },
            )
        # Compile before touching the live simulator. Its normal reload path
        # then rebinds every object, robot and sensor to the replacement model.
        compile_started = time.monotonic()
        model, metadata = compile_native_world(
            xml,
            triangles,
            owners,
            coverage,
            navigation_model=simulator.model._model,
            navigation_data=simulator.data._data,
            collision_backend=self.collision_backend,
        )
        compile_s = time.monotonic() - compile_started
        install_compiled_native_model(simulator, model)
        if self.collision_backend == "rigid_flex":
            from long_horizon_vla.task.native_rigid_collision import (
                install_native_contact_adapter,
            )

            install_native_contact_adapter(simulator)
        self.model = model
        self._installed_world_key = world_key
        self.installed_layout_id = layout.layout_id
        self.collision_triangles = triangles
        self._sphere_collision = None
        self.planning_triangles, _ = triangles_in_boxes(self.index, [(lower, upper)])
        self.planning_bounds = (lower, upper)
        self.collision_info = {
            "model_reused": False,
            "compile_s": compile_s,
            "compile_stage_timing_s": metadata["compile_stage_timing_s"],
            "install_s": time.monotonic() - started,
            "layout_id": layout.layout_id,
            "scan_fingerprint": layout.scan_fingerprint,
            "triangle_count": metadata["triangle_count"],
            "convex_prism_count": metadata["convex_prism_count"],
            "collision_backend": metadata["collision_backend"],
            "rigid_flex_count": metadata["rigid_flex_count"],
            "disabled_proxy_columns": len(metadata["disabled_proxy_columns"]),
            "residual_proxy_parts": metadata["residual_proxy_parts"],
            "coverage_boxes": [[lo.tolist(), hi.tolist()] for lo, hi in coverage],
            "outside_coverage_collision": "retained_original_scene_colliders_and_navigation_proxies",
            "disabled_source_colliders": metadata["disabled_source_colliders"],
            "source_residual_parts": metadata["source_residual_parts"],
            "multiccd_enabled": True,
        }
        if compaction is not None:
            self.collision_info['candidate_dof_compaction'] = {
                **compaction, 'nv': int(model.nv),
                'model_buffer_bytes': int(model.nbuffer),
                'data_buffer_bytes': int(simulator.data._data.nbuffer),
            }
        self._attach_static_cache(simulator)

    def retain_layout_subset(self, simulator, previous, retained):
        """Pruning reset proposals preserves the installed collision coverage."""
        self.assert_snapshot_world(simulator, previous)
        if (replace(previous, objects=retained.objects) != retained
                or any(obj not in previous.objects for obj in retained.objects)
                or any(obj.role != 'scene_background' for obj in previous.objects
                       if obj not in retained.objects)):
            raise ValueError('Native collision reuse requires only background removal')
        self.installed_layout_id = retained.layout_id
        self.collision_info.update(layout_id=retained.layout_id,
            background_admission_coverage='retained_superset')

    def _attach_static_cache(self, simulator):
        if self.static_flex_cache:
            from long_horizon_vla.task.native_static_flex_cache import (
                attach_static_flex_cache,
            )

            self.collision_info["static_flex_cache"] = attach_static_flex_cache(
                simulator.model._model, simulator.data._data
            )

    def sphere_clearance(self, center, radius, *, floor_z=0.05):
        """Return None outside exact physics coverage; retain legacy proxies there."""
        center = np.asarray(center, dtype=float)
        if not any(
            np.all(center - radius >= lo) and np.all(center + radius <= hi)
            for lo, hi in self.collision_info.get("coverage_boxes", [])
        ):
            return None
        if self._sphere_collision is None or self._sphere_collision[0] != floor_z:
            self._sphere_collision = (
                floor_z,
                NativeSphereCollision(self.collision_triangles, floor_z=floor_z),
            )
        return self._sphere_collision[1].clearance(center, radius)

    def assert_snapshot_world(self, simulator, layout):
        if (
            self.model is not simulator.model._model
            or self.installed_layout_id != layout.layout_id
        ):
            raise RuntimeError(
                "Native A/B snapshot belongs to a different collision world"
            )
