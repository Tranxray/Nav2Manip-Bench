"""Materialize immutable cleanup variants from original USD instance identities.

Original files are read-only. USD, MJCF visuals, navigation occupancy and layout
inventory are emitted together; exact local physics is supplied by NativeSupportRuntime.
"""

import hashlib
import importlib.util
import json
import os
import sys
import time
from copy import deepcopy
from functools import lru_cache
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape

from long_horizon_vla.app.task.momanip.native_support_surfaces import (
    ObstacleIndex,
    read_usd_geometry,
)
from long_horizon_vla.task.native_scene_cleanup import NativeCleanupPlanner


def converter():
    name = "_momanip_astra_variant_converter"
    if name not in sys.modules:
        path = (
            Path(__file__).resolve().parents[3]
            / "third_party/converter_of_vlnverse/scripts/convert_astra_scene.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _file_identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=4096)
def _unchanged_file_sha256(path, identity):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        if _file_identity(os.fstat(stream.fileno())) != identity:
            raise RuntimeError(f"File changed before fingerprinting: {path}")
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if _file_identity(os.fstat(stream.fileno())) != identity:
            raise RuntimeError(f"File changed during fingerprinting: {path}")
    return digest.hexdigest()


def sha256(path):
    """Reuse a digest while inode, size and nanosecond change times are unchanged.

    Rechecking a cleanup variant otherwise rereads gigabytes of immutable scene
    layers and meshes on every group. Replacements and same-size edits invalidate
    the cache, including edits that restore the original modification time.
    """
    path = Path(path).resolve()
    identity = _file_identity(path.stat())
    # Some mounted filesystems expose coarse change times despite the *_ns API.
    # Do not cache a newly written file within that timestamp-resolution window.
    recent = time.time_ns() - max(identity[-2:]) < 2_000_000_000
    reader = _unchanged_file_sha256.__wrapped__ if recent else _unchanged_file_sha256
    result = reader(str(path), identity)
    if _file_identity(path.stat()) != identity:
        raise RuntimeError(f"File changed during fingerprinting: {path}")
    return result


def source_fingerprints(source_usd, freemap):
    from pxr import Usd

    stage = Usd.Stage.Open(str(source_usd))
    paths = {
        Path(layer.realPath).resolve()
        for layer in stage.GetUsedLayers()
        if layer.realPath
    }
    paths.add(Path(freemap).resolve())
    return {str(path): sha256(path) for path in sorted(paths)}


def cleared_freemap(
    freemap, meshes, removed, *, z_min=0.05, z_max=1.65, rebuild_margin=0.10
):
    """Open attributable cells only with full floor and no remaining obstacle."""
    output = np.asarray(freemap).copy()
    if not np.isfinite(rebuild_margin) or not 0 <= rebuild_margin <= 0.15:
        raise ValueError("Navigation rebuild margin must be between 0 and 0.15 m")
    xs, ys = output[0, 1:], output[1:, 0]
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("Freemap needs at least two cells per axis")
    dx, dy = float(abs(xs[1] - xs[0])), float(abs(ys[1] - ys[0]))
    if (
        dx <= 0
        or dy <= 0
        or not np.allclose(np.abs(np.diff(xs)), dx)
        or not np.allclose(np.abs(np.diff(ys)), dy)
    ):
        raise ValueError("Expected a uniform finite freemap")
    removed = frozenset(removed)
    remaining = ObstacleIndex([m for m in meshes if m.instance_path not in removed])
    discarded = ObstacleIndex([m for m in meshes if m.instance_path in removed])
    floors = ObstacleIndex([m for m in meshes if m.category == "floor"])
    touched = set()
    for mesh in discarded.meshes:
        lo, hi = mesh.triangles.min(axis=(0, 1)), mesh.triangles.max(axis=(0, 1))
        rows = np.flatnonzero(
            (ys + dy / 2 >= lo[1] - rebuild_margin)
            & (ys - dy / 2 <= hi[1] + rebuild_margin)
        )
        columns = np.flatnonzero(
            (xs + dx / 2 >= lo[0] - rebuild_margin)
            & (xs - dx / 2 <= hi[0] + rebuild_margin)
        )
        touched.update(
            (int(r), int(c))
            for r in rows
            for c in columns
            if freemap[r + 1, c + 1] == 0
        )
    if not touched:
        return output, {"candidate_cells": 0, "opened_cells": [], "opened_area_m2": 0.0}
    r0, r1 = min(r for r, _ in touched), max(r for r, _ in touched)
    c0, c1 = min(c for _, c in touched), max(c for _, c in touched)
    bounds = (
        min(xs[c0], xs[c1]) - dx / 2,
        min(ys[r0], ys[r1]) - dy / 2,
        max(xs[c0], xs[c1]) + dx / 2,
        max(ys[r0], ys[r1]) + dy / 2,
    )
    occupied, _ = remaining.projected(bounds, z_min, z_max)
    attributable, _ = discarded.projected(bounds, z_min, z_max)
    # Freemap obstacle boundaries can extend beyond the actual mesh. Rebuild
    # a bounded halo too; every newly opened cell still needs full real floor
    # and zero intersection with any retained obstacle. Unknown cells stay shut.
    attributable = attributable.buffer(rebuild_margin)
    floor, _ = floors.projected(bounds, -0.05, 0.05)
    # projected() expands obstacles by 2 mm. Erode by more than that before
    # accepting a floor polygon as evidence of support for the entire cell.
    floor = floor.buffer(-0.003)
    opened = []
    for r, c in sorted(touched):
        cell = box(xs[c] - dx / 2, ys[r] - dy / 2, xs[c] + dx / 2, ys[r] + dy / 2)
        if (
            floor.covers(cell)
            and not occupied.intersects(cell)
            and attributable.intersects(cell)
        ):
            output[r + 1, c + 1] = 1
            opened.append([r, c])
    return output, {
        "candidate_cells": len(touched),
        "opened_cells": opened,
        "opened_area_m2": len(opened) * dx * dy,
        "rebuild_margin_m": rebuild_margin,
        "robot_navigation_validated": False,
    }


def write_usd_variant(source, destination, removed):
    from pxr import Usd, UsdGeom

    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [str(Path(source).resolve())]
    # defaultPrim is read from the root layer when this layer is referenced;
    # merely sublayering a source does not preserve its reference entry point.
    default = original.GetDefaultPrim()
    if default.IsValid():
        stage.SetDefaultPrim(stage.GetPrimAtPath(default.GetPath()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    for path in sorted(removed):
        if not original.GetPrimAtPath(path).IsValid():
            raise ValueError(f"Missing original instance: {path}")
        stage.OverridePrim(path).SetActive(False)
    stage.GetRootLayer().Save()


def validate_approach_groups(proposal, surface, approach):
    """Count selected furniture roots once, even if a child is also a candidate."""
    from itertools import combinations
    groups = {g['root']: set(g['paths']) for g in proposal.approach_groups}
    requested = approach & {i.path for i in proposal.approach_candidates}
    complete = [r for r in sorted(requested) if groups.get(r, {r}) <= (surface | approach)]
    for count in range(min(len(complete), proposal.config.max_approach_removals) + 1):
        for roots in combinations(complete, count):
            explained = set().union(*(groups.get(r, {r}) for r in roots))
            if approach <= explained:
                return roots
    if set(complete) != requested:
        raise ValueError('Approach cleanup must include the complete dependency group')
    if len(complete) > proposal.config.max_approach_removals:
        raise ValueError('Approach removal budget exceeded')
    raise ValueError('Approach dependents require their approved root')


def build_scene_variant(
    source_scene,
    inventory,
    support_id,
    surface_paths,
    approach_paths,
    output,
    *,
    cleanup_config=None,
):
    source_scene, output = Path(source_scene).resolve(), Path(output).resolve()
    if output.is_relative_to(source_scene):
        raise ValueError("Variant output must be outside the original scene tree")
    source_usd = scene_file(source_scene, 'usd')
    freemap_path = scene_file(source_scene, 'freemap')
    meshes, source = read_usd_geometry(source_usd)
    if source != inventory["source"] or not source["geometry_source_complete"]:
        raise ValueError("Variant requires the complete frozen source inventory")
    patch = next(p for p in inventory["patches"] if p["patch_id"] == support_id)
    planner = NativeCleanupPlanner(meshes, cleanup_config)
    proposal = planner.propose(inventory, patch)
    surface, approach = set(surface_paths), set(approach_paths)
    groups={g['root']:set(g['paths']) for g in proposal.approach_groups}
    eligible_approach={i.path for i in proposal.approach_candidates}
    for paths in groups.values():eligible_approach.update(paths)
    if not surface <= {i.path for i in proposal.surface_items} or not approach <= eligible_approach:
        raise ValueError("Requested removal is not eligible under this cleanup policy")
    validate_approach_groups(proposal, surface, approach)
    removed = surface | approach
    if not removed:
        raise ValueError("Use the original scene for an empty cleanup plan")
    # A subset of a proposal must still include the dependents of every removed
    # support item. Removing only the upper cup remains valid; only the tray does not.
    for path in surface:
        parent = planner.by_path[path]
        for child in planner.supported_dependents(parent):
            if child.path not in removed:
                raise ValueError(
                    f"Removal would leave a supported instance: {child.path}"
                )
    fingerprints = source_fingerprints(source_usd, freemap_path)
    identity = {
        "schema": 1,
        "builder_sha256": sha256(__file__),
        "sources": fingerprints,
        "support_id": support_id,
        "removed_surface": sorted(surface),
        "removed_approach": sorted(approach),
        "proposal_id": proposal.payload()["cleanup_id"],
    }
    variant_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("SceneData", "SceneMeta", "Mujoco", "inventory/scenes"):
        (output / directory).mkdir(parents=True)
    usd = output / "SceneData/start_result_navigation.usda"
    write_usd_variant(source_usd, usd, removed)
    kept, variant_source = read_usd_geometry(usd)
    expected = {m.prim_path for m in meshes if m.instance_path not in removed}
    if {m.prim_path for m in kept} != expected:
        raise RuntimeError("USD variant did not remove exactly the selected instances")
    originals = {m.prim_path: m for m in meshes}
    if any(
        not np.array_equal(m.triangles, originals[m.prim_path].triangles) for m in kept
    ):
        raise RuntimeError("USD variant changed retained world geometry")
    free, navigation = cleared_freemap(np.load(freemap_path), meshes, removed)
    np.save(output / "SceneMeta/freemap.npy", free, allow_pickle=False)
    conv, mjcf_dir = converter(), output / "Mujoco"
    cfg = conv.CleanerConfig()
    collisions = conv._export_occupancy_floor(output, mjcf_dir, cfg)
    collisions += conv._export_freemap_obstacles(output, mjcf_dir)
    records = [
        conv.MeshRecord(
            m.prim_path,
            m.instance_path,
            m.category,
            m.triangles.reshape(-1, 3),
            np.arange(len(m.triangles) * 3).reshape(-1, 3),
        )
        for m in kept
        if m.category not in conv.MUJOCO_VISUAL_EXCLUDED_CATEGORIES
    ]
    visuals = conv._export_visual_chunks(records, mjcf_dir, cfg)
    mjcf = conv.write_mjcf(
        mjcf_dir,
        inventory["scene"],
        {"collisions": collisions, "visual_chunks": visuals},
    )
    conv._write_occupancy_navmesh(output, mjcf_dir)
    conv._write_obstacle_aabbs({"collisions": collisions}, mjcf_dir)
    # Preserve the source inventory's patch IDs; discard supports owned by a
    # removed chair/stool. Every pose's clearance is rechecked against kept USD.
    filtered = deepcopy(inventory)
    filtered["source"] = variant_source
    filtered["patches"] = [
        p for p in inventory["patches"] if p["instance_path"] not in removed
    ]
    filtered["patches"] = deepcopy(filtered["patches"])
    for p in filtered["patches"]:
        p["region_ids"] = []
        p.pop("rejection", None)
        p.pop("nearby_obstacle_mesh_count", None)
    filtered[
        "regions"
    ] = []  # old eroded/obstructed regions do not describe the variant
    filtered["summary"] = {
        "patch_count": len(filtered["patches"]),
        "variant_requires_runtime_pose_checks": True,
    }
    filtered["scan_fingerprint"] = hashlib.sha256(
        (inventory["scan_fingerprint"] + variant_id).encode()
    ).hexdigest()
    filtered["scene_variant_id"] = variant_id
    inventory_path = output / "inventory/scenes" / f"{output.name}.json"
    inventory_path.write_text(json.dumps(filtered, indent=2))
    manifest = {
        **identity,
        "variant_id": variant_id,
        "source_scene": str(source_scene),
        "target_support_instance": patch["instance_path"],
        "target_support_id": support_id,
        "source_mesh_count": len(meshes),
        "remaining_mesh_count": len(kept),
        "removed_mesh_paths": sorted({m.prim_path for m in meshes} - expected),
        "navigation": navigation,
        "original_scan_fingerprint": inventory["scan_fingerprint"],
        "variant_scan_fingerprint": filtered["scan_fingerprint"],
        "visual_usd": str(usd),
        "mjcf": str(mjcf),
        "navmesh": str(mjcf_dir / "navmesh.obj"),
        "inventory_root": str(output / "inventory"),
        "layout_clearance_source": "remaining_original_usd_triangles",
        "physics_mode": "native_local_triangles_and_variant_navigation_proxies",
        "robot_navigation_validated": False,
        "grasp_validated": False,
    }
    repo = Path(__file__).resolve().parents[3]
    for relative in (
        "src/long_horizon_vla/task/native_scene_variant.py",
        "src/long_horizon_vla/task/native_scene_cleanup.py",
        "src/long_horizon_vla/task/native_cleanup_workspace.py",
        "src/long_horizon_vla/task/native_continuous_support.py",
        "src/long_horizon_vla/task/native_robot_support.py",
        "src/long_horizon_vla/app/task/momanip/native_support_surfaces.py",
        "third_party/converter_of_vlnverse/scripts/convert_astra_scene.py",
        "scripts/build_momanip_native_variant.py",
    ):
        destination = output / "code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repo / relative).read_bytes())
    # All products must be complete before exposing a usable manifest.
    manifest["generated_files"] = conv._generated_files(output)
    if any(sha256(path) != digest for path, digest in fingerprints.items()):
        raise RuntimeError("Original source changed during variant construction")
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    (output / "variant.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def verify_scene_variant(manifest_path):
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    content = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if hashlib.sha256(
        json.dumps(content, sort_keys=True).encode()
    ).hexdigest() != manifest.get("manifest_sha256"):
        raise ValueError("Scene variant manifest content mismatch")
    identity = {
        key: manifest[key]
        for key in (
            "schema",
            "builder_sha256",
            "sources",
            "support_id",
            "removed_surface",
            "removed_approach",
            "proposal_id",
        )
    }
    if (
        hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        != manifest["variant_id"]
    ):
        raise ValueError("Scene variant identity mismatch")
    for entry in manifest["generated_files"]:
        artifact = (path.parent / entry["path"]).resolve()
        if (
            not artifact.is_relative_to(path.parent)
            or sha256(artifact) != entry["sha256"]
        ):
            raise ValueError(f"Scene variant artifact mismatch: {entry['path']}")
    for original, expected in manifest["sources"].items():
        if sha256(original) != expected:
            raise ValueError(f"Original scene changed: {original}")
    return manifest


def write_variant_scene_config(original, manifest, output):
    """Keep robot/assets/settings while replacing all scene representation paths."""
    output = Path(output).resolve()
    config = deepcopy(original)
    scene_obj = next(
        o for o in config["objects"] if o.get("semantic_label") == "astranavsim_scene"
    )
    scene_obj["usd_path"], scene_obj["mjcf_path"] = (
        manifest["visual_usd"],
        manifest["mjcf"],
    )
    scene_obj["info"] = {
        **scene_obj.get("info", {}),
        "native_scene_variant": str(output / "variant.json"),
    }
    config["name"] += "_native_cleanup_" + manifest["variant_id"][:12]
    config["info"] = {
        **config.get("info", {}),
        "native_scene_variant": str(output / "variant.json"),
        "navmesh": manifest["navmesh"],
        "scene_obstacles": str(output / "Mujoco/scene_obstacle_aabbs.json"),
    }
    path = output / "scene_config.json"
    path.write_text(json.dumps(config, indent=2))
    return path
