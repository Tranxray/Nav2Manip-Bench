"""Versioned variant builder for supplemental furniture cleanup.

Uses the base builder's immutable artifact protocol with the extended proposal
validator. Kept separate so existing base audit certificates remain reproducible.
"""
import hashlib
import json
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path
from copy import deepcopy
import numpy as np
from long_horizon_vla.app.task.momanip.native_support_surfaces import read_usd_geometry
from long_horizon_vla.task.native_scene_variant import (
    validate_approach_groups, source_fingerprints, sha256, write_usd_variant,
    cleared_freemap, converter,
)
from long_horizon_vla.task.native_furniture_access import FurnitureCleanupPlanner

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
    planner = FurnitureCleanupPlanner(meshes, cleanup_config)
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
        "src/long_horizon_vla/task/native_furniture_variant.py",
        "src/long_horizon_vla/task/native_furniture_access.py",
        "src/long_horizon_vla/task/native_furniture_candidates.py",
        "scripts/review_momanip_furniture_access.py",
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
