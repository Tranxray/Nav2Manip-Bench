"""Conservative, reproducible scene review for native single-object Pick.

Acceptance means static geometry has a usable reference region after bounded
cleanup. Actual assets, navigation, settling and grasping still need runtime checks.
"""
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path

import numpy as np
from shapely.geometry import mapping, shape

from long_horizon_vla.app.task.momanip.native_support_surfaces import (
    DiscoveryConfig, ObstacleIndex, filter_patch, polygons, RIGID_CATEGORIES, SOFT_CATEGORIES,
)
from long_horizon_vla.task.native_support_access import ACCESS_POLICY, accessible_regions
from long_horizon_vla.task.native_seating_platform import SEATING_PLATFORM_POLICY, SeatingPlatformReviewer
from long_horizon_vla.task.native_continuous_support import CONTINUOUS_SUPPORT_POLICY
from long_horizon_vla.task.native_cleanup_selection import NativeCleanupSelector
from long_horizon_vla.task.native_scene_cleanup import NativeCleanupConfig, NativeCleanupPlanner, SURFACE_ITEMS, CONDITIONAL_SURFACE_POLICY
from long_horizon_vla.task.native_robot_support import ROBOT_SUPPORT_POLICY, robot_profile_identity, apply_robot_review

# Labels admit candidates; local clearance, bounded cleanup and runtime physics
# checks still decide whether a particular surface/pose can be used.
APPLIANCE_CATEGORIES = frozenset({
    'washing_machine', 'electric_appliance', 'fridge', 'builtin_oven',
    'microwave', 'dish_washer', 'other_cooker',
})
SUPPORT_CATEGORIES = tuple(sorted(
    RIGID_CATEGORIES | SOFT_CATEGORIES | APPLIANCE_CATEGORIES | {'tablecloth'}
))
ACCEPTED = {'keep', 'clean_then_keep'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def cleanup_policy():
    # Match v0.7; navigation cleanup is selected by the offline robot screen.
    return NativeCleanupConfig(clear_workspace=True, max_surface_instances=128,
                               max_approach_removals=6, max_approach_candidates=8,
                               approach_distance_m=1.5, group_approach_dependents=True)


def policy():
    root = Path(__file__).resolve().parent
    files = [Path(__file__), root/'native_scene_cleanup.py', root/'native_cleanup_selection.py', root/'native_cleanup_workspace.py',
             root/'native_support_layout.py', root/'native_support_access.py', root/'native_seating_platform.py', root/'native_continuous_support.py', root/'native_robot_support.py', root/'native_scene_variant.py', root.parent/'app/task/momanip/native_support_surfaces.py']
    return dict(schema=11, access=ACCESS_POLICY, seating_platform=SEATING_PLATFORM_POLICY,
                robot_support=ROBOT_SUPPORT_POLICY, robot_profile=robot_profile_identity(),
                conditional_surface_cleanup=CONDITIONAL_SURFACE_POLICY,
                continuous_support=CONTINUOUS_SUPPORT_POLICY,
                categories=list(SUPPORT_CATEGORIES), clearance_rule="local_geometry",
                residual_clutter_rule="retain_and_check_local_geometry",
                support_collision_model='rigid', soft_material_deformation_validated=False,
                cleanup=asdict(cleanup_policy()),
                reference_radius_m=.05, reference_height_m=.20,
                code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def geometry_digest(meshes):
    h = hashlib.sha256()
    for mesh in sorted(meshes, key=lambda m: m.prim_path):
        h.update(json.dumps([mesh.prim_path, mesh.instance_path, mesh.category]).encode())
        h.update(np.asarray(mesh.triangles, dtype='<f8').tobytes())
    return h.hexdigest()


def audit_scene(inventory, meshes, source, *, access_input=None, robot_freemap=None):
    access_input = access_input or dict(floor_xy=[], freemap_sha256=None)
    source_reasons = []
    if not source['geometry_source_complete']:
        source_reasons.append('source_geometry_incomplete')
    if source != inventory['source']:
        source_reasons.append('inventory_source_mismatch')
    planner = NativeCleanupPlanner(meshes, cleanup_policy())
    selector = object.__new__(NativeCleanupSelector)
    selector.planner = planner
    index = ObstacleIndex(meshes)
    config = DiscoveryConfig(**{**inventory['config'], 'object_radius_m':.05, 'object_height_m':.20})
    seating_reviewer = SeatingPlatformReviewer(inventory['patches'])
    results = []
    for patch in inventory['patches']:
        row = {k:patch[k] for k in ('patch_id','instance_path','category','z','support_polygon')}
        row.update(status='exclude', reasons=list(source_reasons), removed_surface=[], residual_instances=[], withheld=[])
        instance = planner.by_path.get(patch['instance_path'])
        if patch['category'] not in SUPPORT_CATEGORIES:
            row['reasons'].append('unsupported_category')
        if instance is None:
            row['reasons'].append('missing_support_geometry')
        surface = shape(patch['support_polygon'])
        if not surface.is_valid or surface.is_empty or surface.area <= 0:
            row['reasons'].append('invalid_support_polygon')
        if not row['reasons']:
            seating_evidence = (patch['seating_exclusion_evidence']
                                if 'seating_exclusion_evidence' in patch else seating_reviewer.review(patch))
            if seating_evidence:
                row['seating_role_evidence'] = seating_evidence
                row['reasons'].append('seating_raised_edge_strip')
        if row['reasons']:
            results.append(row)
            continue
        proposal = planner.propose(inventory,patch)
        row['removed_surface'] = sorted(i.path for i in proposal.surface_items)
        row['withheld'] = list(proposal.withheld)
        row['cleanup_evidence'] = list(proposal.surface_evidence)
        # Retained items and withheld removals stay in the obstacle index.
        # Their presence alone does not reject the whole support polygon.
        row['residual_instances'] = selector.residual_surface_instances(patch, proposal)
        cleaned = index.excluding_instances(row['removed_surface'])
        regions, reason, _ = filter_patch({**patch, 'support':surface}, cleaned, config)
        # The reference scan's epsilon applies only to its assigned support.
        foreign, _ = cleaned.excluding_instances({patch['instance_path']}).projected(
            surface.bounds, patch['z'], patch['z'] + config.surface_epsilon_m)
        if not foreign.is_empty:
            clearance = (config.object_radius_m + config.obstacle_margin_m)/np.cos(np.pi/64)
            blocked = foreign.buffer(clearance, quad_segs=16)
            regions = [part for region in regions for part in polygons(region.difference(blocked))
                       if part.area >= config.min_center_region_area_m2]
        if regions:
            row['pre_access_center_regions'] = [mapping(r) for r in regions]
            regions, reason, evidence = accessible_regions(
                patch, regions, cleaned, config, access_input['floor_xy'])
            row['access'] = evidence
        row['reference_center_regions'] = [mapping(r) for r in regions]
        row['reference_center_area_m2'] = sum(r.area for r in regions)
        if not regions:
            row['status'] = 'review'
            row['reasons'].append(reason or 'foreign_geometry_in_contact_band')
        else:
            row['status'] = 'clean_then_keep' if row['removed_surface'] else 'keep'
        results.append(row)
    support_counts = Counter(p['instance_path'] for p in results)
    accepted_counts = Counter(p['instance_path'] for p in results if p['status'] in ACCEPTED)
    instances = []
    for instance in planner.instances:
        item = asdict(instance)
        item.update(support_count=support_counts[instance.path], accepted_support_count=accepted_counts[instance.path],
                    removable_category=instance.category in SURFACE_ITEMS,
                    semantic_review_required=instance.category=='unknown')
        instances.append(item)
    report = dict(scene=inventory['scene'], source=source, scene_issues=source_reasons,
                  access_input=access_input, inventory_digest=digest(inventory),
                  geometry_digest=geometry_digest(meshes), policy=policy(),
                  scope='static_scene_geometry_and_cleanup; no_physics_or_robot_certificate',
                  patches=results, instances=instances,
                  status_counts=dict(Counter(r['status'] for r in results)),
                  reason_counts=dict(Counter(reason for r in results for reason in r['reasons'])),
                  allowed_support_ids=sorted(r['patch_id'] for r in results if r['status'] in ACCEPTED))
    report['audit_id'] = digest(report)
    if robot_freemap is not None:
        report=apply_robot_review(report,inventory,meshes,robot_freemap)
    return report


def validate_report(report, inventory, meshes, categories, *, scene_dir=None, require_robot=True):
    body = {k:v for k,v in report.items() if k!='audit_id'}
    if report.get('audit_id') != digest(body):
        raise ValueError('Native support audit was modified; regenerate it')
    if report['policy'] != policy() or tuple(categories) != SUPPORT_CATEGORIES:
        raise ValueError('Native support audit policy is stale or task categories differ')
    if require_robot and not report.get('robot_screen_complete'):
        raise ValueError('Native support audit is missing the offline robot screen')
    if require_robot and report.get('robot_profile') != robot_profile_identity():
        raise ValueError('Native support audit robot profile differs')
    if report['scene'] != inventory['scene'] or report['inventory_digest'] != digest(inventory):
        raise ValueError('Native support audit inventory is stale')
    if report['geometry_digest'] != geometry_digest(meshes):
        raise ValueError('Native support audit geometry is stale')
    if scene_dir is not None:
        actual = hashlib.sha256((scene_file(scene_dir, 'freemap')).read_bytes()).hexdigest()
        if report.get('access_input', {}).get('freemap_sha256') != actual:
            raise ValueError('Native support audit freemap is stale')
        if require_robot:
            values=np.load(scene_file(scene_dir, 'freemap'))
            if report.get('robot_freemap_values_sha256') != hashlib.sha256(np.asarray(values,dtype='<f8').tobytes()).hexdigest():
                raise ValueError('Robot screening used a different freemap')
    ids = sorted(p['patch_id'] for p in report['patches'])
    if ids != sorted(p['patch_id'] for p in inventory['patches']):
        raise ValueError('Native support audit does not cover every patch')
    allowed = sorted(p['patch_id'] for p in report['patches'] if p['status'] in ACCEPTED)
    if allowed != report['allowed_support_ids']:
        raise ValueError('Native support audit decisions are inconsistent')
    if require_robot:
        for p in report['patches']:
            if p['patch_id'] in allowed and (p.get('robot_screen',{}).get('status')!='passed' or not p['robot_screen'].get('coverage')):
                raise ValueError('Approved support has no robot route/grasp-potential witness')
    return tuple(allowed)
