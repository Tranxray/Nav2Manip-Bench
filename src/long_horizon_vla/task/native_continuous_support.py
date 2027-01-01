"""Reconstruct gently uneven seats from connected original upward triangles.

Height bands in the original scan are discovery boundaries, not furniture edges.
Only same-instance geometry can connect candidates; holes and gaps stay empty.
The resulting upper height is a spawn reference, not a flattened collision mesh.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json

import numpy as np
import shapely
from shapely.geometry import mapping, shape
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from long_horizon_vla.app.task.momanip.native_support_surfaces import conservative_union, polygons
from long_horizon_vla.task.native_seating_platform import SeatingPlatformReviewer

CONTINUOUS_SUPPORT_POLICY = dict(
    categories=['bed', 'bedding', 'bench', 'chair', 'couch', 'cushion', 'sofa', 'stool'],
    max_height_range_m=.06,
    max_slope_deg=10.,
    vertex_weld_precision_m=1e-6,
    min_original_coverage=.995,
    min_area_gain_fraction=.15,
    height_membership='local_triangle_evidence_for_shared_band_bounds_v2',
    component_recovery='bounded_connected_geometry_before_discovery_height_windows_v1',
    rule='connected_original_upward_geometry_before_footprint_inset',
)


def connected_triangles(triangles):
    """Require a shared 3D edge; touching XY projections are insufficient."""
    _, vertices = np.unique(np.round(triangles.reshape(-1, 3), 6), axis=0, return_inverse=True)
    vertices = vertices.reshape(-1, 3)
    edges = np.sort(np.concatenate([vertices[:, [0, 1]], vertices[:, [1, 2]], vertices[:, [2, 0]]]), axis=1)
    faces = np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], faces[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    rows, cols = faces[1:][same], faces[:-1][same]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(triangles), len(triangles)))
    count, labels = connected_components(graph, directed=False)
    for label in range(count):
        yield triangles[labels == label]


def reconstruct_inventory(inventory, meshes):
    """Keep stable representative IDs and aliases for merged discovery patches."""
    result = deepcopy(inventory)
    originals = deepcopy(inventory.get('unmerged_patches', inventory['patches']))
    policy = CONTINUOUS_SUPPORT_POLICY
    reviewer = SeatingPlatformReviewer(originals)
    by_owner, geometry = defaultdict(list), defaultdict(list)
    excluded = {}
    for patch in originals:
        evidence = reviewer.review(patch)
        if evidence:
            excluded[patch['patch_id']] = evidence
        if patch['category'] in policy['categories'] and not evidence:
            by_owner[patch['instance_path']].append(patch)
    for mesh in meshes:
        if mesh.instance_path not in by_owner:
            continue
        t = mesh.triangles
        normals = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]) * mesh.winding_sign
        norm = np.linalg.norm(normals, axis=1)
        slope = min(policy['max_slope_deg'], inventory['config']['max_slope_deg'])
        valid = (norm > 1e-10) & (normals[:, 2] >= norm*np.cos(np.deg2rad(slope)))
        geometry[mesh.instance_path].append(t[valid])
    replacements, consumed, aliases = {}, set(), {}
    for owner, patches in by_owner.items():
        if not geometry[owner]:
            continue
        triangles = np.concatenate(geometry[owner])
        triangles = triangles[(triangles[:, :, 2].min(axis=1) >= inventory['config']['min_height_m'])
                              & (triangles[:, :, 2].max(axis=1) <= inventory['config']['max_height_m'])]
        if not len(triangles):
            continue
        lo, hi = triangles[:, :, 2].min(axis=1), triangles[:, :, 2].max(axis=1)
        # Discovery rejects triangles spanning more than one height band. A
        # gentle connected surface can therefore extend above every surviving
        # discovery seed. Recover bounded components from the actual geometry,
        # rather than clipping that geometry at an already truncated seed top.
        bounded_components = []
        for connected in connected_triangles(triangles):
            low, high = float(connected[:, :, 2].min()), float(connected[:, :, 2].max())
            if high-low <= policy['max_height_range_m']+1e-9:
                projected = shapely.polygons(connected[:, :, :2])
                if shapely.area(projected).sum() < inventory['config']['min_patch_area_m2']:
                    continue
                for component in polygons(conservative_union(projected, obstacle=False)):
                    if component.area >= inventory['config']['min_patch_area_m2']:
                        bounded_components.append((component, low, high, connected))
        surfaces = {p['patch_id']: shape(p['support_polygon']) for p in patches}
        def within_height_window(patch, top):
            if patch['z'] <= top + 1e-9:
                return True
            # Discovery stores one upper bound for an entire height band,
            # including disconnected polygons elsewhere on the same furniture.
            # Only relax that bound when original triangles prove this polygon
            # has no surface above the reconstruction window. A real upper
            # layer must remain independent even with identical XY coverage.
            if patch['z'] - top > inventory['config']['plane_band_m'] + 1e-9:
                return False
            above = triangles[(lo >= patch.get('z_min', patch['z']) - 1e-9)
                              & (hi <= patch['z'] + 1e-9) & (hi > top + 1e-9)]
            surface = surfaces[patch['patch_id']]
            return not any(shape_poly.intersection(surface).area > 1e-8
                           for shape_poly in shapely.polygons(above[:, :, :2]))

        # Highest discovery level first gives one bounded window over a seat,
        # without depending on where a lower furniture part started scan bins.
        for seed in sorted(patches, key=lambda p: (-p['z'], p['patch_id'])):
            if seed['patch_id'] in consumed:
                continue
            top = seed['z']
            bottom = max(top-policy['max_height_range_m'], inventory['config']['min_height_m'])
            selected = triangles[(lo >= bottom-1e-9) & (hi <= top+1e-9)]
            if not len(selected):
                continue
            components = []
            for connected in connected_triangles(selected):
                projected = shapely.polygons(connected[:, :, :2])
                if shapely.area(projected).sum() < inventory['config']['min_patch_area_m2']:
                    continue
                components.extend((p, float(connected[:, :, 2].min()), float(connected[:, :, 2].max()), connected)
                                  for p in polygons(conservative_union(projected, obstacle=False)))
            # Full bounded components get first refusal; the windowed path
            # remains necessary for long ramps. Neither path fills mesh gaps.
            for component, actual_bottom, actual_top, component_triangles in sorted(bounded_components, key=lambda x: -x[2]) + sorted(components, key=lambda x: -x[2]):
                if seed['patch_id'] in consumed:
                    break
                if component.intersection(surfaces[seed['patch_id']]).area <= 1e-8:
                    continue
                component_bottom = max(actual_top-policy['max_height_range_m'], inventory['config']['min_height_m'])
                members = [p for p in patches if p['patch_id'] not in consumed
                           and p.get('z_min', p['z']) >= component_bottom-1e-9 and within_height_window(p, actual_top)
                           and p.get('z_min', p['z']) <= actual_top+1e-9
                           and p['z'] >= actual_bottom-1e-9
                           and p['z']-actual_top <= inventory['config']['plane_band_m']+1e-9
                           and component.intersection(surfaces[p['patch_id']]).area
                           >= policy['min_original_coverage']*surfaces[p['patch_id']].area]
                # XY overlap alone cannot assign a folded/stacked mesh layer
                # to this component. Demand its actual discovery-band triangles.
                proven = []
                tri_lo = component_triangles[:, :, 2].min(axis=1)
                tri_hi = component_triangles[:, :, 2].max(axis=1)
                for member in members:
                    local = component_triangles[(tri_lo >= member.get('z_min', member['z'])-1e-9)
                                                & (tri_hi <= member['z']+1e-9)]
                    evidence = shapely.union_all(shapely.polygons(local[:, :, :2]))
                    region = surfaces[member['patch_id']]
                    if evidence.intersection(region).area >= policy['min_original_coverage']*region.area:
                        proven.append(member)
                members = proven
                if not members or seed['patch_id'] not in {p['patch_id'] for p in members}:
                    continue
                # Do not create overlapping reconstructions around previously
                # assigned fragments, nor expand a recognized raised side strip.
                if any(component.intersection(surfaces[p['patch_id']]).area > 1e-8
                       for p in patches if p['patch_id'] in consumed):
                    continue
                representative = max(members, key=lambda p: (surfaces[p['patch_id']].area, p['patch_id']))
                if len(members) == 1 and component.area < surfaces[representative['patch_id']].area*(1+policy['min_area_gain_fraction']):
                    continue
                row = deepcopy(representative)
                ids = sorted(p['patch_id'] for p in members)
                row.update(z=actual_top, z_min=actual_bottom, support_polygon=mapping(component),
                           support_area_m2=component.area, region_ids=[], rejection=None,
                           mesh_paths=sorted({path for p in members for path in p['mesh_paths']}),
                           continuous_support=dict(rule=policy['rule'], source_patch_ids=ids,
                                                   height_range_bound_m=policy['max_height_range_m'],
                                                   actual_height_range_m=actual_top-actual_bottom,
                                                   max_slope_deg=slope))
                replacements[row['patch_id']] = row
                consumed.update(ids)
                aliases.update({pid:row['patch_id'] for pid in ids if pid != row['patch_id']})
    result['patches'] = []
    for patch in originals:
        pid = patch['patch_id']
        if pid in replacements:
            result['patches'].append(replacements[pid])
        elif pid not in consumed:
            if pid in excluded:
                patch['seating_exclusion_evidence'] = excluded[pid]
            result['patches'].append(patch)
    result['unmerged_patches'] = originals
    result['support_aliases'] = aliases
    result['continuous_support_policy'] = deepcopy(policy)
    result.setdefault('rescan_provenance', dict(
        previous_inventory_digest=hashlib.sha256(json.dumps(
            inventory, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        reason='continuous_support_reconstruction_from_original_meshes'))
    result['discovery_summary'] = inventory.get('discovery_summary', inventory.get('summary'))
    result['regions'] = []  # Reference regions are recomputed by the audit.
    for patch in result['patches']:
        patch['region_ids'] = []
        # Preserve the independently reviewed role of each original part.
        # Larger reconstructed seats must not redefine neighboring armrests.
        patch['seating_exclusion_evidence'] = excluded.get(patch['patch_id'])
    result['summary'] = dict(stage='reconstructed_candidates_before_audit', patch_count=len(result['patches']))
    result['scan_fingerprint'] = hashlib.sha256(json.dumps(
        dict(source=inventory['source'], config=inventory['config'], patches=result['patches'], policy=policy),
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return result
