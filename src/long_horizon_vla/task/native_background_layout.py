"""Per-surface native background proposals, independent of robot reachability."""
from collections import Counter
from dataclasses import asdict, replace

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, mapping, shape
from shapely.ops import unary_union

from .native_support_layout import NativeLayoutConfig, NativeLayoutSampler, NativePlacementGeometry, composite_support_instances
from long_horizon_vla.app.task.momanip.native_support_surfaces import DiscoveryConfig, horizontal_patches


def deduplicate_background_patches(patches, height_tolerance_m=.005):
    """Merge overlapping faces of one owner only within a bounded height band.

    Separate shelves, disjoint tops and holes remain separate/empty. Stable
    representative IDs and source IDs make the count change auditable.
    """
    groups = []
    for patch in sorted(patches, key=lambda p: (-shape(p['support_polygon']).area, p['patch_id'])):
        polygon = shape(patch['support_polygon'])
        matching = []
        for group in groups:
            members = group['members']
            if members[0]['instance_path'] != patch['instance_path']:
                continue
            tops = [p['z'] for p in members] + [patch['z']]
            bottoms = [p.get('z_min', p['z']) for p in members] + [patch.get('z_min', patch['z'])]
            if (max(tops)-min(tops) <= height_tolerance_m + 1e-10
                    and max(bottoms)-min(bottoms) <= height_tolerance_m + 1e-10
                    and group['polygon'].intersection(polygon).area > 1e-8):
                matching.append(group)
        # Do not transitively merge a chain spanning more than the tolerance.
        if matching:
            group = matching[0]
            group['members'].append(patch)
            group['polygon'] = unary_union([group['polygon'], polygon])
            for other in matching[1:]:
                combined = group['members'] + other['members']
                tops = [p['z'] for p in combined]
                bottoms = [p.get('z_min', p['z']) for p in combined]
                if (max(tops)-min(tops) <= height_tolerance_m + 1e-10
                        and max(bottoms)-min(bottoms) <= height_tolerance_m + 1e-10):
                    group['members'] = combined
                    group['polygon'] = unary_union([group['polygon'], other['polygon']])
                    groups.remove(other)
        else:
            groups.append(dict(members=[patch], polygon=polygon))
    result = []
    for group in groups:
        members, polygon = group['members'], group['polygon']
        row = dict(members[0])
        if len(members) > 1:
            row.update(support_polygon=mapping(polygon), support_area_m2=polygon.area,
                       z=max(p['z'] for p in members),
                       z_min=min(p.get('z_min', p['z']) for p in members),
                       mesh_paths=sorted({m for p in members for m in p.get('mesh_paths', [])}),
                       background_surface_merge=dict(
                           source_patch_ids=sorted(p['patch_id'] for p in members),
                           height_tolerance_m=height_tolerance_m))
        result.append(row)
    return sorted(result, key=lambda p: p['patch_id'])


def discover_background_inventory(runtime):
    """Scan furniture/fixture tops at all heights without access or IK masks.

    This inventory has a separate ID namespace and never changes target audits.
    Floor/ceiling meshes are not furniture supports. Actual-asset footprint and
    obstacle checks decide which of these geometric proposals can hold a prop.
    """
    cached = getattr(runtime, '_background_inventory', None)
    if cached is not None:
        return cached
    meshes = runtime.index.meshes
    high = max((float(m.triangles[:, :, 2].max()) for m in meshes if len(m.triangles)), default=1.4)
    config = replace(DiscoveryConfig(**runtime.inventory['config']), min_height_m=0., max_height_m=max(high + .01, .01))
    patches = []
    for candidate in horizontal_patches(meshes, config):
        polygon = candidate['support']
        patch = {k: v for k, v in candidate.items() if k != 'support'}
        patch.update(patch_id=f'bg{len(patches):05d}', support_polygon=mapping(polygon),
                     support_area_m2=polygon.area, region_ids=[], rejection=None)
        patches.append(patch)
    from .native_continuous_support import reconstruct_inventory
    inventory = reconstruct_inventory(dict(scene=runtime.inventory['scene'],
        source=runtime.inventory['source'], config=asdict(config), patches=patches), meshes)
    inventory['patches'] = deduplicate_background_patches(inventory['patches'])
    from .native_support_audit import digest
    inventory['background_surface_policy'] = 'same_owner_overlapping_band_5mm_v1'
    inventory['scan_fingerprint'] = digest(dict(
        patches=inventory['patches'], policy=inventory['background_surface_policy']))
    runtime._background_inventory = inventory
    return inventory


class BackgroundPlacementGeometry(NativePlacementGeometry):
    def check(self, patch_id, asset, yaw, xy):
        footprint, reason = super().check(patch_id, asset, yaw, xy)
        if reason:
            return footprint, reason
        patch = self.patches[patch_id]
        bottom = patch.get('z_min', patch['z'])
        if bottom < patch['z']:
            # A reconstructed bed/seat is not flat. During settling, an object
            # can meet a pillow below the patch's highest point even though its
            # initial pose is clear. Check that whole descent band as well.
            owners = composite_support_instances(self.patches.values(), patch,
                footprint, self.config.surface_epsilon_m)
            remaining = self._non_support_indexes[owners]
            expanded = footprint.buffer(self.config.obstacle_margin_m)
            obstacles, _ = remaining.projected(expanded.bounds, bottom,
                patch['z'] + self.config.surface_epsilon_m)
            if expanded.intersects(obstacles):
                return None, 'sampled_settling_volume_obstructed'
        return footprint, None

    def sample_center(self, patch_id, rng, *, asset=None, **kwargs):
        # Random clutter does not need an exact asset-specific Minkowski center
        # region for every asset/yaw/surface combination. Draw from the support
        # once and let check() enforce the SAME full-footprint containment and
        # obstruction predicates. This also preserves holes and overhang checks.
        return super().sample_center(patch_id, rng, asset=None, **kwargs)


class BackgroundLayoutSampler(NativeLayoutSampler):
    """Asset-level proposals, prioritizing unused assets on each furniture."""

    def _place(self, patch, available, placed, occupied, rng, diagnostics, *, role,
               target_platform_names=None):
        if role != 'scene_background':
            return super()._place(patch, available, placed, occupied, rng, diagnostics,
                                  role=role, target_platform_names=target_platform_names)
        usage = getattr(self, '_background_usage', {})
        owner_usage = usage.get(patch['instance_path'], Counter())
        scene_usage = getattr(self, '_background_scene_usage', Counter())
        width, area = self._support_shape_bounds[patch['patch_id']]
        available = [a for a in available
                     if self._asset_shape_bounds[a.object_id][0] <= width + 1e-10
                     and self._asset_shape_bounds[a.object_id][1] <= area + 1e-10]
        # Shuffle first: equal usage gives uniform asset proposals, irrespective
        # of instruction category size. Used assets remain a bounded fallback.
        order = [available[int(i)] for i in rng.permutation(len(available))]
        order.sort(key=lambda a: (owner_usage[a.object_id], scene_usage[a.object_id]))
        if not order:
            return None
        original = self.config
        try:
            self.config = replace(original, clutter_object_placement_retries=1)
            for i in range(original.clutter_object_placement_retries):
                asset = order[i % len(order)]
                obj = super()._place(patch, [asset], placed, occupied, rng, diagnostics,
                                     role=role, target_platform_names=target_platform_names)
                if obj is not None:
                    owner_usage[obj.object_id] += 1
                    scene_usage[obj.object_id] += 1
                    usage[patch['instance_path']] = owner_usage
                    self._background_usage = usage
                    self._background_scene_usage = scene_usage
                    return obj
        finally:
            self.config = original
        return None


def background_sampler(runtime, inventory=None):
    # Deliberately do not inherit reviewed IDs, center regions, access-floor
    # masks, A/B capacity, exposed-top-only, or the target semantic shortlist.
    inventory = runtime.inventory if inventory is None else inventory
    config = NativeLayoutConfig(
        single_target=True, target_platform_distractors_min=0,
        target_platform_distractors_max=0,
        scene_background_objects_min=0, scene_background_objects_max=0,
        background_footprint_precheck=True,
        categories=tuple(sorted({p['category'] for p in inventory['patches']})),
        furniture_drop_offset=runtime.sampler.config.furniture_drop_offset,
    )
    sampler = BackgroundLayoutSampler(inventory, list(runtime.sampler.assets), runtime.index, config)
    sampler.geometry = BackgroundPlacementGeometry(sampler.patches, runtime.index,
                                                   DiscoveryConfig(**inventory['config']))
    return sampler


def sample_per_support_background(sampler, rng, targets, *, minimum=0, maximum=4, target_patch=None,
                                  exclusion_distance_m=0., exclusion_polygon=None):
    """Draw a count for EVERY other retained surface; reuse assets with new IDs.

    Geometry failures reduce the realized count, with a per-surface audit. They
    never turn an unreachable face into an excluded face or reroll its count.
    Targets and their same-platform clutter are immutable. Background classes
    may repeat, except where they would make a target's instruction ambiguous.
    """
    if any(type(n) is not int for n in (minimum, maximum)) or not 0 <= minimum <= maximum <= 4:
        raise ValueError('Native background counts must satisfy 0 <= min <= max <= 4')
    if not np.isfinite(exclusion_distance_m) or exclusion_distance_m < 0:
        raise ValueError('Background exclusion distance must be finite and nonnegative')
    sampler._background_usage = {}
    sampler._background_scene_usage = Counter()
    target_patch = sampler.patch_map[targets.target_support_id] if target_patch is None else target_patch
    excluded = {o.support_instance_path for o in targets.objects}
    excluded.add(target_patch['instance_path'])
    target_polygon = shape(target_patch['support_polygon'])
    exclusion_polygon = target_polygon if exclusion_polygon is None else exclusion_polygon
    assets = {a.object_id: a for a in sampler.assets}
    placed, occupied = list(targets.objects), []
    for obj in placed:
        geom = assets[obj.object_id].geometry
        vertices = Rotation.from_quat(obj.quaternion_xyzw).apply(geom.vertices) + obj.position
        occupied.append((min(obj.center_xyz[2], vertices[:, 2].min()), vertices[:, 2].max(),
                         MultiPoint(vertices[:, :2]).convex_hull))
    patches = list(sampler.patches)
    rng.shuffle(patches)
    rows, sources = [], {}
    for patch in patches:
        # Textile/seat aliases of the target must not sneak background objects
        # onto the target platform merely because their USD prim differs.
        coincident = (abs(patch['z'] - target_patch['z']) <= sampler.geometry.config.surface_epsilon_m
                      and shape(patch['support_polygon']).intersection(target_polygon).area > 1e-10)
        if patch['instance_path'] in excluded or coincident:
            rows.append(dict(support_id=patch['patch_id'], requested_count=0, placed_count=0,
                             status='excluded_target_platform', failures={}))
            continue
        distance = float(shape(patch['support_polygon']).distance(exclusion_polygon))
        if exclusion_distance_m > 0 and distance <= exclusion_distance_m:
            rows.append(dict(support_id=patch['patch_id'], requested_count=0, placed_count=0,
                             status='excluded_target_proximity', target_distance_m=distance, failures={}))
            continue
        count = int(rng.integers(minimum, maximum + 1))
        diagnostics = Counter()
        before = len(placed)
        for _ in range(count):
            # A fresh list permits repeated assets and more instances than the
            # asset-pool size. Each successful draw gets its own physical body.
            obj = sampler._place(patch, list(sampler.assets), list(targets.objects), occupied, rng,
                                 diagnostics, role='scene_background')
            if obj is None:
                continue
            serial = len(sources)
            object_id = f'native_background_{serial:04d}__{obj.object_id}'
            sources[object_id] = obj.object_id
            placed.append(replace(obj, object_id=object_id,
                                  prim_path=f'/World/MomanipBackground_{serial:04d}'))
        actual = len(placed) - before
        rows.append(dict(support_id=patch['patch_id'], requested_count=count, placed_count=actual,
                         status='zero_draw' if count == 0 else 'placed' if actual == count else 'placement_shortfall',
                         failures=dict(diagnostics)))
    metadata = dict(policy='per_non_target_surface', count_min=minimum, count_max=maximum,
                    asset_sampling_policy=('uniform_assets_usage_priority_v1'
                        if isinstance(sampler, BackgroundLayoutSampler) else 'legacy'),
                    exclusion_distance_m=exclusion_distance_m,
                    robot_reachability_required=False, sampling_with_replacement=True,
                    preserves_target_instruction_uniqueness=True, surfaces=rows,
                    requested_count=sum(r['requested_count'] for r in rows), placed_count=len(sources),
                    instance_source_object_ids=sources)
    return tuple(placed[len(targets.objects):]), metadata
