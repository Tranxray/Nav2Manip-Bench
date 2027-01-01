"""v0.6.8 multi-target collection on audited native supports."""
import json
import hashlib
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, shape

from long_horizon_vla.common.path import STORAGE_ROOT
from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.native_cleanup_runtime import AutomaticNativeCleanup
from long_horizon_vla.task.native_cleanup_selection import CleanupSelection, NativeCleanupSelector, retained_inventory
from long_horizon_vla.task.native_support_layout import (
    GroupSupportChoice, NativeGroupLayout, NativeObjectPlacement, NativeLayoutConfig, NativeLayoutSamplingError, NativeLayoutSampler,
    composite_support_instances,
)
from long_horizon_vla.task.native_support_runtime import NativeSupportRuntime, native_line_of_sight
from long_horizon_vla.task.native_support_audit import SUPPORT_CATEGORIES, validate_report, cleanup_policy
from long_horizon_vla.task.native_robot_support import load_robot_profile
from long_horizon_vla.task.native_placement_plans import point_options, effective_support_regions
from long_horizon_vla.task.native_cleanup_worlds import load_placement_worlds as load_placement_plans
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state, find_joint_state, joint_position_map
from .momanip_pick_v0_6_task import MomanipPickV0_6Task, MomanipPickV0_6TaskConfig
from .native_pick_geometry import NativePickSurfaceSampler
from .momanip_clutter_layout import ClutterObjectPlacement
from .native_background import NativeBackgroundMixin
from .native_pair_fallback import NativePairFallbackMixin
from copy import deepcopy
from .scene_config import MomanipObjectSpec, MomanipPlatformSpec, default_object_specs


def native_object_specs():
    """Keep standalone native validation in the fixed v0.6.8 object catalog."""
    from long_horizon_vla.utils.momanip_asset_pools import read_pool
    root = Path(__file__).resolve().parents[4]
    config = json.loads((root / 'src/long_horizon_vla/config/momanip_pick_v0_6_8_mpi_global.json').read_text())
    descriptor = config['data_split']['assets']['object_pool']
    pool = read_pool(root / descriptor['path'], descriptor['sha256'])
    ids = {row['id'] for row in pool['objects'] if row['split'] in {'train', 'eval'}}
    return [spec for spec in default_object_specs(pickandplace_collision_mode="filtered") if spec.object_id in ids]


@dataclass
class MomanipPickV0_7TaskConfig(MomanipPickV0_6TaskConfig):
    native_support_only: bool = True
    native_placement_coverage_margin_m: float = 0.0  # Experimental settling allowance; validate before enabling.
    native_surface_flatness_candidates: bool = False  # Ranking only; awaiting full-task validation.
    native_pair_witness_surface_ranking: bool = False  # Include admission/fallback origins in flatness preference.
    native_operation_clearance_candidates: bool = False
    native_operation_corridor_padding_m: float = 0.08
    native_single_target: bool = False  # Explicit one-object diagnostic mode only.
    native_support_first: bool = True
    clutter_reset_layout_attempts: int = 6  # Bounded room for 6 -> 2 and a new support.
    target_assignment_retention_policy: str = "min_two_targets_v1"
    target_assignment_retry_limit: int = 0
    target_platform_distractors_min: int = 1
    target_platform_distractors_max: int = 5
    multi_target_count_schedule: tuple[int, ...] = (4, 2, 5, 3, 6)
    multi_target_open_multiside_probability: float = 0.7
    multi_target_support_contour_enabled: bool = True
    optional_target_access_enabled: bool = True
    initial_robot_contact_validation: bool = True
    clutter_target_pair_max_separation: float = 0.0
    # The original scene supplies context furniture; do not spawn added platforms.
    context_platforms_min: int = 0
    context_platforms_max: int = 0
    native_background_objects_min: int = 0
    native_background_objects_max: int = 4
    native_background_exclusion_distance_m: float = 2.0
    scene_cleanup_enabled: bool = False  # Native cleanup owns scene variants.
    recovery_enabled: bool = True
    shared_pick_baseline_version: str = "pick_v0.5.7"
    grasp_depth_strategy: str = "unified"
    grasp_depth_execution_enabled: bool = True
    grasp_preclose_check_enabled: bool = False
    platform_wall_spawn_align_object_yaw_for_grasp: bool = False
    grasp_min_accessible_side_alignment: float = -0.1736481776669303
    object_specs: list[MomanipObjectSpec] = field(
        default_factory=native_object_specs)
    platform_specs: list[MomanipPlatformSpec] = field(default_factory=list)
    furniture_surfaces: list = field(default_factory=list)
    distractor_enabled: bool = False
    far_spawn_enabled: bool = False
    native_support_inventory_root: str = str(STORAGE_ROOT / "momanip_native_support_inventory_v07")
    native_support_audit_root: str = str(STORAGE_ROOT / "momanip_native_support_audit")
    native_placement_plans_root: str = str(STORAGE_ROOT / "momanip_native_placement_plans")
    native_support_categories: tuple[str, ...] = SUPPORT_CATEGORIES
    native_validation_support_id: str | None = None
    native_cleanup_policy: str = "workspace"
    native_cleanup_cache_root: str = "outputs/momanip_v07_cleanup_cache"
    native_collision_radius_m: float = 2.0
    native_collision_max_triangles: int | None = None
    native_collision_backend: str = "rigid_flex"
    native_static_flex_cache: bool = False
    native_release_xml_cache: bool = False  # Paired lifecycle/export validation before enabling.
    native_share_scene_geometry: bool = False  # Exact-content sharing; paired validation first.
    native_navigation_batch_clearance: bool = False
    native_compact_candidate_dofs: bool = False  # Experimental until full lifecycle validation.
    native_settled_layout_retry_limit: int = 2
    native_reviewed_capacity_prefilter: bool = False  # Paired validation before default enablement.
    native_constructive_pair_prefilter: bool = True
    native_asset_specific_pair_candidates: bool = False  # Validate on rejected faces before enabling.
    native_pair_witness_fallback: bool = True
    native_support_plan_retry: bool = False  # Validate plan-aware reset scheduling first.
    native_support_count_round_robin: bool = True  # Prevent dense counts exhausting the reset budget.
    native_joint_spawn_sampling: bool = False  # Paired validation before default enablement.
    native_spawn_route_validation: bool = False  # Validate full-task paired outcomes before enabling.
    native_route_stand_budget: bool = False  # Reserve reset-route time for actual path queries.
    native_navigation_static_geometry: bool = False  # Paired validation before default enablement.
    native_layout_candidate_limit: int = 4
    native_shared_start_attempts: int = 4
    native_shared_start_timeout_s: float = 60.0
    native_visibility_observer_height_m: float = 1.25
    native_visibility_target_height_offset_m: float = 0.10
    native_obstacle_aware_candidates: bool = False  # Enable only in paired validation until proven.
    native_placement_guidance_enabled: bool = False  # Optional legacy experiment, not the shared collection path.
    native_placement_candidate_count: int = 12
    native_placement_uniform_probability: float = .15


class _NativeGroupCleanup(AutomaticNativeCleanup):
    """Reuse synchronized scene switching without VLN or A/B navigation probes."""
    def __init__(self, task, env):
        super().__init__(task, env)
        self.cleanup_config = cleanup_policy()
        self.selector = NativeCleanupSelector(self.original_runtime, self.cleanup_config)

    def _bind_live_navigation(self, env):
        # _activate already installs the synchronized navmesh and obstacles.
        # All motion is checked by the inherited physical Pick planner.
        self.task._navmesh_sampler.set_obstacle_obbs([])

    def sample_and_activate(self, env):
        if getattr(self.task.config, 'native_support_first', False):
            return self._sample_support_first(env)
        task = self.task
        task._native_runtime = self.original_runtime
        original = self.original_runtime.sampler
        if not original.target_patches:
            raise NativeLayoutSamplingError("native_scene_has_no_reviewed_support", {})
        count = 1
        if not task.config.native_single_target:
            schedule = task.config.multi_target_count_schedule
            task._count_schedule_index = getattr(task, '_count_schedule_index', 0)
            count = (schedule[task._count_schedule_index % len(schedule)] if schedule else
                     int(task._rng.integers(2, task.config.target_platform_distractors_max + 2)))
        task._requested_layout_target_count = count
        eligible, rejected, rejected_reasons = [], [], {}
        self._capacity_plans = {}
        fixed_support = task.config.native_validation_support_id
        for index, patch in enumerate(original.target_patches):
            if fixed_support is not None and patch['patch_id'] != fixed_support:
                continue
            reason, plans = self._support_count_check(patch, count)
            if plans is not None:
                self._capacity_plans[patch['patch_id']] = plans
            if reason is None:
                eligible.append(index)
            else:
                rejected.append(patch['patch_id'])
                rejected_reasons[patch['patch_id']] = reason
        task.task_info['native_support_capacity_prefilter'] = dict(
            requested_count=count, eligible_support_ids=[original.target_patches[i]['patch_id'] for i in eligible],
            rejected_support_ids=rejected, before_scene_activation=True,
            candidate_count=len(eligible) + len(rejected), eligible_count=len(eligible),
            rejected_count=len(rejected), rejected_reasons=rejected_reasons, lists_complete=True)
        history = getattr(task, '_native_capacity_history', [])
        history.append(deepcopy(task.task_info['native_support_capacity_prefilter']))
        task._native_capacity_history = history
        task.task_info['native_support_capacity_history'] = deepcopy(history)
        if not eligible:
            raise NativeLayoutSamplingError('native_no_support_for_requested_count',
                task.task_info['native_support_capacity_prefilter'])
        remaining = list(eligible)
        attempts = []
        for _ in range(task.config.native_layout_candidate_limit):
            support_id = task.config.native_validation_support_id
            if support_id is None:
                if not remaining:
                    remaining = list(eligible)
                weights = np.asarray(original.target_weights)[remaining]
                index = int(task._rng.choice(remaining,
                    p=weights / weights.sum() if weights.sum() > 0 else None))
                remaining.remove(index)
                support_id = original.target_patches[index]['patch_id']
            try:
                # Bind a concrete cleanup world before shared pose sampling.
                # Requested count and all poses remain owned by the shared loop.
                initial = self._sample_support_layout(support_id, count)
            except NativeLayoutSamplingError as exc:
                if exc.reason not in {'target_pair_draw_exhausted',
                                      'no_cleanup_plan_for_fixed_target',
                                      'variant_target_support_unavailable'}:
                    raise
                attempts.append(dict(support_id=support_id, reason=exc.reason,
                                     diagnostics=exc.diagnostics))
                if len(attempts) == task.config.native_layout_candidate_limit:
                    task.task_info['native_group_layout_sampling'] = dict(
                        requested_count=count, attempts=attempts)
                    raise NativeLayoutSamplingError(exc.reason, dict(
                        requested_count=count, attempts=attempts)) from exc
                continue
            attempts.append(dict(support_id=support_id, reason=None))
            task.task_info['native_group_layout_sampling'] = dict(
                requested_count=count, attempts=attempts)
            return self.activate_selection(env, initial)

    def _support_count_check(self, patch, count):
        task = self.task
        task._requested_layout_target_count = count
        spec = task._native_spec_for_patch(patch)
        indices = task._eligible_target_indices_for_platform(spec)
        reason = None
        plans = None
        if not indices:
            reason = 'no_eligible_object_pair_or_footprint'
        elif not task._scheduled_target_indices(spec, indices):
            reason = 'object_spacing_capacity'
        elif getattr(task.config, 'native_reviewed_capacity_prefilter', False):
            plans = self._capacity_filtered_plans(patch, count)
            if not plans:
                reason = 'reviewed_region_capacity'
        if reason is None and count >= 2 and getattr(task.config, 'native_constructive_pair_prefilter', False):
            verified = self._constructive_pair_plans(patch, indices)
            plans = [p for p in (plans if plans is not None else self._support_plans(patch['patch_id']))
                     if p['plan_id'] in verified]
            if not plans:
                reason = 'no_constructive_pair_witness'
        return reason, plans

    def _constructive_pair_plans(self, patch, indices):
        from .native_pair_admission import find_pair_witness, task_pair_poses
        from .native_pick_geometry import reviewed_pivot_region
        cache = getattr(self, '_pair_admission_cache', None)
        if cache is None:
            cache = self._pair_admission_cache = {}
            self._pair_pose_cache = {}
        pid = patch['patch_id']
        if pid not in cache:
            import shapely
            from shapely.ops import unary_union
            task = self.task
            spec = task._native_spec_for_patch(patch)
            half = task._platform_usable_half_extents(spec)
            rows = []
            for plan in self._support_plans(pid):
                index = self.original_runtime.index.excluding_instances(
                    set(plan['removed_surface']) | set(plan['removed_approach']))
                surface = shape(patch['support_polygon'])
                contact, _ = index.excluding_instances({patch['instance_path']}).projected(
                    surface.bounds, patch['z'], patch['z']+.003)
                obstacles = {}
                def clear_footprints(pose, footprints):
                    height = np.ceil(pose['height_m']/.05)*.05
                    if height not in obstacles:
                        obstacle, _ = index.projected(surface.bounds, patch['z']+.003,
                                                     patch['z']+height+.05)
                        obstacles[height] = unary_union([contact, obstacle]).buffer(.01)
                    return shapely.disjoint(footprints, obstacles[height])
                surface_ordering = []
                def order_origins(pose, origins):
                    from .native_surface_flatness import rank_surface_candidates
                    vertices = Rotation.from_euler('z', pose['yaw_rad']).apply(
                        self.original_runtime.assets[pose['object_id']].geometry.vertices)
                    ordered, details = rank_surface_candidates(
                        list(origins), index, patch['instance_path'], vertices,
                        np.zeros(2), np.eye(2), surface_z=patch['z'],
                        height_band=self.cleanup_config.support_contact_tolerance_m)
                    surface_ordering.append(dict(object_id=pose['object_id'],
                        yaw_rad=pose['yaw_rad'], candidates=len(origins),
                        scored=sum(d is not None for d in details),
                        best=details[0], rule='ranking_only_all_admitted_origins_retained'))
                    return ordered
                result = find_pair_witness(shape(patch['support_polygon']), reviewed_pivot_region(plan, inward_margin=getattr(task.config, "native_placement_coverage_margin_m", 0.)),
                    task_pair_poses(task, self.original_runtime.assets, indices,
                                    pose_cache=self._pair_pose_cache),
                    lambda a, b: task._effective_target_pair_constraints(half, a, b),
                    margin=task._clutter_surface_margin(spec), footprint_filter=clear_footprints,
                    refine_origin_candidates=task.config.native_asset_specific_pair_candidates,
                    origin_order=order_origins if (getattr(task.config, 'native_surface_flatness_candidates', False)
                        and getattr(task.config, 'native_pair_witness_surface_ranking', False)) else None)
                if surface_ordering:
                    result['surface_candidate_ordering'] = surface_ordering
                rows.append(dict(plan_id=plan['plan_id'], **result))
            cache[pid] = rows
        self.task.task_info.setdefault('native_constructive_pair_admission', {})[pid] = deepcopy(cache[pid])
        return {r['plan_id'] for r in cache[pid] if r['passed']}

    def _publish_support_sampling(self, state):
        self.task.task_info['native_support_sampling'] = deepcopy({
            k: v for k, v in state.items() if k != 'plans'})

    def _sample_support_first(self, env):
        """Choose a support at minimum admission, then choose its object count.

        Count weights favour dense layouts without requiring the maximum. A
        failed shared reset visits the next smaller feasible count on this
        support. With plan retries, untried plans return to the end of the
        count queue so dense layouts cannot starve minimum-count placement.
        """
        task = self.task
        task._native_runtime = self.original_runtime
        original = self.original_runtime.sampler
        minimum = 1 if task.config.native_single_target else 2
        maximum = 1 if task.config.native_single_target else min(
            6, 1 + task.config.target_platform_distractors_max)
        state = getattr(task, '_native_support_sampling_state', None)
        if state is None:
            eligible, rejected, reasons = [], [], {}
            fixed = task.config.native_validation_support_id
            # A fixed-support experiment never draws another support. Avoid
            # computing unrelated constructive witnesses in that mode only;
            # normal collection still evaluates every candidate support.
            candidates = [p for p in original.target_patches
                          if fixed is None or p['patch_id'] == fixed]
            for patch in candidates:
                reason, _ = self._support_count_check(patch, minimum)
                pid = patch['patch_id']
                (rejected if reason else eligible).append(pid)
                if reason:
                    reasons[pid] = reason
            task._native_support_sampling_state = state = dict(
                policy='support_first', minimum_count=minimum, maximum_count=maximum,
                count_weight_policy='count_squared',
                candidate_scope=('all_candidate_supports' if fixed is None else 'requested_support'),
                requested_support_id=fixed, scene_candidate_count=len(original.target_patches),
                candidate_support_ids=[p['patch_id'] for p in candidates],
                eligible_support_ids=eligible, rejected_support_ids=rejected,
                rejected_reasons=reasons, candidate_count=len(candidates),
                eligible_count=len(eligible), rejected_count=len(rejected),
                lists_complete=True, attempts=[], tried_support_ids=[], support_draws=[],
                selected_support_id=None, remaining_counts=[], plans={})
        task.task_info['native_support_capacity_prefilter'] = dict(
            requested_count=minimum, scope='minimum_support_admission',
            **{k: deepcopy(state[k]) for k in ('candidate_scope', 'requested_support_id',
               'scene_candidate_count', 'candidate_count', 'eligible_count',
               'rejected_count', 'eligible_support_ids', 'rejected_support_ids',
               'rejected_reasons', 'lists_complete')})
        patches = {p['patch_id']: p for p in original.target_patches}
        weights = dict(zip(patches, original.target_weights))
        while True:
            if not state['remaining_counts']:
                fixed = task.config.native_validation_support_id
                choices = [p for p in state['eligible_support_ids']
                           if p not in state['tried_support_ids'] and (fixed is None or p == fixed)]
                if not choices or len(state['tried_support_ids']) >= task.config.native_layout_candidate_limit:
                    self._publish_support_sampling(state)
                    raise NativeLayoutSamplingError('native_support_first_sampling_exhausted',
                        task.task_info['native_support_sampling'])
                probabilities = np.array([weights[p] for p in choices], dtype=float)
                pid = choices[int(task._rng.choice(len(choices), p=(
                    probabilities / probabilities.sum() if probabilities.sum() else None)))]
                state['selected_support_id'] = pid
                state['tried_support_ids'].append(pid)
                checks, feasible, state['plans'] = [], [], {}
                for count in range(minimum, maximum + 1):
                    reason, plans = self._support_count_check(patches[pid], count)
                    checks.append(dict(count=count, reason=reason, eligible=reason is None))
                    if reason is None:
                        feasible.append(count)
                        if plans is not None:
                            state['plans'][count] = plans
                if not feasible:
                    raise RuntimeError('Support minimum admission changed during count selection')
                probabilities = np.square(np.asarray(feasible, dtype=float))
                selected = int(task._rng.choice(feasible, p=probabilities / probabilities.sum()))
                state['remaining_counts'] = sorted([n for n in feasible if n <= selected], reverse=True)
                state.setdefault('support_draws', []).append(dict(support_id=pid,
                    category=patches[pid].get('category'), capacity_checks=checks,
                    feasible_counts=feasible, sampled_count=selected))
            pid = state['selected_support_id']
            retry_plans = task.config.native_support_plan_retry
            count = state['remaining_counts'][0] if retry_plans else state['remaining_counts'].pop(0)
            task._requested_layout_target_count = count
            task._scheduled_layout_target_count = count
            task._count_schedule_index = getattr(task, '_count_schedule_index', 0)
            task._count_slot_reset_attempts = 0
            task._layout_count_adjustment_reason = 'native_support_first'
            self._capacity_plans = {pid: state['plans'][count]} if count in state['plans'] else {}
            if retry_plans:
                plans = self._capacity_plans.get(pid, self._support_plans(pid))
                pending = state.setdefault('remaining_plan_ids', {})
                key = f'{pid}:{count}'
                if key not in pending:
                    pending[key] = [plan['plan_id'] for plan in plans]
                remaining = pending[key]
                self._capacity_plans = {pid: [plan for plan in plans
                                             if plan['plan_id'] in remaining]}
                if not self._capacity_plans[pid]:
                    state['remaining_counts'].pop(0)
                    continue
            attempt = dict(support_id=pid, requested_count=count, stage='geometry', reason=None)
            state['attempts'].append(attempt)
            self._publish_support_sampling(state)
            try:
                initial = self._sample_support_layout(pid, count)
            except NativeLayoutSamplingError as exc:
                if exc.reason not in {'target_pair_draw_exhausted', 'no_cleanup_plan_for_fixed_target',
                                      'variant_target_support_unavailable'}:
                    raise
                attempt['reason'] = exc.reason
                if retry_plans:
                    # These structural sampling failures precede a usable
                    # selection; do not loop indefinitely on the same count.
                    state['remaining_counts'].pop(0)
                self._publish_support_sampling(state)
                continue
            if retry_plans:
                selected_plan = initial.trace[0]['placement_plan_id']
                remaining.remove(selected_plan)
                attempt['placement_plan_id'] = selected_plan
                attempt['remaining_plan_ids_for_count'] = list(remaining)
                if task.config.native_support_count_round_robin:
                    state['remaining_counts'].pop(0)
                    if remaining:
                        state['remaining_counts'].append(count)
                elif not remaining:
                    state['remaining_counts'].pop(0)
                attempt['next_count_queue'] = list(state['remaining_counts'])
            attempt['stage'] = 'shared_placement'
            self._publish_support_sampling(state)
            return self.activate_selection(env, initial)

    def _support_plans(self, support_id):
        return getattr(self.task, '_native_placement_plans', {}).get(support_id) or [
            dict(self.task._native_audit_rows[support_id], plan_id='audited')]

    def _capacity_filtered_plans(self, patch, count):
        from .native_pick_geometry import reviewed_pivot_region
        from .native_plan_capacity import reviewed_capacity_bound
        task = self.task
        plans = self._support_plans(patch['patch_id'])
        if count <= 1:
            return plans
        half = task._platform_usable_half_extents(task._native_spec_for_patch(patch))
        if half is None:
            return plans
        # Every admitted radius is <= min(half). In the shared pair rule,
        # available clearance = 2*max(half)-2*(first_radius+second_radius).
        # Bound its adaptive clearance from below; unlike pair min distance,
        # this clearance is applied against *every* previously placed target.
        available_clearance_lower = 2*float(np.max(half))-4*float(np.min(half))
        minimum_distance = min(float(task.config.clutter_target_clearance),
            max(float(task.config.clutter_object_clearance), .5*available_clearance_lower))
        offsets = [np.linalg.norm(self.original_runtime.assets[spec.object_id].geometry.pivot)
                   for spec in task._object_specs]
        offset_bound = max(offsets, default=0.)
        if not np.isfinite(offset_bound):
            return plans
        kept, diagnostics = [], []
        for plan in plans:
            result = reviewed_capacity_bound(reviewed_pivot_region(plan, inward_margin=getattr(task.config, "native_placement_coverage_margin_m", 0.)), count,
                minimum_distance, float(offset_bound))
            diagnostics.append(dict(plan_id=plan['plan_id'], **result))
            if result['possible']:
                kept.append(plan)
        task.task_info.setdefault('native_reviewed_plan_capacity', {})[patch['patch_id']] = dict(
            requested_count=count, minimum_origin_distance=minimum_distance,
            pivot_offset_bound=float(offset_bound), plans=diagnostics)
        return kept

    def _sample_support_layout(self, support_id, count):
        """Select geometry/world only; the shared Pick sampler draws all poses."""
        task = self.task
        original = self.original_runtime.sampler
        if support_id not in task._native_audit_rows:
            raise NativeLayoutSamplingError('support_has_no_robot_review', {'support_id': support_id})
        plans = getattr(self, '_capacity_plans', {}).get(support_id, self._support_plans(support_id))
        plan = plans[int(task._rng.integers(len(plans)))]
        layout = NativeGroupLayout(original.scene, original.scan_fingerprint,
            task._native_group_choice, support_id, (), count, 0, len(original.target_patches))
        task._native_cleanup_candidates = []
        task._native_cleanup_planned = False
        task._native_robot_witness = None
        return CleanupSelection(layout, tuple(sorted(plan['removed_surface'])),
            tuple(sorted(plan['removed_approach'])),
            ({'scope': 'shared_placement_geometry', 'audit_id': task._native_audit['audit_id'],
              'placement_plan_id': plan['plan_id'], 'covered_target_prims': []},), 'workspace')

    def finalize_shared_layout(self, targets):
        """Keep only cleanup worlds preserving every shared-sampled object."""
        task = self.task
        plans = self._support_plans(targets.target_support_id)
        candidates = []
        selected_id = task._native_selected_cleanup.trace[0]['placement_plan_id']
        for plan in plans:
            removed = set(plan['removed_surface']) | set(plan['removed_approach'])
            geometry = NativeLayoutSampler(
                retained_inventory(self.original_runtime.inventory, removed),
                list(self.original_runtime.assets.values()),
                self.original_runtime.index.excluding_instances(removed),
                self.original_runtime.sampler.config).geometry
            if any(task._native_pose_geometry_reason(geometry, obj) for obj in targets.objects):
                continue
            covered = [obj.prim_path for obj in targets.objects
                       if point_options([plan], obj.center_xyz[:2])]
            if not covered:
                continue
            candidates.append(CleanupSelection(targets, tuple(sorted(plan['removed_surface'])),
                tuple(sorted(plan['removed_approach'])),
                ({'scope': 'shared_placement_geometry', 'audit_id': task._native_audit['audit_id'],
                  'placement_plan_id': plan['plan_id'], 'covered_target_prims': covered},), 'workspace'))
        selected = next((p for p in candidates if p.trace[0]['placement_plan_id'] == selected_id), None)
        if selected is None or targets.objects[0].prim_path not in selected.trace[0]['covered_target_prims']:
            raise NativeLayoutSamplingError('no_cleanup_plan_for_shared_layout', {})
        task._native_layout = targets
        task._native_cleanup_candidates = candidates
        task._native_selected_cleanup = selected
        task._native_cleanup_selection = selected.payload()

    @staticmethod
    def capture_dynamics(env):
        sim = env._require_simulator()
        model, data = sim.model._model, sim.data._data
        return {model.joint(i).name: data.qvel[model.jnt_dofadr[i]:
                model.jnt_dofadr[i+1] if i+1 < model.njnt else model.nv].copy()
                for i in range(model.njnt)}

    def activate_selection(self, env, selection, snapshot=None, dynamics=None):
        manifest, path, runtime = self._materialize(selection)
        layout = replace(selection.targets, scan_fingerprint=runtime.inventory['scan_fingerprint'])
        if snapshot is not None:
            simulator = env._require_simulator()
            if simulator.physics_callback_exists('momanip_self_collision'):
                simulator.remove_physics_callback('momanip_self_collision')
            env.self_collision_checker = None
        self._activate(env, manifest, path, runtime)
        runtime.assets.update(getattr(self.task, '_native_background_assets', {}))
        self.task._native_layout = layout
        self.task._native_cleanup_selection = selection.payload()
        self.task._native_selected_cleanup = selection
        if snapshot is not None:
            self.task._install_native_runtime(env)
            self.task._restore_native_candidate_physics(env, layout)
            from .native_sampling_clock import restore_snapshot_preserving_sampling
            restore_snapshot_preserving_sampling(env, snapshot)
            sim = env._require_simulator()
            robot = sim.get_robot(env.robot_prim_path)
            # PhysicsSnapshot's setter only applies measured joint states. Restore
            # controller targets separately without teleporting the actual joints.
            target = find_joint_state(snapshot, env.robot_prim_path, use_target=True)
            velocities = sim.data._data.qvel.copy()
            if target is not None:
                if target.positions is not None:
                    robot.set_joint_positions(target.positions, target.names, immediate=False, interpolation='none')
                if target.velocities is not None:
                    robot.set_joint_velocities(target.velocities, target.names, immediate=False)
            sim.data._data.qvel[:] = velocities
            if dynamics is not None:
                model = sim.model._model
                for name, values in dynamics.items():
                    joint = model.joint(name)
                    start = int(model.jnt_dofadr[joint.id])
                    sim.data._data.qvel[start:start+len(values)] = values
            sim.data._data.time = snapshot.simulation_time
            sim.forward()
            restored = sim.get_physics_snapshot()
            env._latest_snapshot = restored
            for prim in (env.robot_prim_path, *(obj.prim_path for obj in layout.objects)):
                before, after = (find_rigid_body_state(s, prim) for s in (snapshot, restored))
                if (before is None or after is None
                        or not np.allclose(before.position, after.position, atol=1e-6, rtol=0)
                        or not np.isclose(abs(np.dot(before.orientation, after.orientation)), 1., atol=1e-6)):
                    raise RuntimeError(f'Cleanup world changed the shared pose: {prim}')
            for use_target in (False, True):
                before, after = (joint_position_map(find_joint_state(s, env.robot_prim_path, use_target=use_target))
                                 for s in (snapshot, restored))
                if before.keys() != after.keys() or any(not np.isclose(before[k], after[k], atol=1e-6, rtol=0) for k in before):
                    raise RuntimeError(f'Cleanup world changed the shared robot joint state (target={use_target})')
            env._start_self_collision_monitor()
            self.task._publish_native_support_geometry()
            runtime.assert_snapshot_world(env._require_simulator(), layout)
        return layout

    def settled_coverage_reason(self, selection, snapshot):
        """Cheap target coverage check, independent of the active cleanup world."""
        obj = next((obj for obj in selection.targets.objects
                    if obj.prim_path == self.task._target_prim_path), None)
        if obj is None:
            return 'missing_settled_target'
        state = find_rigid_body_state(snapshot, obj.prim_path)
        if state is None:
            return 'missing_settled_target'
        asset = self.original_runtime.assets[obj.object_id].geometry
        center = (Rotation.from_quat(state.orientation).apply(asset.pivot)
                  + np.asarray(state.position))[:2]
        plans = self.task._native_placement_plans.get(obj.support_id) or [
            dict(self.task._native_audit_rows[obj.support_id], plan_id='audited')]
        if selection.trace[0]['placement_plan_id'] not in {
                option['plan_id'] for option in point_options(plans, center)}:
            return 'settled_target_outside_plan_coverage'
        return None

    def settled_candidate_reason(self, selection, snapshot):
        """Recheck coverage and retained geometry after the target has settled."""
        task_info = getattr(self.task, 'task_info', None)
        if isinstance(task_info, dict):
            task_info.pop('native_settled_geometry_failure', None)
        for obj in selection.targets.objects:
            if obj.role == 'scene_background':
                continue
            reason = self._settled_object_reason(selection, snapshot, obj)
            if reason:
                return reason
        return None

    def _settled_object_reason(self, selection, snapshot, obj):
        state = find_rigid_body_state(snapshot, obj.prim_path)
        if state is None:
            return 'missing_settled_target'
        runtime = self.task._native_runtime
        asset_geometry = runtime.assets[obj.object_id].geometry
        rotation = Rotation.from_quat(state.orientation)
        vertices = rotation.apply(asset_geometry.vertices) + np.asarray(state.position)
        footprint = MultiPoint(vertices[:, :2]).convex_hull
        # Coverage uses the placement pivot, not the world AABB center, which
        # moves under yaw for asymmetric objects even without any translation.
        center = (rotation.apply(asset_geometry.pivot) + np.asarray(state.position))[:2]
        plan_id = selection.trace[0]['placement_plan_id']
        if obj.role == 'target_candidate':
            plans = getattr(self.task, '_native_placement_plans', {}).get(obj.support_id) or [
                dict(self.task._native_audit_rows[obj.support_id], plan_id='audited')]
            if obj.prim_path == getattr(self.task, '_target_prim_path', obj.prim_path) and plan_id not in {o['plan_id'] for o in point_options(plans, center)}:
                return 'settled_target_outside_plan_coverage'
        geometry = (self.task._native_background_geometry(runtime)
                    if obj.role == 'scene_background' else runtime.sampler.geometry)
        patch = geometry.patches[obj.support_id]
        if not shape(patch['support_polygon']).covers(footprint):
            return 'settled_target_outside_support'
        owners = composite_support_instances(geometry.patches.values(), patch, footprint,
            geometry.config.surface_epsilon_m, reference_z=obj.center_xyz[2])
        remaining = runtime.index.excluding_instances(owners)
        expanded = footprint.buffer(geometry.config.obstacle_margin_m)
        obstacles, paths = remaining.projected(expanded.bounds,
            float(vertices[:, 2].min()), float(vertices[:, 2].max()) + geometry.config.overhead_margin_m)
        if not expanded.intersects(obstacles):
            return None
        # Diagnose the exact retained instances, not every mesh returned by
        # the broad-phase bounding-box query. Keep the admission predicate.
        from long_horizon_vla.app.task.momanip.native_support_surfaces import ObstacleIndex
        hits = []
        path_set = set(paths)
        for mesh in remaining.meshes:
            if mesh.prim_path not in path_set:
                continue
            projected, _ = ObstacleIndex([mesh]).projected(expanded.bounds,
                float(vertices[:, 2].min()), float(vertices[:, 2].max()) + geometry.config.overhead_margin_m)
            if expanded.intersects(projected):
                hits.append(dict(instance=mesh.instance_path, mesh=mesh.prim_path,
                                 intersection_area_m2=float(expanded.intersection(projected).area)))
        task_info = getattr(self.task, 'task_info', None)
        if isinstance(task_info, dict):
            task_info['native_settled_geometry_failure'] = dict(
                reason='settled_target_obstructed', object_id=obj.object_id,
                object_prim=obj.prim_path, current_target_prim=getattr(self.task, '_target_prim_path', None),
                support_id=obj.support_id, placement_plan_id=plan_id,
                position=np.asarray(state.position).tolist(),
                orientation=np.asarray(state.orientation).tolist(),
                bottom_z=float(vertices[:, 2].min()), support_z=float(patch['z']),
                obstacle_margin_m=float(geometry.config.obstacle_margin_m),
                overhead_margin_m=float(geometry.config.overhead_margin_m),
                obstructing_meshes=hits, check='buffered_horizontal_projection_in_height_band')
        return 'settled_target_obstructed'



class MomanipPickV0_7Task(NativePairFallbackMixin, NativeBackgroundMixin, MomanipPickV0_6Task):
    name = "momanip_pick_v0_7"
    @property
    def target_assignment_pairing_enabled(self):
        return not self.config.native_single_target and super().target_assignment_pairing_enabled

    @property
    def multi_target_assignment_enabled(self):
        return not self.config.native_single_target and super().multi_target_assignment_enabled

    @staticmethod
    def _validate_clutter_config(config):
        if config.native_single_target:
            config = replace(config, multi_target_count_schedule=(),
                             target_assignment_retention_policy="accepted_single_v1")
        MomanipPickV0_6Task._validate_clutter_config(config, require_platform_pool=False)
    _RECOVERY_CONTEXT_ATTRS = MomanipPickV0_6Task._RECOVERY_CONTEXT_ATTRS + (
        "_native_layout", "_native_group_choice", "_native_scene_variant", "_native_cleanup_selection", "_native_robot_witness", "_native_cleanup_candidates", "_native_cleanup_planned", "_native_selected_cleanup",
        "_native_background_specs", "_native_background_assets", "_native_background_sampling",
    )

    def __init__(self, config=None, *, agent=None):
        config = config or MomanipPickV0_7TaskConfig()
        if (not np.isfinite(config.native_background_exclusion_distance_m)
                or config.native_background_exclusion_distance_m < 0):
            raise ValueError('Native background exclusion distance must be finite and nonnegative')
        if (any(type(n) is not int for n in (config.native_background_objects_min, config.native_background_objects_max))
                or not 0 <= config.native_background_objects_min <= config.native_background_objects_max <= 4):
            raise ValueError('Native background counts must satisfy 0 <= min <= max <= 4')
        if config.native_single_target:
            config = replace(config, target_platform_distractors_min=0,
                             target_platform_distractors_max=0, multi_target_count_schedule=())
        if config.shared_pick_baseline_version != "pick_v0.5.7":
            raise ValueError("Pick v0.7 requires the v0.5.7 behavior baseline")
        if config.distractor_enabled or config.platform_specs or config.furniture_surfaces or config.scene_cleanup_enabled:
            raise ValueError("Pick v0.7 requires native supports and native cleanup")
        if config.native_cleanup_policy != "workspace":
            raise ValueError("Pick v0.7 requires a cleared target workspace")
        if config.native_collision_backend not in {"prisms", "rigid_flex"}:
            raise ValueError("Unknown native collision backend")
        if not 1 <= config.native_placement_candidate_count <= 64 or not 0 < config.native_placement_uniform_probability <= 1:
            raise ValueError("Invalid native placement preference budget")
        if (not np.isfinite(config.native_collision_radius_m)
                or config.native_collision_radius_m < 2.
                or (config.native_collision_max_triangles is not None
                    and (not isinstance(config.native_collision_max_triangles, int)
                         or config.native_collision_max_triangles < 1))
                or config.native_settled_layout_retry_limit < 0
                or not isinstance(config.native_layout_candidate_limit, int)
                or not 1 <= config.native_layout_candidate_limit <= 16
                or not isinstance(config.native_shared_start_attempts, int)
                or not 1 <= config.native_shared_start_attempts <= 16
                or not np.isfinite(config.native_shared_start_timeout_s)
                or config.native_shared_start_timeout_s <= 0
                or not np.isfinite(config.native_visibility_observer_height_m)
                or config.native_visibility_observer_height_m <= 0
                or not np.isfinite(config.native_visibility_target_height_offset_m)
                or config.native_visibility_target_height_offset_m < 0):
            raise ValueError("Invalid native placement or collision budget")
        # This sampler supplies geometry only. Pair/count capacity belongs to
        # the shared Pick sampler, including its adaptive spacing policy.
        self._native_config = NativeLayoutConfig(
            single_target=True, exposed_top_only=False, native_support_probability=1.,
            target_platform_distractors_min=0, target_platform_distractors_max=0,
            scene_background_objects_min=0, scene_background_objects_max=0,
            categories=tuple(config.native_support_categories), furniture_drop_offset=config.furniture_drop_offset,
        )
        self._native_runtime = self._native_cleanup = self._native_layout = None
        self._native_scene_variant = self._native_cleanup_selection = None
        self._native_robot_witness = None
        self._native_cleanup_candidates = []
        self._native_cleanup_planned = False
        self._native_background_specs = []
        self._native_background_assets = {}
        self._native_background_sampling = None
        self._native_group_choice = GroupSupportChoice("native", 1.)
        super().__init__(config, agent=agent)
        self._distractor_prim_path = None

    def _ensure_native_runtime(self, env):
        if self._native_runtime is not None:
            return
        scene = json.loads(Path(env.scene_config_path).read_text())
        if scene.get("info", {}).get("native_scene_variant"):
            raise ValueError("v0.7 clean reset requires the original Astra scene")
        sources = [Path(o["usd_path"]) for o in scene["objects"]
                   if o.get("semantic_label") == "astranavsim_scene"]
        if len(sources) != 1:
            raise ValueError("Pick v0.7 requires one AstraNavSim scene")
        inventory = Path(self.config.native_support_inventory_root) / "scenes" / (sources[0].parent.parent.name + ".json")
        audit_path = Path(self.config.native_support_audit_root) / "scenes" / inventory.name
        if not audit_path.exists():
            raise ValueError(f"Native support audit missing: {audit_path}; run scripts/audit_momanip_native_supports.py")
        report = json.loads(audit_path.read_text())
        from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile
        robot_profile = load_robot_profile()
        if any(not np.isclose(value, robot_profile['navigation_pose'].get(name, 0.))
               for name, value in self._INIT_JOINT_POSITIONS.items()):
            raise ValueError('Initial robot posture differs from the offline support review')
        if get_momanip_galbot_asset_profile().robot_asset_family != robot_profile['robot_family']:
            raise ValueError('Active robot differs from the offline support review profile')
        placement_path = Path(self.config.native_placement_plans_root) / 'scenes' / inventory.name
        self._native_placement_plans = load_placement_plans(placement_path, report)
        placement_data = json.loads(placement_path.read_text()) if placement_path.exists() else {}
        placement_provenance = {k:placement_data[k] for k in ('schema','digest','implementation_digest') if k in placement_data}
        if placement_data:
            placement_provenance.update(path=str(placement_path), world_merge_sha256=hashlib.sha256(
                Path(__file__).parents[1].joinpath('native_cleanup_worlds.py').read_bytes()).hexdigest())
        if placement_data:
            from long_horizon_vla.task.native_furniture_access import load_supplement
            extra = load_supplement(placement_path, placement_data, report)
            if extra:
                placement_provenance['furniture_review'] = {k:extra[k] for k in ('digest', 'implementation_digest')}
        regions = effective_support_regions(report, self._native_placement_plans)
        if not regions:
            raise NativeLayoutSamplingError("native_scene_has_no_reviewed_support", {"audit": str(audit_path)})
        runtime = NativeSupportRuntime(
            inventory, sources[0], self._object_specs, self._native_config,
            radius=self.config.native_collision_radius_m,
            max_triangles=self.config.native_collision_max_triangles,
            collision_backend=self.config.native_collision_backend,
            static_flex_cache=self.config.native_static_flex_cache,
            compact_candidate_dofs=self.config.native_compact_candidate_dofs,
        )
        validate_report(report, runtime.inventory, runtime.index.meshes,
                        self.config.native_support_categories, scene_dir=sources[0].parent.parent)
        allowed = tuple(regions)
        self._native_config = replace(self._native_config, reviewed_support_ids=allowed,
            reviewed_center_regions=regions, access_floor_xy=None)
        self._native_audit_rows = {p['patch_id']: p for p in report['patches'] if p['patch_id'] in regions}
        runtime.sampler = NativeLayoutSampler(runtime.inventory, list(runtime.assets.values()),
                                               runtime.index, self._native_config)
        self._native_audit = {"audit_id": report["audit_id"], "path": str(audit_path),
                              "approved_support_count": len(allowed), "scope": report["scope"],
                              "placement_plans": placement_provenance,
                              "support_collision_model": report["policy"]["support_collision_model"],
                              "soft_material_deformation_validated": report["policy"]["soft_material_deformation_validated"]}
        self._native_support_candidate_inventory = dict(
            audit_id=report['audit_id'], audit_allowed_support_ids=report['allowed_support_ids'],
            effective_reviewed_support_ids=list(allowed),
            runtime_candidate_support_ids=[p['patch_id'] for p in runtime.sampler.target_patches],
            audit_count=len(report['allowed_support_ids']), effective_count=len(allowed),
            runtime_candidate_count=len(runtime.sampler.target_patches), lists_complete=True)
        self._native_runtime = runtime
        self.config.scene_id = runtime.inventory["scene"]

    def reset(self, env, episode_id=None, *, seed=None, snapshot=None):
        if snapshot is not None:
            request = self._pending_target_assignment_request or self._pending_recovery_request
            if request is not None:
                attrs = request.task_context["attrs"]
                selection = attrs["_native_selected_cleanup"]
                self._native_cleanup.activate_selection(env, selection)
                self._native_layout = deepcopy(attrs["_native_layout"])
                self._install_native_runtime(env)
                self._restore_native_candidate_physics(env, self._native_layout)
            if self._native_runtime is None or self._native_layout is None:
                raise RuntimeError("Native recovery requires captured scene and layout")
            self._native_runtime.assert_snapshot_world(env._require_simulator(), self._native_layout)
        else:
            self._native_layout = None
            self._native_support_sampling_state = None
            self._native_capacity_history = []
        result = super().reset(env, episode_id, seed=seed, snapshot=snapshot)
        state = getattr(self, '_native_support_sampling_state', None)
        if snapshot is None and state and state['attempts']:
            state['attempts'][-1]['stage'] = 'reset_complete'
            self._native_cleanup._publish_support_sampling(state)
        return result

    def _restore_native_candidate_physics(self, env, layout):
        # Snapshots contain mjData, not model masks, gravity compensation or
        # contact parameters. Every native model rebuild needs both policies.
        self._episode_active_candidate_prims = {obj.prim_path for obj in layout.objects
                                                if obj.role != 'scene_background'}
        self._configure_candidate_pool(env)
        self._target_contact_params.apply_to_targets(
            env._require_simulator(),
            [obj.prim_path for obj in layout.objects if obj.role == 'target_candidate'],
        )

    def _restore_recovery_scene_context(self, context, env):
        native_context = deepcopy(context)
        native_context["attrs"].pop("_placement_modes", None)
        super()._restore_recovery_scene_context(native_context, env)
        self._furniture_sampler = FurnitureSurfaceSampler([])
        self._publish_native_support_geometry()

    def _is_layout_sampling_failure(self, exc):
        return isinstance(exc, NativeLayoutSamplingError) or super()._is_layout_sampling_failure(exc)

    def _layout_sampling_retry_exhausted(self, exc):
        # Internal layout retries retain this sampling state. Once all its
        # support/count choices are consumed, another scene reset cannot draw
        # anything new. A new external reset still creates a fresh state.
        state = getattr(self, '_native_support_sampling_state', None)
        return bool(
            isinstance(exc, NativeLayoutSamplingError)
            and exc.reason == 'native_support_first_sampling_exhausted'
            and state is not None
            and not state.get('remaining_counts')
            and (
                not [pid for pid in state.get('eligible_support_ids', [])
                     if pid not in state.get('tried_support_ids', [])
                     and (self.config.native_validation_support_id is None
                          or pid == self.config.native_validation_support_id)]
                or len(state.get('tried_support_ids', []))
                >= self.config.native_layout_candidate_limit
            )
        )

    def _on_layout_sampling_failure(self, exc):
        state = getattr(self, '_native_support_sampling_state', None)
        if state and state['attempts']:
            # Exhaustion is raised before a new layout is attempted. Its
            # diagnostics contain the sampling history itself; attaching them
            # to the last attempt both hides its real failure and recursively
            # duplicates that history on every outer reset retry.
            if isinstance(exc, NativeLayoutSamplingError) and exc.reason == 'native_support_first_sampling_exhausted':
                state['terminal_reason'] = exc.reason
            else:
                state['attempts'][-1]['reason'] = str(exc)
                state['attempts'][-1]['diagnostics'] = deepcopy(getattr(exc, 'diagnostics', {}))
            self._native_cleanup._publish_support_sampling(state)
        # Base reset clears task_info between retries, while admission results
        # remain cached. Preserve those results even if no support is left to
        # draw, so a failed reset still has inspectable admission evidence.
        cache = getattr(self._native_cleanup, '_pair_admission_cache', None)
        if cache:
            self.task_info['native_constructive_pair_admission'] = deepcopy(cache)

    def _before_bind_surfaces(self, env, simulator):
        self._clear_native_background(env)
        self._ensure_native_runtime(env)
        self.task_info['native_support_candidate_inventory'] = deepcopy(self._native_support_candidate_inventory)
        if self._native_cleanup is None:
            self._native_cleanup = _NativeGroupCleanup(self, env)
        self._native_layout = self._native_cleanup.sample_and_activate(env)
        patch = self._native_runtime.sampler.patch_map[self._native_layout.target_support_id]
        self._distractor_prim_path = self._distractor_initial_quat = None
        self._active_platform_spec = self._native_spec_for_patch(patch)
        prim = patch['instance_path']
        self._platform_spec_by_prim = {prim: self._active_platform_spec}
        self._active_platform_spawn_mode = "native"
        self._active_platform_access_dir_xy = None
        self._active_platform_access_axis = None
        self._active_platform_access_sign = 1.0
        self._target_platform_pose_7d = [0, 0, 0, 0, 0, 0, 1]
        self._placement_modes = [prim]
        self.config.placement_weights = [1.0]
        self._mode_footprint_radius = {prim: self.config.furniture_footprint_radius}
        self._publish_native_support_geometry()
        self._clutter_object_placements = []
        self._episode_active_candidate_prims = set()
        self._install_native_runtime(env)
        self._configure_candidate_pool(env)

    def _release_native_xml_cache(self, env, phase):
        if not getattr(self.config, 'native_release_xml_cache', False):
            return
        from long_horizon_vla.task.native_memory import release_last_xml_cache
        with env._require_simulator().lock:
            report = release_last_xml_cache()
        self.task_info.setdefault('native_memory_reclamation', {})[phase] = report

    def _install_native_runtime(self, env):
        self._native_runtime.install(env, self._native_layout,
            navigation_coverage=self.config.native_navigation_static_geometry)
        sharing = getattr(self._native_runtime, 'geometry_sharing', None)
        if sharing is not None:
            self.task_info['native_geometry_sharing'] = dict(sharing)
        else:
            self.task_info.pop('native_geometry_sharing', None)
        if not self.config.native_navigation_static_geometry:
            return
        from long_horizon_vla.task.native_navigation_geometry import StaticCollisionFootprints, robot_posture_height_bound
        from .base_pick_task import _CHASSIS_Z
        sim = env._require_simulator()
        model = sim.model._model
        cached = getattr(self, '_native_navigation_geometry', None)
        if cached is None or cached[0] is not model:
            with sim.lock:
                from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth
                robot = sim.get_robot(env.robot_prim_path)
                posture = {env.robot_prim_path+'/'+name: value
                           for name, value in self._INIT_JOINT_POSITIONS.items()}
                for module, width in [('right_gripper', self.config.init_gripper_width),
                                      ('left_gripper', 0.)]:
                    active, passive, scales = robot._resolve_gripper_module_joints(module)
                    angle, _ = desc_gripper_width_to_angle_depth(width)
                    for name, scale in zip([active, *passive], [1., *scales]):
                        # Resolved names are the same ones used by the robot's
                        # qpos-address table in native stand collision checks.
                        address = robot._joint_qpos_address[name]
                        matches = np.flatnonzero(model.jnt_qposadr == address)
                        if len(matches) != 1:
                            raise RuntimeError('Ambiguous gripper posture joint')
                        full_name = model.joint(int(matches[0])).name
                        posture[full_name] = angle*scale
                height = robot_posture_height_bound(model, sim.data._data,
                    env.robot_prim_path+'/base_link', _CHASSIS_Z, joint_positions=posture,
                    margin=max(self.agent.config.base_nav_arm_platform_margin,
                               self.agent.config.base_nav_robot_projection_margin))
                query = StaticCollisionFootprints.from_model(model, sim.data._data, navigation_zmax=height)
            self._native_navigation_geometry = (model, query)
        else:
            query = cached[1]
        # Scene activation creates a new sampler, even if a compiled world can
        # be reused. Bind on every install; never keep the previous scene query.
        self._navmesh_sampler.set_static_clearance_query(
            query.clearance, batch_query=query.clearance_batch
            if self.config.native_navigation_batch_clearance else None)
        self.task_info['native_navigation_geometry'] = dict(
            navigation_zmax=float(query.navigation_zmax),
            height_scope='current_and_nominal_navigation_postures',
            static_primitives=len(query.polygons),
            navigation_primitives=len(query.navigation_polygons),
            full_height_3d_query_preserved=True)

    def _native_placement(self, spec, position, quaternion):
        patch = self._native_runtime.sampler.patch_map[self._native_layout.target_support_id]
        asset = self._native_runtime.assets[spec.object_id].geometry
        rotation = Rotation.from_quat(quaternion)
        center = rotation.apply(asset.pivot) + np.asarray(position)
        center[2] = patch['z']
        yaw = float(np.degrees(np.arctan2(rotation.as_matrix()[1, 0], rotation.as_matrix()[0, 0])))
        return NativeObjectPlacement(spec.object_id, spec.prim_path,
            spec.instruction_taxonomy.confusion_group, patch['patch_id'], patch['instance_path'],
            patch['category'], 'target_candidate', tuple(center), tuple(position), tuple(quaternion), yaw)

    def _native_pose_geometry_reason(self, geometry, obj):
        from types import SimpleNamespace
        asset = self._native_runtime.assets[obj.object_id]
        vertices = Rotation.from_quat(obj.quaternion_xyzw).apply(asset.geometry.vertices)
        # Adapt full rotation to the existing audited geometry checker rather
        # than changing its policy (and invalidating preprocessing artifacts).
        pivot = Rotation.from_quat(obj.quaternion_xyzw).apply(asset.geometry.pivot)
        footprint = MultiPoint(vertices[:, :2] - pivot[:2]).convex_hull
        key = obj.object_id + ':' + np.asarray(obj.quaternion_xyzw, dtype=float).tobytes().hex()
        oriented = SimpleNamespace(object_id=key, geometry=SimpleNamespace(
            dimensions=np.ptp(vertices, axis=0), footprint=lambda yaw: footprint))
        return geometry.check(obj.support_id, oriented, 0., obj.center_xyz[:2])[1]

    def _placement_geometry_valid(self, spec, quaternion, support_position):
        position = self._object_spawn_position_on_surface(support_position, spec, quaternion)
        obj = self._native_placement(spec, position, quaternion)
        plan_id = self._native_selected_cleanup.trace[0]['placement_plan_id']
        plan = next(p for p in self._native_cleanup._support_plans(obj.support_id)
                    if p['plan_id'] == plan_id)
        reason = self._native_pose_geometry_reason(self._native_runtime.sampler.geometry, obj)
        if reason is None and not point_options([plan], obj.center_xyz[:2]):
            reason = 'sampled_center_outside_cleanup_coverage'
        coverage_margin = float(getattr(self.config, 'native_placement_coverage_margin_m', 0.))
        if reason is None and coverage_margin != 0.:
            from shapely.geometry import Point
            from .native_pick_geometry import reviewed_pivot_region
            cache = getattr(self, '_native_coverage_margin_cache', None)
            if cache is None:
                cache = self._native_coverage_margin_cache = {}
            key = (id(plan), coverage_margin)
            if key not in cache:
                # Retain the plan reference so Python cannot reuse its id.
                cache[key] = (plan, reviewed_pivot_region(plan, inward_margin=coverage_margin))
            self.task_info['native_sampling_coverage_margin_m'] = coverage_margin
            if not cache[key][1].covers(Point(obj.center_xyz[:2])):
                reason = 'sampled_center_insufficient_settling_margin'
        if reason:
            counts = self.task_info.setdefault('native_shared_geometry_rejections', {})
            counts[reason] = counts.get(reason, 0) + 1
        return reason is None

    def _placement_object_support_contour(self, platform_spec, spec, quaternion, surface_z):
        # Exact rotated asset volume and residual/overhead geometry are checked
        # by _placement_geometry_valid, not by the generic platform proxy.
        return self._placement_support_contour(platform_spec)

    def _eligibility_support_contour(self, platform_spec):
        # Admission precedes activation of the support's placement OBB. Width
        # and area need only the audited polygon, not a synthetic platform MJCF.
        patch = self._native_runtime.sampler.patch_map[platform_spec.platform_id]
        return shape(patch['support_polygon'])

    def _placement_support_contour(self, platform_spec):
        from shapely.affinity import translate
        patch = self._native_runtime.sampler.patch_map[platform_spec.platform_id]
        center = self._active_platform_obb[0]
        return translate(shape(patch['support_polygon']), -center[0], -center[1])

    def _prefer_primary_contour_candidates(self, spec, quaternion, support_position):
        if not self.config.native_surface_flatness_candidates:
            return False
        from .native_surface_flatness import rank_surface_candidates, LEVEL_SCORE_TOLERANCE
        patch = self._native_runtime.sampler.patch_map[self._native_layout.target_support_id]
        center, axes, _ = self._active_platform_obb
        position = self._object_spawn_position_on_surface(support_position, spec, quaternion)
        _, details = rank_surface_candidates(
            [(np.asarray(position[:2])-center) @ axes],
            self._native_runtime.sampler.geometry.index, patch['instance_path'],
            Rotation.from_quat(quaternion).apply(
                self._native_runtime.assets[spec.object_id].geometry.vertices),
            center, axes, surface_z=patch['z'],
            height_band=self._native_cleanup.cleanup_config.support_contact_tolerance_m)
        # Preserve random draws on level surfaces. Unknown geometry does not
        # establish an improvement and cannot trigger a hard exclusion.
        self.task_info['native_primary_surface_probe'] = details[0]
        return details[0] is not None and details[0]['score'] > LEVEL_SCORE_TOLERANCE

    def _placement_contour_candidates(self, platform_spec, spec, quaternion,
                                      contour, lower, upper, margin, direction,
                                      occupied, radius, clearance, *, preferred_origin=None):
        from shapely.affinity import translate
        from .native_pick_geometry import reviewed_pivot_region, reviewed_origin_candidates, native_forbidden_origins
        plan_id = self._native_selected_cleanup.trace[0]['placement_plan_id']
        plan = next(p for p in self._native_cleanup._support_plans(platform_spec.platform_id)
                    if p['plan_id'] == plan_id)
        center, axes, _half = self._active_platform_obb
        # Native OBB axes are world-aligned; shared candidates are local origins.
        region = translate(reviewed_pivot_region(plan, inward_margin=getattr(self.config, "native_placement_coverage_margin_m", 0.)), -center[0], -center[1])
        pivot = self._native_runtime.assets[spec.object_id].geometry.pivot
        offset = Rotation.from_quat(quaternion).apply(pivot)[:2] @ axes
        forbidden = None
        if self.config.native_obstacle_aware_candidates:
            vertices = Rotation.from_quat(quaternion).apply(
                self._native_runtime.assets[spec.object_id].geometry.vertices)
            forbidden = native_forbidden_origins(self._native_runtime.sampler.geometry,
                platform_spec.platform_id, MultiPoint(vertices[:, :2]).convex_hull,
                float(np.ptp(vertices[:, 2])))
            forbidden = translate(forbidden, -center[0], -center[1])
        candidates = reviewed_origin_candidates(contour, region, offset, lower, upper,
                                                margin, direction, occupied, radius, clearance,
                                                forbidden_origins=forbidden)
        if self.config.native_surface_flatness_candidates and preferred_origin is not None:
            # The shared primary sampler supplies this only after its original
            # full footprint and provider checks pass. Rank it alongside new
            # proposals so a preference never forces a geometrically worse point.
            if not any(np.allclose(candidate, preferred_origin, atol=1e-10, rtol=0.)
                       for candidate in candidates):
                candidates.insert(0, np.asarray(preferred_origin).copy())
        if self.config.native_surface_flatness_candidates and candidates:
            from .native_surface_flatness import rank_surface_candidates
            patch = self._native_runtime.sampler.patch_map[platform_spec.platform_id]
            candidates, details = rank_surface_candidates(
                candidates, self._native_runtime.sampler.geometry.index,
                patch['instance_path'], Rotation.from_quat(quaternion).apply(
                    self._native_runtime.assets[spec.object_id].geometry.vertices),
                center, axes, surface_z=patch['z'],
                height_band=self._native_cleanup.cleanup_config.support_contact_tolerance_m)
            self.task_info.setdefault('native_surface_candidate_ordering', []).append(dict(
                object_id=spec.object_id, plan_id=plan_id, candidates=len(candidates),
                scored=sum(detail is not None for detail in details),
                best=details[0], rule='ranking_only_all_candidates_retained'))
        # Operation-clearance preference remains primary; stable ties retain
        # the optional surface ordering above.
        if self.config.native_operation_clearance_candidates and occupied and candidates:
            from .native_operation_candidates import rank_operation_candidates, compile_reviewed_approaches
            approaches = compile_reviewed_approaches(plan, center, axes)
            candidates, scores = rank_operation_candidates(
                candidates, occupied, radius, approaches,
                padding=self.config.native_operation_corridor_padding_m)
            self.task_info.setdefault('native_operation_candidate_ordering', []).append(dict(
                object_id=spec.object_id, plan_id=plan_id, candidates=len(candidates),
                best_score=min(scores) if scores else None,
                positive_scores=sum(score > 0 for score in scores),
                rule='ranking_only_all_candidates_retained',
                padding_m=self.config.native_operation_corridor_padding_m))
        stats = self.task_info.setdefault('native_reviewed_candidate_generation',
                                         dict(calls=0, candidates=0, empty_regions=0))
        stats['calls'] += 1
        stats['candidates'] += len(candidates)
        stats['empty_regions'] += int(not candidates)
        return candidates

    def _activate_clutter_open_edge_access_from_sample(self, sample):
        # Use the local sampled approach, not an edge of the enclosing rectangle.
        direction = self._furniture_sampler.get_front_dir_xy(sample[3])
        if direction is None:
            direction = np.asarray(sample[0][:2]) - np.asarray(sample[2][:2])
        direction = np.asarray(direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        axis = int(np.argmax(np.abs(direction)))
        self._set_access_side(dict(axis=axis, sign=float(np.sign(direction[axis])),
                                   access_dir_xy=direction.tolist()))
        self.task_info['clutter_open_platform_edge_access'] = self._access_side()
        return False  # Already sampled in the polygon; never shift toward its bounding box.

    def _initialize_target_access_layout(self):
        super()._initialize_target_access_layout()
        self.task_info['target_access_layout']['support_source'] = 'audited_native_support_polygon'

    def _primary_contour_candidate_start(self, support, pose, yaw, *, placement_mode, deadline):
        # Contour repair can move the target after the start was sampled. Keep
        # this valid object pose and repair the start, then run the normal route
        # gate. Never mutate a shared start after secondary targets are admitted.
        minimum = max(0., self.config.no_far_spawn_platform_initial_target_dist_min)
        distance = float(np.linalg.norm(np.asarray(support[:2]) - pose[:2]))
        if (not self.config.native_joint_spawn_sampling or self.config.far_spawn_enabled
                or not self.config.no_far_spawn_wall_route_validation or distance >= minimum):
            return super()._primary_contour_candidate_start(
                support, pose, yaw, placement_mode=placement_mode, deadline=deadline)
        if time.monotonic() >= deadline:
            return None
        previous_deadline = getattr(self, '_native_fixed_pair_deadline', None)
        self._native_fixed_pair_deadline = min(deadline, previous_deadline or deadline)
        try:
            xy = self._sample_robot_start_near_target(support[:2],
                placement_mode=placement_mode,
                dist_min=max(minimum, self.config.furniture_robot_dist_min),
                dist_max=min(self.config.furniture_robot_dist_max, self.config.max_target_reachable_radius),
                footprint_radius=self._mode_footprint_radius[placement_mode])
        finally:
            self._native_fixed_pair_deadline = previous_deadline
        report = dict(target=list(support), original_xy=pose[:2].tolist(),
                      original_distance=distance, minimum_distance=minimum,
                      proposed_xy=None if xy is None else xy.tolist(), accepted=False)
        self.task_info.setdefault('native_primary_contour_start_repairs', []).append(report)
        if xy is None:
            return None
        if self.config.no_far_spawn_require_platform_visibility:
            visible, detail = self._no_far_spawn_platform_visibility_ok(
                robot_xy=xy, target_xy=np.asarray(support[:2]), placement_mode=placement_mode)
            report['visibility'] = detail
            if not visible:
                return None
        delta = np.asarray(support[:2]) - xy
        new_yaw = float(np.arctan2(delta[1], delta[0]))
        candidate = np.asarray(pose).copy()
        candidate[:2] = xy
        candidate[3:7] = [0., 0., np.sin(new_yaw/2), np.cos(new_yaw/2)]
        result = super()._primary_contour_candidate_start(
            support, candidate, new_yaw, placement_mode=placement_mode, deadline=deadline)
        report['accepted'] = result is not None
        return result

    def _adjust_target_support_for_object_footprint(self, support_pos, spec, quat_xyzw, *, placement_mode):
        # Shared contour repair below revalidates the route to any moved point.
        return support_pos

    def _do_randomize(self):
        witness = self._native_pair_witness()
        try:
            result = super()._do_randomize()
        except RuntimeError as exc:
            if isinstance(exc, NativeLayoutSamplingError):
                raise
            original_failure = dict(reason=str(exc),
                layout_sampling=deepcopy(self.task_info.get('target_pair_layout_sampling')),
                geometry_rejections=deepcopy(self.task_info.get('native_shared_geometry_rejections')))
            if witness is None:
                raise NativeLayoutSamplingError('native_shared_layout_sampling_failed', original_failure) from exc
            self.task_info['native_pair_witness_fallback'] = dict(accepted=False,
                original_failure=original_failure, plan_id=witness['plan_id'],
                start_attempt_limit=self.config.native_shared_start_attempts,
                start_budget_s=self.config.native_shared_start_timeout_s)
            try:
                result = self._sample_native_pair_witness(witness)
            except RuntimeError as fallback_exc:
                self.task_info['native_pair_witness_fallback']['reason'] = str(fallback_exc)
                raise NativeLayoutSamplingError('native_shared_layout_sampling_failed',
                    self.task_info['native_pair_witness_fallback']) from fallback_exc
        pose, yaw, position, quaternion, mode, *_ = result
        objects = [self._native_placement(self._spec_by_prim[self._target_prim_path], position, quaternion)]
        objects.extend(self._native_placement(p.spec, p.position, p.quaternion_xyzw)
                       for p in self._clutter_object_placements)
        self._native_cleanup.finalize_shared_layout(replace(self._native_layout, objects=tuple(objects)))
        self._sample_native_background()
        self.task_info['native_spawn'] = dict(xy=pose[:2].tolist(),
            target_distance_m=float(np.linalg.norm(np.asarray(position[:2])-pose[:2])),
            scope='shared_v0_6_8_joint_object_start_and_group_sampling')
        self.task_info['native_placement_sampler'] = 'shared_v0_6_8'
        return result

    def _before_apply_randomized_poses(self, env, simulator, **kwargs):
        # Object poses and the robot start have passed shared sampling here.
        # Initial support-only installs precede that timed search and must not
        # reclaim allocator pages, including when reset retries another support.
        self._release_native_xml_cache(env, 'after_native_placement_sampling')
        # Coverage was fixed before sampling. Updating the layout id reuses the
        # same compiled model; the base reset applies every final pose next.
        self._install_native_background(env)
        self._install_native_runtime(env)
        super()._before_apply_randomized_poses(env, simulator, **kwargs)
        # Final compilation recreates the process-global XML specification.
        # Sampling is complete; the live model/data remain untouched.
        self._release_native_xml_cache(env, 'after_final_native_compile')

    def _native_spawn_route_admissible(self, xy, target_xy, placement_mode, deadline):
        # These are proposed starts, before admitting the shared target group.
        # Do not install a speculative route as a validated task route.
        previous_goal = deepcopy(getattr(self, '_validated_nav_goal_xy', None))
        previous_path = deepcopy(getattr(self, '_validated_nav_path_xy', None))
        previous_detail = deepcopy(self.task_info.get('no_far_spawn_wall_route_last'))
        try:
            if placement_mode is None or time.monotonic() >= deadline:
                return False, dict(reason='missing_mode_or_spawn_route_deadline')
            self.task_info.pop('no_far_spawn_wall_route_last', None)
            ok = self._no_far_spawn_access_route_ok(
                robot_xy=xy, target_xy=target_xy,
                placement_mode=placement_mode, deadline=deadline)
            return bool(ok), deepcopy(self.task_info.get('no_far_spawn_wall_route_last', {}))
        finally:
            self._validated_nav_goal_xy = previous_goal
            self._validated_nav_path_xy = previous_path
            if previous_detail is None:
                self.task_info.pop('no_far_spawn_wall_route_last', None)
            else:
                self.task_info['no_far_spawn_wall_route_last'] = previous_detail

    def _sample_robot_start_near_target(self, target_xy, *, placement_mode=None, **kwargs):
        # Resample a bad start for the SAME target within the existing sampler
        # budget. Do not reroll the entire object group or relax navigation.
        target_xy = np.asarray(target_xy, dtype=float)[:2]
        diagnostics = {'checked': 0, 'rejected': 0, 'requires_sphere_fallback': 0}
        self.task_info['native_spawn_navigation_precheck'] = diagnostics
        # Far-spawn relocates this provisional near start later; its final
        # route must remain the responsibility of that existing workflow.
        route_enabled = bool(getattr(self.config, 'native_spawn_route_validation', False)
                             and not self.config.far_spawn_enabled)
        deadline = getattr(self, '_native_fixed_pair_deadline', None)
        if route_enabled:
            # One shared budget for all start proposals, not a fresh budget
            # after each rejected route. Later target checks remain mandatory.
            deadline = min(deadline if deadline is not None else float('inf'),
                           time.monotonic() + max(0., self.config.nav_path_validation_timeout_s))
            diagnostics.update(route_checked=0, route_rejected=0)
        arm_query = self.agent._native_spawn_arm_clearance_query(self)
        diagnostics['arm_checked'] = diagnostics['arm_rejected'] = 0
        def record_proposal(xy, yaw, accepted, detail):
            # Keep failed starts as well as returned ones. These are queried
            # proposals, never executed robot poses or certified access routes.
            report = self.task_info.setdefault('native_spawn_proposal_evidence', {
                'scope': 'queried_start_proposals_not_executed_poses',
                'count': 0, 'proposals': [],
            })
            report['count'] += 1
            if len(report['proposals']) < 128:
                report['proposals'].append(dict(
                    xy=np.asarray(xy, dtype=float).tolist(), yaw_rad=yaw,
                    target_xy=target_xy.tolist(), precheck_accepted=bool(accepted),
                    detail=deepcopy(detail)))
        def validate(xy):
            delta = target_xy - xy
            yaw = float(np.arctan2(delta[1], delta[0]))
            if route_enabled and time.monotonic() >= deadline:
                record_proposal(xy, yaw, False, dict(reason='spawn_route_deadline'))
                return False
            pair = getattr(self, '_native_fixed_pair', None)
            if pair:
                minimum = max(0., self.config.no_far_spawn_platform_initial_target_dist_min)
                if any(np.linalg.norm(np.asarray(c['support_position'][:2])-xy) < minimum for c in pair):
                    diagnostics['joint_distance_rejected'] = diagnostics.get('joint_distance_rejected', 0) + 1
                    record_proposal(xy, yaw, False, dict(reason='joint_target_distance', minimum_m=minimum))
                    return False
            ok, payload = self.agent._base_nav_start_envelope_admissible(
                self._navmesh_sampler, xy, yaw)
            diagnostics['checked'] += 1
            if ok:
                arm_ok, arm_payload = arm_query(xy, yaw)
                diagnostics['last_arm_check'] = arm_payload
                diagnostics['arm_checked'] += 1
                if not arm_ok:
                    diagnostics['arm_rejected'] += 1
                    diagnostics['last_arm_rejection'] = arm_payload
                    ok = False
                    payload = dict(reason='native_scene_arm_clearance', **arm_payload)
            if not ok:
                diagnostics['rejected'] += 1
                diagnostics['last_rejection'] = payload
            elif payload.get('requires_sphere_fallback'):
                diagnostics['requires_sphere_fallback'] += 1
            if ok and route_enabled:
                ok, route = self._native_spawn_route_admissible(
                    xy, target_xy, placement_mode, deadline)
                diagnostics['route_checked'] += 1
                diagnostics['route_rejected'] += int(not ok)
                diagnostics['last_route'] = route
                if not ok:
                    payload = dict(reason='native_spawn_route_rejected', route=route)
            record_proposal(xy, yaw, ok, payload)
            return ok
        if self.config.native_joint_spawn_sampling and not self.config.far_spawn_enabled:
            from .native_joint_spawn import sample_native_start
            pair = getattr(self, '_native_fixed_pair', None) or ()
            minimum = max(0., self.config.no_far_spawn_platform_initial_target_dist_min)
            excluded = [(np.asarray(c['support_position'][:2]), minimum) for c in pair]
            diagnostics['domain_sampling'] = {}
            return sample_native_start(self._navmesh_sampler, target_xy,
                excluded_disks=excluded, position_validator=validate,
                deadline=deadline,
                diagnostics=diagnostics['domain_sampling'], **kwargs)
        return self._navmesh_sampler.sample_position_near(
            target_xy, position_validator=validate, **kwargs)

    def _initial_navigation_clearance_query(self):
        # Preserve native exact-scene SDF coverage instead of adding a second,
        # coarser freemap veto in the region where native geometry is installed.
        arm_query = self.agent._native_spawn_arm_clearance_query(self)

        def query(xy, yaw):
            ok, detail = self.agent._base_nav_start_envelope_admissible(self._navmesh_sampler, xy, yaw)
            if not ok:
                return False, dict(stage='navigation_envelope', detail=detail)
            ok, detail = arm_query(xy, yaw)
            return ok, dict(stage='scene_arm_clearance', detail=detail)
        return query

    def _target_access_stand_collision_free(self, stand_xy, robot_yaw, world_points):
        # Online candidates retain the existing coarse gate, with actual contacts
        # checked before counting a stand as valid.
        if not super()._target_access_stand_collision_free(stand_xy, robot_yaw, world_points):
            return False
        return self._native_stand_query(stand_xy, robot_yaw)

    def _target_access_stand_candidates(self, target_xy, *, robot_xy=None,
                                      placement_mode, deadline=None, max_valid_candidates=None):
        collection_deadline = getattr(self, '_native_route_stand_deadline', None)
        if collection_deadline is None:
            return super()._target_access_stand_candidates(target_xy, robot_xy=robot_xy,
                placement_mode=placement_mode, deadline=deadline,
                max_valid_candidates=max_valid_candidates)
        if deadline is not None:
            collection_deadline = min(collection_deadline, deadline)
        candidates, endpoints = [], set()
        report = dict(proposed=0, navigation_goal_rejected=0, accepted=0)
        self.task_info['native_route_stand_collection'] = report
        iterator = self._iter_target_access_stand_candidates(target_xy, robot_xy=robot_xy,
            placement_mode=placement_mode, deadline=collection_deadline)
        try:
            for item in iterator:
                report['proposed'] += 1
                if not (item['workspace_ok'] and item['collision_free']):
                    continue
                xy = np.asarray(item['stand_xy'], dtype=float)
                # This is the same mandatory endpoint predicate the route
                # planner applies. Do not spend path slots on invalid goals.
                if not self._navmesh_sampler.is_position_valid(xy,
                        footprint_radius=self.config.no_far_spawn_wall_route_footprint_radius):
                    report['navigation_goal_rejected'] += 1
                    continue
                candidates.append(item)
                endpoints.add(tuple(xy))
                if (len(endpoints) >= 12 or len(candidates) >= 48
                        or (max_valid_candidates is not None and len(candidates) >= max_valid_candidates)):
                    break
        finally:
            iterator.close()
        report.update(accepted=len(candidates), unique_endpoints=len(endpoints))
        return candidates

    def _iter_target_access_stand_candidates(self, target_xy, *, robot_xy=None,
                                           placement_mode, deadline=None,
                                           max_valid_candidates=None):
        from itertools import zip_longest
        from .native_stand_candidates import reviewed_candidates, stand_collision_query, pose_key
        if placement_mode == 'floor' or self._active_platform_obb is None:
            return
        with stand_collision_query(self, nominal=True) as query:
            self._native_stand_query = query
            online = super()._iter_target_access_stand_candidates(
                target_xy, robot_xy=robot_xy, placement_mode=placement_mode,
                deadline=deadline, max_valid_candidates=None)
            def reviewed():
                for item in reviewed_candidates(self, target_xy, nearby=True):
                    if deadline is not None and time.monotonic() >= deadline:
                        return
                    xy, yaw = item['stand_xy'], item['robot_yaw']
                    clearance, _ = self._navmesh_sampler.fast_disk_clearance_xy(
                        np.asarray(xy), 0., extra_clearance=0.)
                    item['collision_free'] = bool(item['workspace_ok'] and clearance >= 0.
                                                  and query(xy, yaw))
                    yield item
            try:
                seen = set()
                for pair in zip_longest(reviewed(), online):
                    for item in pair:
                        if item is None:
                            continue
                        key = pose_key(item['stand_xy'], item['robot_yaw'])
                        if key not in seen:
                            seen.add(key)
                            yield item
            finally:
                online.close()
                del self._native_stand_query

    def _target_access_uses_wall_edge(self) -> bool:
        # The sampled native direction is an approach hint, not proof that all
        # objects must be reached from one edge of an enclosing rectangle.
        # Keep the shared open-direction stand and route validation.
        return False

    def _sample_robot_and_target_for_active_platform(self, *, deadline=None):
        # Each fresh point chooses its own access direction. A previous draw's
        # direction would send the parent into its rectangular wall sampler.
        self._active_platform_access_dir_xy = None
        self._active_platform_access_axis = None
        sample = super()._sample_robot_and_target_for_active_platform(deadline=deadline)
        if sample[3] == 'floor':
            raise NativeLayoutSamplingError('native_shared_spawn_unavailable', {})
        self._activate_clutter_open_edge_access_from_sample(sample)
        return sample

    def _clamp_target_support_to_active_platform_rect(self, sample, *, context):
        # Native placements already passed true polygon/asset containment.
        # An enclosing rectangle must not relocate them into a different region.
        return sample

    def _activate_open_seat_front_access_if_available(self):
        # NativePickSurfaceSampler supplies per-point approach directions.
        # Do not infer one rectangular furniture edge and move the fixed pose.
        return

    def _no_far_spawn_platform_visibility_ok(self, *, robot_xy, target_xy, placement_mode):
        active = self._active_platform_spec
        runtime = getattr(self, '_native_runtime', None)
        if (runtime is None or active is None or placement_mode == 'floor'
                or placement_mode != active.prim_path):
            return super()._no_far_spawn_platform_visibility_ok(
                robot_xy=robot_xy, target_xy=target_xy, placement_mode=placement_mode)
        # A native tabletop is deliberately absent from the floor navmesh.
        # Test sight through retained scene triangles, as the native VLN branch
        # does; never require the tabletop itself to be a drivable endpoint.
        # Start footprint, route, arm and execution checks remain independent.
        start = [*np.asarray(robot_xy, dtype=float)[:2],
                 self.config.native_visibility_observer_height_m]
        target_z = float(active.surface_z) + self.config.native_visibility_target_height_offset_m
        failures = []
        for label, point in self._no_far_spawn_visibility_points(
                target_xy=target_xy, placement_mode=placement_mode):
            goal = [*np.asarray(point, dtype=float)[:2], target_z]
            ok, metrics = native_line_of_sight(runtime.index, start, goal)
            item = dict(label=label, point_xy=goal[:2], observer_xyz=start,
                        target_xyz=goal, ok=bool(ok), **metrics)
            if ok:
                return True, item
            failures.append(item)
        return False, dict(ok=False, reason='no_visible_platform_point',
                           method='original_usd_triangle_ray',
                           checked_points=len(failures), failures=failures[:6])

    def _validate_native_plan_start(self, info, deadline):
        """A reset route belongs to one world; recheck after world switching."""
        self._validated_nav_goal_xy = self._validated_nav_path_xy = None
        info.update(initial_nav_goal_xy=None, initial_nav_path_xy=None,
                    initial_nav_path_valid=False, initial_nav_path_num_waypoints=0)
        if self.config.initial_navigation_clearance_validation:
            # Route search may escape an overlapping start. A route's existence
            # therefore cannot certify the fixed pose in a newly activated world.
            # Build a fresh query: both the sampler and native SDF belong to that
            # world. Never resample/teleport the shared start during plan trials.
            position, quaternion = info['robot_world_pose']
            xy = np.asarray(position, dtype=float)[:2]
            yaw = float(Rotation.from_quat(quaternion).as_euler('xyz')[2])
            valid, diagnostics = self._initial_navigation_clearance_query()(xy, yaw)
            self.task_info['native_start_check'] = dict(
                valid=bool(valid), reason=None if valid else 'native_shared_start_invalid',
                scope='activated_world_fixed_start', xy=xy.tolist(), yaw=yaw,
                diagnostics=deepcopy(diagnostics))
            if not valid:
                return False
        if not (self.config.validate_initial_nav_path and self.config.clutter_reset_full_nav_path_validation):
            return True
        ok = self._no_far_spawn_access_route_ok(
            robot_xy=np.asarray(info['robot_world_pose'][0])[:2],
            target_xy=np.asarray(info['target_pos'])[:2],
            placement_mode=info['target_placement_mode'],
            deadline=min(deadline, time.monotonic()+self.config.nav_path_validation_timeout_s))
        if ok and self._validated_nav_path_xy is not None:
            info.update(initial_nav_goal_xy=deepcopy(self._validated_nav_goal_xy),
                        initial_nav_path_xy=deepcopy(self._validated_nav_path_xy),
                        initial_nav_path_valid=True,
                        initial_nav_path_num_waypoints=len(self._validated_nav_path_xy))
            return True
        return False

    def _update_active_platform_pose_from_snapshot(self, snapshot):
        self._publish_native_support_geometry()

    def _recovery_annotation(self):
        result = super()._recovery_annotation()
        if self.config.native_single_target:
            result['target_assignment_retention_policy'] = None
        result.update(task_version="pick_v0.7", dataset_version="v0.7", task_behavior_version="pick_v0.7", shared_task_baseline_version="pick_v0.6.8",
                      pick_behavior_version="pick_v0.5.7", target_support_source="native",
                      task_type="pick", vln_enabled=False, spawned_object_count=len(self._native_layout.objects) if self._native_layout else 0,
                      native_layout_id=self._native_layout.layout_id if self._native_layout else None,
                      native_layout=self._native_layout.payload() if self._native_layout else None,
                      native_scene_variant=self._native_scene_variant,
                      native_cleanup_selection=self._native_cleanup_selection,
                      native_support_audit=getattr(self, "_native_audit", None))
        result['native_background_sampling'] = deepcopy(getattr(self, '_native_background_sampling', None))
        return result

    def record_native_cleanup_selection(self):
        annotation = self._recovery_annotation()
        self.task_info.update(annotation)
        self.append_metric_line(dict(
            event="native_cleanup_selected", target_object_id=self.task_info['target_object_id'],
            **{key: annotation[key] for key in (
                'native_layout', 'native_layout_id', 'native_scene_variant', 'native_cleanup_selection',
            )},
        ))

    def on_step(self, obs, info, **kwargs):
        result = super().on_step(obs, info, **kwargs)
        # An empty command after a planner collision is labelled "settle" by
        # the shared task. Never reinterpret a terminal execution failure (or
        # a post-manipulation idle step) as a fresh layout rejection: doing so
        # overwrites its cause and incorrectly grants another layout retry.
        if (result[1] or result[2] or getattr(self, '_manipulation_started', False)
                or self.task_info.get("phase") != "settle" or self._episode_variant != "clean"):
            return result
        from .base_pick_task import _contact_name_pair, _is_target_contact_name
        simulator = info["env"]._require_simulator()
        obj = next((o for o in self._native_layout.objects if o.prim_path == getattr(self, "_target_prim_path", None)), self._native_layout.objects[0])
        for contact in simulator.get_contacts_for_object(self._target_prim_path):
            pair = _contact_name_pair(contact, simulator)
            if pair is None:
                reason = "native_target_contact_unresolved"
            else:
                external = [n for n in pair if not _is_target_contact_name(n, self._target_prim_path)]
                if self._native_contact_is_assigned_support(obj, external):
                    continue
                reason = "native_target_unexpected_contact"
            self.task_info.update(success=False, failure_reason=reason, native_settled_layout_rejected=True,
                                  native_settled_layout_rejection_reason=reason,
                                  native_settled_layout_rejection_details=pair)
            return -1., False, True
        if self.task_info.get("object_fell_off_platform"):
            self.task_info.update(native_settled_layout_rejected=True,
                                  native_settled_layout_rejection_reason="object_fell_off_platform")
        return result

    def _native_spec(self, obj):
        return self._native_spec_for_patch(self._native_patch(obj.support_id))

    def _native_surface_margin(self):
        # The same edge margin as the loaded preprocessing geometry contract.
        runtime = getattr(self, '_native_runtime', None)
        geometry = getattr(getattr(runtime, 'sampler', None), 'geometry', None)
        return float(geometry.config.edge_margin_m) if geometry is not None else .02

    def _clutter_surface_margin(self, spec, *, support_half_extents=None):
        return self._native_surface_margin()

    def _primary_placement_surface_margin(self):
        return self._native_surface_margin()

    def _native_spec_for_patch(self, patch):
        lo_x, lo_y, hi_x, hi_y = shape(patch["support_polygon"]).bounds
        return MomanipPlatformSpec(
            platform_id=patch["patch_id"],
            prim_path=patch["instance_path"],
            name=patch["category"].replace("_", " "),
            source="native_scene",
            margin=self._native_surface_margin(),
            scene_existing=True,
            surface_z=patch["z"],
            semantic_categories=(patch["category"],),
            dimensions=(hi_x - lo_x, hi_y - lo_y, 0.002),
            geometry_center=((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, patch["z"]),
        )

    def _publish_native_support_geometry(self):
        """Adapt static world-space supports to the existing local pick contract.

        Native furniture is compiled into triangle chunks, so its USD instance
        path has no independent rigid-body snapshot. These bounds describe the
        selected support, not a solid box to insert into the navigation map.
        """
        patch = self._native_runtime.sampler.patch_map[
            self._active_platform_spec.platform_id
        ]
        bounds = np.asarray(shape(patch["support_polygon"]).bounds, dtype=float)
        center = (bounds[:2] + bounds[2:]) / 2
        half = (bounds[2:] - bounds[:2]) / 2
        self._active_platform_obb = (center, np.eye(2), half)
        self._furniture_sampler = NativePickSurfaceSampler(self)
        self.task_info.update(
            active_platform_geometry_source="native_inventory_world_support",
            active_platform_support_polygon=deepcopy(patch["support_polygon"]),
            active_platform_snapshot_required=False,
            active_platform_aabb_min=[*bounds[:2], float(patch["z_min"])],
            active_platform_aabb_max=[*bounds[2:], float(patch["z"])],
            active_platform_obb_center_xy=center.tolist(),
            active_platform_obb_axes_xy=np.eye(2).tolist(),
            active_platform_obb_half_extents_xy=half.tolist(),
            active_platform_spawn_mode="native",
        )
        # The native snapshot adapter replaces the shared platform-pose update,
        # including its publication of the sampled access side. Without this,
        # the first target's grasp filter falls back to the enclosing rectangle's
        # outward vector, even when sampling already selected another approach.
        direction = getattr(self, "_active_platform_access_dir_xy", None)
        if direction is not None:
            self.task_info.update(
                active_platform_access_dir_xy=np.asarray(direction, dtype=float).tolist(),
                active_platform_access_axis=int(self._active_platform_access_axis or 0),
                active_platform_access_sign=float(self._active_platform_access_sign),
            )
        else:
            for key in ("active_platform_access_dir_xy", "active_platform_access_axis",
                        "active_platform_access_sign"):
                self.task_info.pop(key, None)
        # Do not inherit a previous added platform's padded collision bounds.
        for key in (
            "active_platform_nav_aabb_min",
            "active_platform_nav_aabb_max",
            "active_platform_nav_obb_half_extents_xy",
            "active_platform_nav_obstacle_padding",
            "active_platform_snapshot_found",
        ):
            self.task_info.pop(key, None)

    def _target_supported_on_platform(self, snapshot):
        if self._native_group_choice.source != "native":
            return super()._target_supported_on_platform(snapshot)
        state = (
            find_rigid_body_state(snapshot, self._target_prim_path)
            if snapshot is not None
            else None
        )
        if state is None:
            self.task_info["platform_support_check"] = "missing_native_target_state"
            return False
        obj = next(
            o
            for o in self._native_layout.objects
            if o.prim_path == self._target_prim_path
        )
        vertices = Rotation.from_quat(state.orientation).apply(
            self._native_runtime.assets[obj.object_id].geometry.vertices
        ) + np.asarray(state.position)
        patch = self._native_patch(obj.support_id)
        bottom = float(vertices[:, 2].min())
        self.task_info["target_bottom_z"] = bottom
        if not shape(patch["support_polygon"]).covers(
            MultiPoint(vertices[:, :2]).convex_hull
        ):
            self.task_info["platform_support_check"] = "outside_native_support"
            return False
        # A reconstructed seat retains its original height variation. Settling
        # below its highest vertex is not falling through the support.
        support_bottom = patch["z_min"] if patch.get("continuous_support") else patch["z"]
        if bottom < support_bottom - self.config.platform_support_z_tolerance:
            self.task_info["platform_support_check"] = "below_native_support"
            return False
        # Preserve the inherited lift transition: rising above the surface is
        # allowed, and the caller stops checking support after a confirmed lift.
        self.task_info["platform_support_check"] = "ok_native_polygon"
        return True

    def _object_bottom_z(self, spec, body_pos, body_quat_xyzw):
        runtime = self._native_runtime
        if runtime is not None and spec.object_id in runtime.assets:
            vertices = runtime.assets[spec.object_id].geometry.vertices
            return float(
                (
                    Rotation.from_quat(body_quat_xyzw).apply(vertices)
                    + np.asarray(body_pos)
                )[:, 2].min()
            )
        return super()._object_bottom_z(spec, body_pos, body_quat_xyzw)

    def _clutter_supported(self, placement, state):
        obj = next(
            (
                o
                for o in self._native_layout.objects
                if o.prim_path == placement.spec.prim_path
            ),
            None,
        )
        if obj is None or obj.support_source != "native":
            return super()._clutter_supported(placement, state)
        asset = self._native_runtime.assets[obj.object_id].geometry
        vertices = Rotation.from_quat(state.orientation).apply(
            asset.vertices
        ) + np.asarray(state.position)
        patch = self._native_patch(obj.support_id)
        support = shape(patch["support_polygon"])
        footprint = MultiPoint(vertices[:, :2]).convex_hull
        bottom_z = float(vertices[:, 2].min())
        ok = (
            support.covers(footprint)
            and (patch["z_min"] if patch.get("continuous_support") else patch["z"]) - self.config.clutter_support_z_tolerance
            <= bottom_z <= patch["z"] + self.config.clutter_support_z_tolerance
        )
        self.task_info.setdefault("clutter_support_checks", {})[obj.prim_path] = {
            "status": "ok" if ok else "outside_native_support",
            "support_id": obj.support_id,
            "source": "native_polygon_and_runtime_collision_vertices",
            "body_position": np.asarray(state.position).tolist(),
            "body_orientation": np.asarray(state.orientation).tolist(),
            "bottom_z": bottom_z,
            "surface_z": float(patch["z"]),
            "support_z_delta": bottom_z - float(patch["z"]),
            "support_xy_covered": bool(support.covers(footprint)),
        }
        if not ok:
            self.task_info["clutter_support_checks"][obj.prim_path].update(
                support_overlap_fraction=float(
                    footprint.intersection(support).area / max(footprint.area, 1e-12)
                ),
                footprint_xy=list(footprint.exterior.coords)
                if footprint.geom_type == "Polygon"
                else [],
            )
        return bool(ok)

    def _clutter_contact_is_assigned_support(self, placement, external_names):
        if super()._clutter_contact_is_assigned_support(placement, external_names):
            return True
        layout = self._native_layout
        if layout is None:
            return False
        obj = next(
            (o for o in layout.objects if o.prim_path == placement.spec.prim_path), None
        )
        if obj is None or obj.support_source != "native":
            return False
        return self._native_contact_is_assigned_support(obj, external_names)

    def _native_contact_is_assigned_support(self, obj, external_names):
        if not external_names or any(not name for name in external_names):
            return False
        if all(self._contact_name_is_under_prim(name, obj.support_instance_path)
               for name in external_names):
            return True
        if getattr(self, '_native_runtime', None) is None:
            return False
        layout = self._native_layout
        key = (layout.layout_id, obj.object_id)
        cache = getattr(self, "_native_support_owner_cache", None)
        if cache is None or cache[0] != layout.layout_id:
            cache = self._native_support_owner_cache = (layout.layout_id, {})
        if key not in cache[1]:
            geometry = self._native_background_geometry()
            vertices = Rotation.from_quat(obj.quaternion_xyzw).apply(
                self._native_runtime.assets[obj.object_id].geometry.vertices) + np.asarray(obj.position)
            cache[1][key] = composite_support_instances(geometry.patches.values(), geometry.patches[obj.support_id],
                MultiPoint(vertices[:, :2]).convex_hull, geometry.config.surface_epsilon_m,
                reference_z=obj.center_xyz[2])
        owners = cache[1][key]
        allowed = all(
            any(self._contact_name_is_under_prim(name, owner) for owner in owners)
            for name in external_names
        )
        if allowed:
            self.task_info.setdefault("native_composite_support_contacts", {})[
                obj.prim_path
            ] = sorted(owners)
        return allowed
