"""Reuse an admission witness without bypassing online start/access checks."""
from copy import deepcopy
import time

import numpy as np
from .momanip_clutter_layout import ClutterObjectPlacement, object_footprint_offsets


class NativePairFallbackMixin:
    def _native_pair_witness(self):
        if (not self.config.native_pair_witness_fallback
                or self.config.far_spawn_enabled
                or getattr(self, '_requested_layout_target_count', None) != 2):
            return None
        cleanup = getattr(self, '_native_selected_cleanup', None)
        if cleanup is None:
            return None
        plan_id = cleanup.trace[0]['placement_plan_id']
        cache = getattr(self._native_cleanup, '_pair_admission_cache', {})
        return next((r for r in cache.get(self._native_layout.target_support_id, ())
                     if r['plan_id'] == plan_id and r['passed']), None)

    def _sample_native_pair_witness(self, witness):
        """Use only the selected world's pair, and recheck actual runtime geometry."""
        report = self.task_info.setdefault('native_pair_witness_fallback', {})
        report.update(accepted=False, plan_id=witness['plan_id'],
            objects=deepcopy(witness['objects']),
            geometry_evidence_kind='sampling_proposals_not_executed_poses',
            object_pose_proposals=[], robot_start_proposals=[],
            robot_start_proposal_count=0)
        specs = {s.object_id: s for s in self._object_specs}
        mode = self._active_platform_spec.prim_path
        candidates, placements = [], []
        for item in witness['objects']:
            spec = specs[item['object_id']]
            yaw = item['yaw_rad']
            quat = [0., 0., float(np.sin(yaw/2)), float(np.cos(yaw/2))]
            support = [*item['origin_xy'], float(self._active_platform_spec.surface_z)]
            geometry_valid = bool(self._placement_geometry_valid(spec, quat, support))
            proposal = dict(object_id=spec.object_id, prim_path=spec.prim_path,
                support_position=list(support), quaternion_xyzw=quat,
                runtime_geometry_valid=geometry_valid)
            report['object_pose_proposals'].append(proposal)
            if not geometry_valid:
                raise RuntimeError('native_pair_witness_runtime_geometry_rejected')
            position = self._object_spawn_position_on_surface(support, spec, quat)
            proposal['position'] = np.asarray(position, dtype=float).tolist()
            radius = object_footprint_offsets(spec, quat, self._active_platform_obb[1])[2]
            placements.append(ClutterObjectPlacement(spec, mode, 'target_platform_distractor',
                tuple(position), tuple(quat), radius))
            candidates.append(dict(object_id=spec.object_id, prim_path=spec.prim_path,
                placement_mode=mode, support_position=support))
        if len(candidates) != 2:
            raise RuntimeError('native_pair_witness_not_a_pair')
        # Rotate target order to avoid always assigning the smallest asset first.
        if self._rng.integers(2):
            candidates.reverse(); placements.reverse()
        self.task_info['instruction_target_class_sampling'] = dict(
            strategy='admission_witness_fallback_random_target_order',
            selected_group=placements[0].spec.instruction_taxonomy.confusion_group)
        self._target_prim_path = placements[0].spec.prim_path
        self._distractor_prim_path = self._distractor_initial_quat = None
        self._native_fixed_pair = candidates
        self._native_fixed_pair_deadline = time.monotonic() + self.config.native_shared_start_timeout_s
        # Earlier layout draws may have left a start report. Only preserve the
        # current witness's report when the outer reset clears task_info.
        self.task_info.pop('preplaced_group_start_sampling', None)
        try:
            pose, yaw, support, mode = self._sample_preplaced_target_group(candidates,
                max_attempts=self.config.native_shared_start_attempts,
                deadline=self._native_fixed_pair_deadline)
        except RuntimeError as exc:
            report['access_failure'] = str(exc)
            report['access_start_sampling'] = deepcopy(
                self.task_info.get('preplaced_group_start_sampling'))
            raise
        finally:
            self._native_fixed_pair = None
            self._native_fixed_pair_deadline = None
        self._clutter_object_placements = placements[1:]
        self._last_target_support_z = support[2]
        routes = deepcopy(self.task_info['target_candidate_nav_routes'])
        self._initialize_target_access_layout()
        self.task_info['target_candidate_nav_routes'] = routes
        self.task_info['native_pair_witness_fallback'].update(
            accepted=True, plan_id=witness['plan_id'], objects=deepcopy(witness['objects']))
        self.task_info['clutter_requested_counts'] = dict(target_platform_distractors=1,
            context_platforms=0, context_objects=0)
        self.task_info['target_assignment_capacity'] = dict(method='admission_witness_fallback',
            requested_targets=2, placed_targets=2)
        self.task_info['instruction_class_layout'] = dict(strategy='class_unique_per_platform', enabled=True,
            platform_confusion_groups={mode: sorted(p.spec.instruction_taxonomy.confusion_group for p in placements)})
        return pose, yaw, list(placements[0].position), list(placements[0].quaternion_xyzw), mode, None, None, None

    def _sample_robot_and_target_for_active_platform(self, *, deadline=None):
        pair = getattr(self, '_native_fixed_pair', None)
        if not pair:
            return super()._sample_robot_and_target_for_active_platform(deadline=deadline)
        from .base_pick_task import _CHASSIS_Z
        target = pair[0]['support_position']
        mode = pair[0]['placement_mode']
        if time.monotonic() >= self._native_fixed_pair_deadline:
            raise RuntimeError('preplaced_target_group_access_failed')
        # The usual furniture annulus, with the existing minimum-distance gate
        # moved before expensive route checks. Every target must clear it.
        xy = self._sample_robot_start_near_target(target[:2],
            placement_mode=mode,
            dist_min=max(self.config.furniture_robot_dist_min,
                         self.config.no_far_spawn_platform_initial_target_dist_min),
            dist_max=min(self.config.furniture_robot_dist_max, self.config.max_target_reachable_radius),
            footprint_radius=self._mode_footprint_radius[mode])
        if xy is None:
            raise RuntimeError('preplaced_target_group_access_failed')
        delta = np.asarray(target[:2])-xy
        yaw = float(np.arctan2(delta[1], delta[0]))
        pose = np.array([*xy, _CHASSIS_Z, 0., 0., np.sin(yaw/2), np.cos(yaw/2)])
        report = self.task_info.setdefault('native_pair_witness_fallback', {})
        report['robot_start_proposal_count'] = report.get('robot_start_proposal_count', 0) + 1
        proposals = report.setdefault('robot_start_proposals', [])
        if len(proposals) < 32:
            proposals.append(dict(base_pose_xyzw=pose.tolist(), yaw_rad=yaw,
                target_support_position=list(target), placement_mode=mode,
                access_check_status='not_certified_by_this_record'))
        return pose, yaw, target, mode

    def _access_spawn_from_sample(self, sample):
        if getattr(self, '_native_fixed_pair', None):
            # Retry the joint start sampler; this single-target fallback does
            # not apply its multi-target distance/initial arm prechecks.
            return None
        return super()._access_spawn_from_sample(sample)

    def _no_far_spawn_access_route_ok(self, *, deadline, **kwargs):
        fixed_deadline = getattr(self, '_native_fixed_pair_deadline', None)
        if fixed_deadline is not None:
            deadline = min(deadline, fixed_deadline)
        if not getattr(self.config, 'native_route_stand_budget', False):
            return super()._no_far_spawn_access_route_ok(deadline=deadline, **kwargs)
        previous = getattr(self, '_native_route_stand_deadline', None)
        now = time.monotonic()
        self._native_route_stand_deadline = min(deadline, now+max(0., deadline-now)*.25)
        try:
            return super()._no_far_spawn_access_route_ok(deadline=deadline, **kwargs)
        finally:
            self._native_route_stand_deadline = previous
