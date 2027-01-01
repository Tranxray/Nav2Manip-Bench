"""VLN v1.3.2 execution with Pick v0.6 same-platform clutter and pairing."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
import time
from typing import Any
from types import SimpleNamespace

import numpy as np

from .momanip_pick_v0_5_task import MomanipPickV0_5Task
from .pick_release import shared_pick_release
from .momanip_pick_v0_6_task import (
    MomanipPickV0_6Task,
    MomanipPickV0_6TaskConfig,
    MomanipTargetAssignmentRequest,
)
from .momanip_vln_pick_v0_task import MomanipVLNPickV0Task, MomanipVLNPickV0TaskConfig


@dataclass
class MomanipVLNPickV1_4TaskConfig(
    MomanipVLNPickV0TaskConfig, MomanipPickV0_6TaskConfig
):
    """Keep VLN defaults and use v0.6 clutter on the target platform only."""

    vln_release_version: str | None = None

    target_platform_distractors_max: int = 1
    context_platforms_min: int = 0
    context_platforms_max: int = 0
    context_objects_per_platform_max: int = 1
    # Multiple targets may share one accessible side. This placement precheck
    # only establishes a possible approach; each target still needs a full route.
    vln_platform_route_precheck_min_stand_directions: int = 1
    vln_multi_target_start_prefix_preference: bool = False
    vln_recheck_skipped_targets_from_shared_start: bool = False
    vln_count_schedule_failed_reset_limit: int = 2


class MomanipVLNPickV1_4Task(MomanipVLNPickV0Task, MomanipPickV0_6Task):
    name = "momanip_vln_pick_v1_4"
    _RECOVERY_CONTEXT_ATTRS = MomanipPickV0_6Task._RECOVERY_CONTEXT_ATTRS + (
        "_vln_route_xy",
        "_vln_transition_xy",
        "_vln_pick_route_xy",
        "_vln_prevalidated_pick_approach_candidates",
        "_vln_prevalidated_pick_approach_alternatives",
        "_vln_pick_goal_route_alternatives",
        "_v14_initial_annotation",
    )

    def __init__(
        self, config: MomanipVLNPickV1_4TaskConfig | None = None, *, agent: Any = None
    ) -> None:
        self._v14_initial_annotation = None
        self._v14_local_layout_sampling = False
        self._v14_fixed_target_sample = None
        self._v14_fixed_start = None
        self._v14_group_spawn_turn = None
        self._v14_restoring_assignment = False
        super().__init__(config or MomanipVLNPickV1_4TaskConfig(), agent=agent)

    @staticmethod
    def _validate_clutter_config(config: MomanipVLNPickV1_4TaskConfig) -> None:
        if config.vln_release_version not in (None, "v1.4.10", "v1.4.10.1", "v1.4.10.2"):
            raise ValueError(f"Unsupported VLN release: {config.vln_release_version}")
        if config.vln_release_version is not None and (
            not shared_pick_release(config)
            or config.target_assignment_retention_policy != "min_two_targets_v1"
            or config.vln_require_min_path_length
        ):
            raise ValueError("This navigation task requires shared picking, multiple targets and distance constraints")
        if config.vln_count_schedule_failed_reset_limit < 1:
            raise ValueError("vln_count_schedule_failed_reset_limit must be positive")
        if config.context_platforms_min != 0 or config.context_platforms_max != 0:
            raise ValueError(
                "VLN-Pick v1.4 supports target-platform distraction only; "
                "context_platforms_min and context_platforms_max must both be 0"
            )
        MomanipPickV0_6Task._validate_clutter_config(config)

    def reset(
        self,
        env: Any,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: Any | None = None,
    ) -> None:
        self._v14_initial_annotation = None
        try:
            super().reset(env, episode_id=episode_id, seed=seed, snapshot=snapshot)
        except RuntimeError as error:
            from .scene_cleanup_runtime import spatial_reset_failure

            spatial_failure = spatial_reset_failure(error) or str(error).startswith(
                "initial_robot_scene_collision:"
            )
            if snapshot is None and spatial_failure:
                self._record_failed_layout_count(str(error))
            raise
        else:
            if snapshot is None:
                if self.task_info.get("vln_route_valid") is False:
                    self._record_failed_layout_count("vln_route_sampling_failed")
                else:
                    self._v14_count_slot_failures = 0

    def _record_failed_layout_count(self, reason: str) -> None:
        schedule = self.config.multi_target_count_schedule
        requested = getattr(self, "_requested_layout_target_count", None)
        if not self.multi_target_assignment_enabled or not schedule or requested is None:
            return
        failures = getattr(self, "_v14_count_slot_failures", 0) + 1
        deferred = failures >= self.config.vln_count_schedule_failed_reset_limit
        diagnostic = {
            "requested_targets": requested,
            "consecutive_failed_resets": failures,
            "deferred": deferred,
            "reason": reason,
        }
        if deferred:
            # An impossible count must not starve later counts. Preserve the
            # cycle so dense slots are revisited, and audit the exported ratio.
            # A dense slot may already have fallen back from six to four.
            # Do not immediately retry another equally large slot before a
            # smaller layout has had a chance to initialize in this scene.
            offset = next(
                (step for step in range(1, len(schedule) + 1)
                 if schedule[(self._count_schedule_index + step) % len(schedule)] < requested),
                1,
            )
            self._count_schedule_index += offset
            self._requested_layout_target_count = None
            diagnostic["next_targets"] = schedule[self._count_schedule_index % len(schedule)]
        self.task_info["vln_layout_count_schedule"] = diagnostic
        self._v14_count_slot_failures = 0 if deferred else failures

    def _activate_episode_platform(self, simulator: Any) -> None:
        self._context_platform_specs = []
        self._context_platform_placements = []
        self._context_surface_samplers = {}
        super()._activate_episode_platform(simulator)

    def _set_vln_active_platform_obstacle(self) -> None:
        obstacles = []
        height_intervals = []
        padding = float(self.config.platform_nav_obstacle_padding)
        if self._active_platform_obb is not None:
            center, axes, half = self._active_platform_obb
            obstacles.append((center, axes, np.asarray(half) + padding))
            low = self.task_info.get("active_platform_aabb_min")
            high = self.task_info.get("active_platform_aabb_max")
            height_intervals.append(
                (float(low[2]), float(high[2]))
                if low is not None and high is not None else None
            )
        for placement in self._context_platform_placements:
            spec = self._platform_spec_by_prim[placement.prim_path]
            obb = self._platform_obb_from_pose(spec, np.asarray(placement.pose_7d))
            if obb is None:
                raise RuntimeError(
                    f"VLN context platform has no navigation OBB: {placement.prim_path}"
                )
            obstacles.append((obb[0], obb[1], obb[2] + padding))
            height_intervals.append(None)
        self._require_vln_traversability().set_dynamic_obbs(
            obstacles, height_intervals=height_intervals
        )
        self._navmesh_sampler.set_obstacle_obbs(obstacles)
        self.task_info["vln_dynamic_platform_obstacle_count"] = len(obstacles)

    def _sample_robot_and_target_with_nav_path(self):
        if self._v14_local_layout_sampling:
            # Compose both targets with v0.6's local support/access checks first.
            return MomanipPickV0_5Task._sample_robot_and_target_with_nav_path(self)
        return super()._sample_robot_and_target_with_nav_path()

    def _sample_v0_6_primary_target(self):
        # A synthesized open-platform lane belongs to one proposed layout.
        # Reusing it after that layout fails turns all remaining retries into
        # probes of the same edge, even when another side has valid VLN stands.
        previous = self.task_info.get("clutter_open_platform_edge_access")
        if (self._v14_local_layout_sampling and self.multi_target_assignment_enabled
                and previous is not None
                and self._active_platform_spawn_mode == "open_random"):
            history = self.task_info.setdefault("vln_layout_access_resampling", [])
            history.append(deepcopy(previous))
            self._active_platform_access_axis = None
            self._active_platform_access_dir_xy = None
            self._active_platform_access_sign = 1.0
            self.task_info.pop("clutter_open_platform_edge_access")
        return super()._sample_v0_6_primary_target()

    def _layout_support_has_vln_guide(
        self, support_position, *, robot_xy, placement_mode, deadline=None,
        require_distant_start=False,
    ) -> bool:
        if not self.multi_target_assignment_enabled or not self._v14_local_layout_sampling:
            return True
        self._set_vln_active_platform_obstacle()
        start = np.asarray(robot_xy if robot_xy is not None else support_position[:2], dtype=float)[:2]
        limit = time.monotonic() + max(0.0, float(self.config.clutter_reset_target_pair_timeout_s))
        if deadline is not None:
            limit = min(limit, float(deadline))
        if time.monotonic() >= limit:
            return False
        radius = max(
            float(self.config.vln_hard_clearance_m),
            float(self.config.vln_route_footprint_radius_m),
            float(self._mode_footprint_radius.get(str(placement_mode), self.config.furniture_footprint_radius)),
        )
        component_results = {}
        distant_checks = []

        def has_distant_start(goal):
            if time.monotonic() >= limit:
                return False
            backend = self._require_vln_traversability()
            clearance = float(self.config.vln_traversability_obstacle_clearance_m)
            components, _ = backend.component_ids_at_points(
                [goal], footprint_radius=radius, obstacle_clearance=clearance,
            )
            for component in sorted(components):
                if component not in component_results:
                    # This is an existence query, so use an independent RNG:
                    # inspecting extra stands must not consume rollout seeds.
                    starts = backend.sample_positions(
                        np.random.default_rng(0), count=1,
                        footprint_radius=radius, obstacle_clearance=clearance,
                        target_xy=np.asarray(support_position, dtype=float)[:2],
                        distance_min=float(self.config.vln_start_target_distance_min),
                        distance_max=float(self.config.vln_start_target_distance_max),
                        spacing=max(float(self.config.vln_candidate_spacing_m), 1e-3),
                        allowed_component_ids={component},
                    )
                    component_results[component] = bool(starts)
                distant_checks.append({
                    "goal_xy": np.asarray(goal, dtype=float).tolist(),
                    "component": int(component),
                    "has_distant_start": component_results[component],
                })
                if component_results[component]:
                    return True
            return False

        candidates = self._vln_pick_goal_candidates(
            target_xy=np.asarray(support_position, dtype=float)[:2],
            start_xy=start, placement_mode=str(placement_mode),
            footprint_radius=radius, deadline=limit,
            first_valid_only=True,
            goal_filter=has_distant_start if require_distant_start else None,
        )
        self.task_info["vln_layout_guide_validation_last"] = {
            "support_position": [float(v) for v in support_position],
            "candidate_count": len(candidates),
            "ok": bool(candidates),
            "requires_connected_distant_start": bool(require_distant_start),
            "distant_start_checks": distant_checks,
            "scope": "Stand and optional distant-start existence only; full route and manipulation still required",
        }
        if require_distant_start:
            self.task_info["vln_primary_layout_guide_validation_last"] = deepcopy(
                self.task_info["vln_layout_guide_validation_last"]
            )
        return bool(candidates)

    def _primary_target_support_valid_for_layout(
        self, support_position, *, robot_xy, placement_mode,
    ) -> bool:
        started = time.monotonic()
        try:
            return self._layout_support_has_vln_guide(
                support_position, robot_xy=robot_xy, placement_mode=placement_mode,
                require_distant_start=True,
            )
        finally:
            timing = self.task_info.setdefault("clutter_reset_stage_timing_s", {})
            key = "primary_layout_guide_validation"
            timing[key] = timing.get(key, 0.0) + time.monotonic() - started

    def _target_candidate_support_reachable(
        self, support_position, *, robot_xy, placement_mode, deadline=None,
    ) -> bool:
        started = time.monotonic()
        try:
            local_ok = super()._target_candidate_support_reachable(
                support_position, robot_xy=robot_xy,
                placement_mode=placement_mode, deadline=deadline,
            )
        finally:
            timing = self.task_info.setdefault("clutter_reset_stage_timing_s", {})
            key = "candidate_local_support_validation"
            timing[key] = timing.get(key, 0.0) + time.monotonic() - started
        if not local_ok:
            return False
        started = time.monotonic()
        try:
            return self._layout_support_has_vln_guide(
                support_position, robot_xy=robot_xy,
                placement_mode=placement_mode, deadline=deadline,
            )
        finally:
            key = "candidate_layout_guide_validation"
            timing[key] = timing.get(key, 0.0) + time.monotonic() - started

    def _target_candidate_local_route_validation_enabled(self) -> bool:
        if self._v14_local_layout_sampling and self.multi_target_assignment_enabled:
            # The nearby composition pose is discarded when the distant VLN
            # start is sampled. Requiring a path from that temporary pose can
            # reject an otherwise usable target on another side of the table.
            # Each assignment still plans from the actual shared snapshot start.
            return False
        return super()._target_candidate_local_route_validation_enabled()

    def _sample_robot_and_target_for_active_platform(
        self, *, deadline: float | None = None
    ):
        if self._v14_local_layout_sampling:
            # Local composition skips distant VLN routing, but must retain
            # the shared platform-access recovery for both floor outcomes.
            return super()._sample_robot_and_target_for_active_platform(
                deadline=deadline
            )
        if self._v14_fixed_target_sample is not None:
            return self._v14_fixed_target_sample
        return super()._sample_robot_and_target_for_active_platform(deadline=deadline)

    def _prepare_vln_grasp_distance_policy(
        self, *, position: Any, quaternion: Any, robot_pose: Any,
        placement_mode: str, support_z: float, source: str,
    ) -> None:
        if not self.config.vln_shared_pick_distance_preference_enabled:
            return
        # Preview the existing grasp selector before route selection. Isolate
        # its annotations and yaw-coverage RNG from the real episode selector.
        preview = copy(self)
        preview.task_info = deepcopy(self.task_info)
        preview._rng = deepcopy(self._rng)
        preview._grasp_library_cache = deepcopy(self._grasp_library_cache)
        if hasattr(self, "_round_grasp_coverage"):
            preview._round_grasp_coverage = deepcopy(self._round_grasp_coverage)
        preview.task_info.update(target_placement_mode=placement_mode,
                                 target_support_z=float(support_z),
                                 active_platform_spawn_mode=self._active_platform_spawn_mode)
        from long_horizon_vla.solver import quat_to_matrix
        offset = self._target_center_offset_local
        center = np.asarray(position, dtype=float)
        if offset is not None:
            center = center + quat_to_matrix(np.asarray(quaternion)) @ np.asarray(offset)
        selected = preview._select_library_grasp(
            target_state=SimpleNamespace(position=position, orientation=quaternion),
            robot_world_pose=robot_pose, obj_center_world=center,
        )
        candidate = selected[0] if selected is not None else {}
        preference_info = dict(preview.task_info, selected_grasp_candidate=candidate)
        preferred = self.agent._base_nav_preferred_goal_dist(
            placement_mode=placement_mode, info=preference_info,
        )
        self.task_info["vln_grasp_distance_policy"] = {
            "target_prim_path": self._target_prim_path,
            "family": candidate.get("family"), "source": source,
            "preferred_distance_m": float(preferred),
            "selector": "shared_pick", "preview_only": True,
        }

    def _do_randomize(self):
        self._v14_local_layout_sampling = True
        try:
            sample = self._compose_support_layout()
        finally:
            self._v14_local_layout_sampling = False
        pose, yaw, target_pos, quat, placement_mode, *rest = sample
        support = [*target_pos[:2], float(self._last_target_support_z)]
        self._prepare_vln_grasp_distance_policy(
            position=target_pos, quaternion=quat, robot_pose=(pose[:3], pose[3:]),
            placement_mode=placement_mode, support_z=self._last_target_support_z,
            source="sampled_target_pose",
        )
        self._v14_fixed_target_sample = (pose, yaw, support, placement_mode)
        try:
            pose, yaw, _, _ = super()._sample_robot_and_target_with_nav_path()
        finally:
            self._v14_fixed_target_sample = None
        self.task_info["vln_route_target_prim_path"] = self._target_prim_path
        return pose, yaw, target_pos, quat, placement_mode, *rest

    def _compose_support_layout(self):
        """Compose objects before the shared VLN route selection."""
        return super()._do_randomize()

    def _sample_vln_start_candidates(self, **kwargs):
        if self._v14_fixed_start is None:
            candidates = super()._sample_vln_start_candidates(**kwargs)
            candidates = [
                p
                for p in candidates
                if self._robot_spawn_context_platform_clearance(p)[0]
            ]
            return self._filter_vln_pair_start_candidates(
                self._filter_multi_target_start_distances(candidates), **kwargs
            )
        xy, _ = self._v14_fixed_start
        distance = float(np.linalg.norm(np.asarray(kwargs["target_xy"]) - xy))
        if (
            not self.config.vln_start_target_distance_min
            <= distance
            <= self.config.vln_start_target_distance_max
        ):
            return []
        self.task_info["vln_start_sampling_clearance"] = {
            "source": "target_assignment_snapshot",
            "candidate_count": 1,
            "forced_start_xy": xy.tolist(),
        }
        return self._filter_vln_pair_start_candidates([xy.copy()], **kwargs)

    def _filter_vln_pair_start_candidates(self, candidates, **kwargs):
        """Check every possible counterpart before freezing the shared spawn.

        Distance and connected grasp-stand components are cheap prerequisites,
        not a full B route or arm plan. B still plans from its restored snapshot.
        """
        if not candidates or not self.target_assignment_pairing_enabled:
            return candidates
        # v1.4.8 retains any two successful targets. Requiring every counterpart
        # here would undo its shared-start eligibility rule above.
        if self.multi_target_assignment_enabled:
            return candidates
        counterparts = [
            item for item in getattr(self, "_clutter_object_placements", [])
            if item.role == "target_platform_distractor"
        ]
        if not counterparts:
            return candidates
        points = np.asarray(candidates, dtype=float)[:, :2]
        lower = float(self.config.vln_start_target_distance_min)
        upper = float(self.config.vln_start_target_distance_max)
        targets = [(str(self._target_prim_path), np.asarray(kwargs["target_xy"]))]
        targets.extend((str(p.spec.prim_path), np.asarray(p.position[:2]))
                       for p in counterparts)
        distances = np.asarray([np.linalg.norm(points - xy, axis=1)
                                for _, xy in targets])
        keep = np.all((distances >= lower) & (distances <= upper), axis=0)
        audit = {
            "distance_min_m": lower, "distance_max_m": upper,
            "target_prims": [prim for prim, _ in targets],
            "starts": [{"xy": point.tolist(), "distances_m": distances[:, i].tolist(),
                        "distance_ok": bool(keep[i])}
                       for i, point in enumerate(points)],
            "counterpart_components": [],
            "scope": "pair_distance_and_grasp_stand_connectivity_only",
        }
        self.task_info["vln_pair_start_validation"] = audit
        if not keep.any():
            audit["accepted_count"] = 0
            return []
        mode = str(kwargs["placement_mode"])
        radius = max(float(self.config.vln_hard_clearance_m),
                     float(self.config.vln_route_footprint_radius_m),
                     float(self._mode_footprint_radius.get(
                         mode, self.config.furniture_footprint_radius)))
        backend = self._require_vln_traversability()
        component_kwargs = dict(
            footprint_radius=radius,
            obstacle_clearance=float(self.config.vln_traversability_obstacle_clearance_m),
        )
        _, start_metrics = backend.component_ids_at_points(points, **component_kwargs)
        start_components = start_metrics["anchor_components"]
        for counterpart in counterparts:
            # Use the normal stand generator in the counterpart's context,
            # without publishing its diagnostics as A's selected plan.
            original_info, original_prim = self.task_info, self._target_prim_path
            self.task_info = deepcopy(original_info)
            self._target_prim_path = counterpart.spec.prim_path
            self.task_info["target_pos"] = list(counterpart.position)
            try:
                goals = self._vln_pick_goal_candidates(
                    target_xy=np.asarray(counterpart.position[:2]),
                    start_xy=np.asarray(kwargs["goal_anchor_xy"]),
                    placement_mode=counterpart.support_platform_prim_path,
                    footprint_radius=radius, deadline=kwargs["deadline"],
                )
            finally:
                self.task_info, self._target_prim_path = original_info, original_prim
            components, metrics = backend.component_ids_at_points(
                [g["goal_xy"] for g in goals], **component_kwargs)
            connected = [c is not None and c in components for c in start_components]
            keep &= np.asarray(connected)
            audit["counterpart_components"].append({
                "prim_path": str(counterpart.spec.prim_path),
                "goal_count": len(goals), "metrics": metrics,
                "connected_starts": connected,
            })
            if not keep.any():
                break
        audit["accepted_count"] = int(keep.sum())
        return [point for point, accepted in zip(candidates, keep) if accepted]

    def _filter_multi_target_start_distances(self, candidates):
        """A retained layout needs two targets eligible from the same start.

        This only checks the configured distance annulus. Connected routes,
        controller execution and manipulation are still validated per target.
        """
        if (not self.multi_target_assignment_enabled
                or getattr(self, "_v14_fixed_target_sample", None) is None):
            return candidates
        positions = {}
        for row in self.task_info.get("target_candidate_placement_validation", []):
            if row.get("stand_reachable") is False:
                continue
            prim = row.get("prim_path")
            point = np.asarray(row.get("support_position", []), dtype=float)
            if prim and point.shape == (3,) and np.all(np.isfinite(point)):
                positions[str(prim)] = point[:2]
        # Missing layout metadata is not evidence that a target is unreachable.
        if len(positions) < 2:
            return candidates
        target_xy = np.asarray(list(positions.values()), dtype=float)
        minimum = float(self.config.vln_start_target_distance_min)
        maximum = float(self.config.vln_start_target_distance_max)
        kept = []
        for point in candidates:
            distances = np.linalg.norm(target_xy - np.asarray(point)[:2], axis=1)
            if np.count_nonzero((distances >= minimum) & (distances <= maximum)) >= 2:
                kept.append(point)
        self.task_info["vln_start_multi_target_distance"] = {
            "input_count": len(candidates), "candidate_count": len(kept),
            "eligible_target_count": len(positions), "required_targets": 2,
            "distance_min_m": minimum, "distance_max_m": maximum,
            "scope": "Distance eligibility only; full per-target route checks remain",
        }
        if (self.config.vln_multi_target_start_prefix_preference
                and self.config.vln_require_min_path_length):
            # Object distance includes the grasp stand offset and local suffix.
            # Prefer enough estimated prefix for two targets, without excluding
            # nearer starts whose obstacle detours may satisfy the true length.
            # Preserve the existing randomized regional order inside each tier.
            reserve = max(0.0, float(self.config.vln_goal_grasp_distance_preferred_m)) + max(
                0.0, float(self.config.vln_transition_target_distance_max)
            )
            preferred, fallback = [], []
            for point in kept:
                distances = np.linalg.norm(target_xy - np.asarray(point)[:2], axis=1)
                eligible = (distances >= minimum) & (distances <= maximum)
                enough_prefix = distances - reserve >= float(self.config.vln_min_path_length_m)
                bucket = preferred if np.count_nonzero(eligible & enough_prefix) >= 2 else fallback
                bucket.append(point)
            self.task_info["vln_start_multi_target_prefix_preference"] = {
                "preferred_count": len(preferred), "fallback_count": len(fallback),
                "estimated_local_distance_m": reserve,
                "required_global_length_m": float(self.config.vln_min_path_length_m),
                "required_targets": 2,
                "scope": "Ordering estimate only; no candidates removed; actual route length remains authoritative",
            }
            kept = preferred + fallback
        return kept

    def _vln_initial_route_yaw(self, route: Any, route_yaw: Any = None) -> float:
        if self._v14_fixed_start is not None and self._v14_group_spawn_turn is None:
            return float(self._v14_fixed_start[1])
        # Spawn-turn group (A spawned rotated): every paired episode turns in
        # place from the shared spawn to its own route heading first.
        return super()._vln_initial_route_yaw(route, route_yaw)

    # Spawn-turn data: whether a layout spawns rotated is
    # drawn once, by the group's first (A) episode. Paired (B) episodes restore
    # A's snapshot, so they share its physical spawn; in a rotated group each
    # turns in place from there to its own route heading, in an unrotated
    # group they are unchanged. B never draws a turn of its own.
    def _draw_vln_spawn_turn_deg(self) -> float | None:
        if self._v14_fixed_start is not None:
            return None
        return super()._draw_vln_spawn_turn_deg()

    def _vln_spawn_turn_for_route(self, route_yaw: float, drawn_deg: float | None) -> float | None:
        if self._v14_fixed_start is None or self._v14_group_spawn_turn is None:
            return super()._vln_spawn_turn_for_route(route_yaw, drawn_deg)
        delta = float(route_yaw) - float(self._v14_fixed_start[1])
        delta = float(np.arctan2(np.sin(delta), np.cos(delta)))
        if abs(delta) < 1e-6:
            return None
        return float(np.rad2deg(delta))

    def capture_target_assignment_group(self, snapshot: Any) -> None:
        # A failed VLN reset can return a near-platform fallback pose solely
        # to report the sampling failure. It is not a valid shared VLN start.
        # Keep the A failure, but never queue B from that fallback (or from a
        # stale request). Valid starts still evaluate B even if A later fails.
        if not self.task_info.get("vln_route_valid", False):
            self._counterfactual_target_request = None
            self._multi_target_requests = []
            self._multi_target_accepted = set()
            self.task_info["target_assignment_capture_skipped_reason"] = (
                "invalid_vln_initial_route"
            )
            return
        self.task_info.pop("target_assignment_capture_skipped_reason", None)
        super().capture_target_assignment_group(snapshot)
        if (
            self.config.vln_recheck_skipped_targets_from_shared_start
            and self.multi_target_assignment_enabled
            and int(self.task_info.get("target_assignment_index", -1)) == 0
        ):
            self._recheck_skipped_targets_from_shared_start(snapshot)

    def _recheck_skipped_targets_from_shared_start(self, snapshot: Any) -> None:
        """Append optional targets whose stand exists from the final VLN start.

        The initial placement gate uses a temporary nearby pose. Preserve that
        result and the existing queue priority; a passing recheck only permits
        a full route and manipulation attempt from the same frozen snapshot.
        """
        skipped = set(self.task_info.get("target_assignment_skipped_prim_paths") or [])
        mode = self.task_info.get("target_placement_mode")
        start = np.asarray(self.task_info.get("robot_spawn_xy", []), dtype=float)
        if not skipped or not mode or mode == "floor" or start.shape != (2,) or not np.isfinite(start).all():
            return
        rows = {str(row["prim_path"]): row for row in self.task_info.get("target_candidate_placement_validation", [])}
        sides = self.task_info.get("target_candidate_access_sides", {})
        radius = max(
            float(self.config.vln_hard_clearance_m),
            float(self.config.vln_route_footprint_radius_m),
            float(self._mode_footprint_radius.get(str(mode), self.config.furniture_footprint_radius)),
        )
        # One shared budget for all optional targets. The finite stand library
        # can finish a geometry query after the deadline; never accept it then.
        deadline = time.monotonic() + max(0., float(self.config.clutter_reset_target_pair_timeout_s))
        original_info = self.task_info
        attrs = ("_active_platform_access_axis", "_active_platform_access_sign", "_active_platform_access_dir_xy")
        original_access = {name: getattr(self, name) for name in attrs}
        rescued = []
        checks = []
        try:
            self.task_info = deepcopy(original_info)
            for index, prim in enumerate(original_info.get("target_candidate_prim_paths", [])):
                if index == 0 or prim not in skipped or prim not in sides:
                    continue
                if time.monotonic() >= deadline:
                    break
                support = np.asarray(rows.get(prim, {}).get("support_position", []), dtype=float)
                if support.shape != (3,) or not np.isfinite(support).all():
                    continue
                self._set_access_side(sides[prim])
                candidates = self._vln_pick_goal_candidates(
                    target_xy=support[:2], start_xy=start, placement_mode=str(mode),
                    footprint_radius=radius, deadline=deadline, first_valid_only=True,
                    goal_filter=lambda _: time.monotonic() < deadline,
                )
                passed = bool(candidates) and time.monotonic() < deadline
                checks.append({"prim_path": prim, "stand_found": passed})
                if passed:
                    rescued.append((index, prim))
        finally:
            self.task_info = original_info
            for name, value in original_access.items():
                setattr(self, name, value)
        self.task_info["target_assignment_shared_start_recheck"] = {
            "checks": checks, "added_prim_paths": [prim for _, prim in rescued],
            "scope": "Stand existence only; full navigation and grasp checks still required",
        }
        rescued_prims = {prim for _, prim in rescued}
        self.task_info["target_assignment_skipped_prim_paths"] = [
            prim for prim in original_info.get("target_assignment_skipped_prim_paths", [])
            if prim not in rescued_prims
        ]
        if not self.task_info["target_assignment_skipped_prim_paths"]:
            self.task_info["target_assignment_skip_reason"] = None
        if rescued:
            context = (
                deepcopy(self._multi_target_requests[0].task_context)
                if self._multi_target_requests else self.capture_recovery_context()
            )
            context["task_info"].update({
                key: deepcopy(self.task_info[key]) for key in (
                    "target_assignment_shared_start_recheck",
                    "target_assignment_skipped_prim_paths",
                    "target_assignment_skip_reason",
                )
            })
            self._multi_target_requests.extend(
                MomanipTargetAssignmentRequest(
                    snapshot=deepcopy(snapshot), task_context=deepcopy(context),
                    target_prim_path=prim, assignment_index=index,
                ) for index, prim in rescued
            )

    def _restore_target_assignment_context(
        self, request: MomanipTargetAssignmentRequest
    ) -> None:
        self._v14_restoring_assignment = True
        try:
            super()._restore_target_assignment_context(request)
        finally:
            self._v14_restoring_assignment = False
        self._v14_initial_annotation = None
        group_turn = self.task_info.get("vln_spawn_turn")
        self._v14_group_spawn_turn = dict(group_turn) if isinstance(group_turn, dict) else None
        # A's route and guide are target-specific. Never reuse them for B.
        for key in list(self.task_info):
            if key.startswith(("vln_", "online_pick_approach_")):
                self.task_info.pop(key)
        self._vln_route_xy = self._vln_transition_xy = self._vln_pick_route_xy = None
        self._vln_prevalidated_pick_approach_candidates = []
        self._vln_prevalidated_pick_approach_alternatives = []
        self._vln_pick_goal_route_alternatives = []
        self._validated_nav_path_xy = self._validated_nav_goal_xy = None
        self._set_vln_active_platform_obstacle()
        xy = np.asarray(self.task_info["robot_spawn_xy"], dtype=float)
        yaw = float(self.task_info["robot_yaw"])
        target = self.task_info["target_pos"]
        if self.config.vln_shared_pick_distance_preference_enabled:
            from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state
            state = find_rigid_body_state(request.snapshot, self._target_prim_path)
            if state is None:
                raise ValueError("Shared VLN distance policy requires the assignment target pose")
            from .base_pick_task import _yaw_to_quat_xyzw
            self._prepare_vln_grasp_distance_policy(
                position=state.position, quaternion=state.orientation,
                robot_pose=([*xy, 0.0], _yaw_to_quat_xyzw(yaw)),
                placement_mode=self.task_info["target_placement_mode"],
                support_z=self._last_target_support_z, source="assignment_snapshot",
            )
        self._v14_fixed_start = (xy, yaw)
        self._v14_fixed_target_sample = (
            np.asarray([*xy, 0.0, 0.0, 0.0, 0.0, 1.0]),
            yaw,
            [*target[:2], float(self._last_target_support_z)],
            self.task_info["target_placement_mode"],
        )
        try:
            super()._sample_robot_and_target_with_nav_path()
        finally:
            self._v14_fixed_start = self._v14_fixed_target_sample = None
            group_turn, self._v14_group_spawn_turn = self._v14_group_spawn_turn, None
        if isinstance(self.task_info.get("vln_spawn_turn"), dict) and group_turn is not None:
            self.task_info["vln_spawn_turn"].update(
                source="shared_start", group_turn_deg=float(group_turn["turn_deg"]))
        self.task_info.update(
            vln_sampling_discard_episode=False,
            vln_route_target_prim_path=self._target_prim_path,
            target_assignment_nav_route_reused=False,
            initial_nav_goal_xy=self._validated_nav_goal_xy,
            initial_nav_path_xy=self._validated_nav_path_xy,
            initial_nav_path_num_waypoints=(
                len(self._validated_nav_path_xy)
                if self._validated_nav_path_xy is not None
                else None
            ),
            initial_nav_path_valid=bool(self.task_info.get("vln_route_valid")),
            initial_nav_path_validation_failed=self._initial_nav_validation_failed,
            initial_nav_path_validation_failure_reason=self._initial_nav_validation_failure_reason,
        )
        self._refresh_episode_annotations()
        self._append_episode_init_metric()

    def _recovery_annotation(self) -> dict[str, Any]:
        annotation = super()._recovery_annotation()
        planner_config = getattr(getattr(self, "agent", None), "config", None)
        refinement_enabled = float(getattr(planner_config, "grasp_forward_refinement_max_m", 0.0)) > 0.0
        version = "v1.4.1" if refinement_enabled else "v1.4"
        if getattr(getattr(self, "config", None), "grasp_depth_strategy", "legacy") == "unified":
            version = "v1.4-depth-candidate-v1"
            if getattr(self.config, "grasp_depth_execution_enabled", True):
                version = "v1.4-depth-execution-v1"
        release7 = shared_pick_release(getattr(self, "config", None))
        if release7:
            version = "v1.4.8" if self.multi_target_assignment_enabled else "v1.4.7"
            if self.multi_target_assignment_enabled and not self.config.vln_require_min_path_length:
                version = "v1.4.9"
        if self.config.vln_release_version is not None:
            version = self.config.vln_release_version
        annotation.update(
            dataset_version=version,
            task_version=f"vln_pick_{version}",
            task_behavior_version=f"vln_pick_{version}",
            pick_scene_version=("pick_v0.6.8" if self.multi_target_assignment_enabled
                                else "pick_v0.6.7" if release7 else "pick_v0.6"),
        )
        return annotation

    def _vln_instruction_initial_yaw(self) -> float | None:
        # B keeps A's physical heading; its new route may start with a turn.
        return self.task_info.get("robot_yaw")

    def _vln_instruction_descriptions(self) -> tuple[str, str]:
        annotation = self.task_info["instruction_annotation"]
        return annotation["instruction_class_name"], annotation["platform_name"]

    def _refresh_episode_annotations(self) -> None:
        super()._refresh_episode_annotations()
        initial = getattr(self, "_v14_initial_annotation", None)
        if initial is not None and not self._v14_restoring_assignment:
            # VLN may refine its handoff after the objects have settled. That
            # updates routes and measured grasp targets, not the identity of
            # the original A/B layout or its recorded initial object poses.
            for key in (
                "layout_id",
                "episode_layout",
                "objects",
                "platforms",
                "instruction_annotation",
            ):
                self.task_info[key] = deepcopy(initial[key])
            self._episode_layout = deepcopy(initial["episode_layout"])
        self.task_info.update(self._recovery_annotation())

    def _append_episode_init_metric(self) -> None:
        if self._v14_restoring_assignment:
            return
        cleanup = getattr(self, "_scene_cleanup_runtime", None)
        if cleanup is not None:
            self.task_info["scene_cleanup"] = cleanup.metadata()
        self._ensure_clean_target_assignment_metadata()
        initial = getattr(self, "_v14_initial_annotation", None)
        if self._episode_variant == "recovery" and initial is not None:
            # Parent linkage refers to the published clean instruction. Online
            # handoff refinements can have changed the live navigation text.
            self.task_info["language_instruction"] = initial["language_instruction"]
            self.task_info["pick_instruction"] = initial["pick_instruction"]
        super()._append_episode_init_metric()

    def append_metric_line(self, payload: dict[str, Any]) -> None:
        data = payload
        if data.get("event") == "episode_init":
            data = {
                **data,
                **{
                    key: value
                    for key, value in self.task_info.items()
                    if key.startswith(
                        ("target_assignment_", "target_candidate_", "target_ease_")
                    )
                    or key
                    in {
                        "scene_cleanup",
                        "platforms",
                        "episode_layout",
                        "instruction_annotation",
                        "counterfactual_target_object_id",
                        "paired_target_episode_id",
                        "target_is_easiest_object",
                        "robot_spawn_xy",
                        "robot_yaw",
                        "target_prim_path",
                        "vln_route_target_prim_path",
                        "vln_dynamic_platform_obstacle_count",
                        "vln_route_valid",
                    }
                },
            }
            if self._episode_variant == "clean":
                self._v14_initial_annotation = deepcopy(
                    {
                        key: data.get(key)
                        for key in (
                            "layout_id",
                            "episode_layout",
                            "objects",
                            "platforms",
                            "instruction_annotation",
                            "language_instruction",
                            "pick_instruction",
                        )
                    }
                )
        super().append_metric_line(data)
