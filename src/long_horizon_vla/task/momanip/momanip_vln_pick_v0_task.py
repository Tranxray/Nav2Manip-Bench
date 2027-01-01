from __future__ import annotations

from long_horizon_vla.task.momanip.reset_pose import COMPACT_ARM_JOINT_TARGETS
from long_horizon_vla.task.momanip.pick_release import pick_behavior_version, shared_pick_release
from long_horizon_vla.task.momanip.round_grasp import COVERAGE_KEY

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from long_horizon_vla.task.momanip.base_pick_task import (
    _CHASSIS_Z,
    _PLACEMENT_FLOOR,
    _yaw_to_quat_xyzw,
)
from long_horizon_vla.task.momanip.momanip_pick_v0_5_task import (
    PICK_V0_5_BEHAVIOR_VERSION,
    MomanipPickV0_5Task,
    MomanipPickV0_5TaskConfig,
)
from long_horizon_vla.task.momanip.traversability_grid import (
    MujocoTraversabilityGrid,
)
from long_horizon_vla.task.momanip.vln_route import (
    combined_vln_pick_instruction,
    concatenate_paths,
    polyline_length,
    route_motion_segments,
    template_step_instructions,
    wrap_angle,
)


@dataclass
class MomanipVLNPickV0TaskConfig(MomanipPickV0_5TaskConfig):
    """Long-range VLN followed by the shared Pick v0.5.7.1 contract."""

    grasp_access_aligned_cylinder_side_enabled: bool = False
    expected_pick_behavior_version: str = "pick_v0.5.7.1"

    # Opt-in experiment: nearby suffixes share the selected global prefix.
    # Default collection keeps the original single-stand contract.
    vln_pick_neighbor_fallback_enabled: bool = False
    vln_pick_neighbor_max_candidates: int = 3
    vln_pick_neighbor_radius_m: float = 0.25
    vln_pick_neighbor_yaw_delta_deg: float = 30.0
    vln_pick_neighbor_extra_path_m: float = 0.20
    # shared_prefix ranks the original stand together with handoff-side goals;
    # it bounds access by the common seam rather than the original stand.
    vln_pick_neighbor_selection_mode: str = "primary_neighborhood"

    # A valid 20 m SE(2) fallback route can require over 3,100 pure-pursuit
    # control ticks before the roughly 300-step manipulation suffix starts.
    # Keep the full-task horizon consistent with the validated navigation
    # controller instead of truncating a safe route before grasp execution.
    max_steps: int = 4000

    scene_id: str = "momanip_vln_pick_v0_scene"
    # Far spawning in PickV0 only constrains Euclidean distance.  This task owns
    # route-aware spawning, so the inherited switch must stay disabled.
    far_spawn_enabled: bool = False
    # Current VLN+pick collection scope contains platform objects only. The
    # inherited PickV0 sampler can still emit its emergency floor fallback
    # after exhausting platform placements; reject that sample instead of
    # mixing a separate floor-pick navigation distribution into successful data.
    vln_platform_only: bool = True
    # Converted indoor scenes often have no open disk large enough for an
    # entire movable platform plus operational clearance.  The inherited 30%
    # open-placement branch then degenerates to an offstage fallback.  VLN
    # collection uses platform objects only, so sample the already-supported
    # wall placement family every time; wall segment, pose, asset and access
    # direction remain randomized.
    platform_wall_spawn_prob: float = 1.0
    # Navigation begins with the same compact binary gripper state on both
    # hands.  The right gripper opens only when the final arm-lift overlap starts.
    init_gripper_width: float = 0.0

    # Keep global VLN in control until it reaches the manipulation boundary,
    # then hand directly to the short PickV0 base/arm-overlap stage.  The scan
    # advances in 5 cm increments and selects the first valid point at or below
    # the 0.50 m maximum.
    # Remaining planar distance to the PickV0 guide stand at hand-off.  This
    # must not be measured to the object center: the legal grasp stand itself
    # is commonly 0.6--0.8 m from the object, so a 0.5 m object-center limit
    # would force VLN to overshoot and local navigation to reverse.
    vln_transition_target_distance_min: float = 0.0
    vln_transition_target_distance_max: float = 0.5
    vln_transition_scan_step_m: float = 0.05
    # Front head RGB horizontal FOV is about 105 degrees. Keep a margin so the
    # target is not merely grazing the image edge at the hand-off.
    vln_transition_heading_half_angle_deg: float = 45.0
    # A collision-free, visible hand-off may be reached with the chassis
    # tangent outside the camera-facing cone.  Keep the XY route unchanged and
    # let the VLN stage make at most one shortest-direction in-place alignment
    # before handing control to local BaseNav.  Already-aligned arrivals keep
    # the existing rolling hand-off without any inserted turn.
    vln_transition_in_place_alignment_enabled: bool = True
    vln_transition_in_place_alignment_max_turn_deg: float = 90.0
    # Euclidean distance alone must not force every start into the same remote
    # corridor.  This wider annulus lets repeated episodes cover different
    # rooms/branches while accepting every start at least 3 m from the target.
    vln_start_target_distance_min: float = 3.0
    vln_start_target_distance_max: float = 20.0
    # All distant starts use the configured annulus.  The former "reliable"
    # branch silently raised the lower bound to 6 m for 40% of samples and
    # emptied otherwise-valid connected components in smaller rooms.
    vln_start_broad_distance_sampling_fraction: float = 1.0
    vln_start_reliable_distance_min_m: float = 3.0
    # Require a genuine long-range navigation prefix.  Euclidean separation is
    # still checked independently; this threshold applies to the planned route
    # up to the final VLN-to-PickV0 hand-off. Object-distance releases disable
    # only this lower bound; the maximum route length remains enforced.
    vln_require_min_path_length: bool = True
    vln_min_path_length_m: float = 3.0
    vln_max_path_length_m: float = 20.0
    vln_candidate_samples: int = 96
    vln_candidate_spacing_m: float = 1.0
    # Reserve part of the start pool for wide-open cells, while still sampling
    # hard-clearance-valid cells in narrower rooms/corridors.  Previously the
    # hard-clearance pool was used only when *no* preferred-clearance cell
    # existed, which concentrated starts in one open area of indoor scenes.
    vln_start_preferred_clearance_fraction: float = 0.5
    # Randomize uniformly over coarse target-relative regions rather than over
    # raw free cells.  Otherwise a large easy corridor dominates the start
    # distribution simply because it contains more raster cells.
    vln_start_stratified_sampling_enabled: bool = True
    # Use a mixture rather than forcing equal-region sampling every episode.
    # The remaining probability preserves free-space-proportional sampling and
    # therefore the original high-throughput easy-route distribution.
    vln_start_stratified_sampling_fraction: float = 0.6
    vln_start_angular_bins: int = 8
    vln_start_radial_bin_m: float = 2.0
    # Validation-only override used to replay a rejected route from an exact
    # start center. Production collection leaves this unset.
    vln_debug_forced_start_xy: tuple[float, float] | None = None
    # A PickV0 episode only needs one locally feasible stand, whereas VLN needs
    # to compare several graspable stands and choose the one reached by the
    # cleanest long-range approach.  Keep this budget deliberately small: each
    # candidate requires an A* query and full rectangle projection check.
    vln_pick_goal_candidates: int = 12
    vln_pick_goal_min_accepted: int = 6
    vln_goal_detour_weight: float = 1.0
    vln_goal_turn_weight: float = 0.35
    vln_goal_terminal_turn_weight: float = 0.75
    # Prefer a stand whose route is already facing the target when the robot
    # enters the local manipulation neighbourhood.  This is intentionally
    # measured from the route's incoming tangent, not from the sampled stand's
    # nominal final yaw (which faces the target by construction).
    vln_goal_arrival_front_lookback_m: float = 0.60
    vln_goal_arrival_front_weight: float = 8.0
    # Deprecated recovery-only fields. Historical collection manifests may
    # still contain these names; they are intentionally never read and cannot
    # re-enable a forced terminal straight segment.
    vln_goal_aligned_approach_distance_m: float = 0.0
    vln_goal_aligned_approach_min_distance_m: float = 0.0
    vln_goal_aligned_approach_start_margin_m: float = 0.0
    vln_goal_clearance_weight: float = 0.25
    vln_goal_grasp_distance_preferred_m: float = 0.84
    vln_shared_pick_distance_preference_enabled: bool = False
    vln_handoff_target_bearing_enabled: bool = False
    vln_pick_candidate_pool_enabled: bool = False
    vln_goal_grasp_distance_weight: float = 4.0
    # Kept for old config compatibility. Goal selection is now deterministic:
    # candidates are ordered by route score and the manipulation planner checks
    # their actual pure-pursuit traces one by one.
    vln_goal_sampling_score_margin: float = 6.0
    vln_goal_sampling_temperature: float = 3.0
    vln_route_attempts: int = 24
    # Endpoint/component rejection is cheap and often specific to the current
    # platform pose.  After a few consecutive pre-query rejects, let the app
    # discard this reset and resample the platform instead of spending all 24
    # expensive route-attempt slots on one fixed placement.
    vln_cheap_resample_attempts_per_reset: int = 1
    # Stratified sampling intentionally probes more than the easiest region.
    # Leave enough time to fall through a few difficult-but-valid starts before
    # declaring route sampling failure.
    vln_plan_timeout_s: float = 75.0
    # A geometrically valid distant prefix is not sufficient: the measured
    # transition must also have at least one reachable manipulation stand.
    # Local execution uses PickV0 waypoint knots. Rectangle/SE(2) geometry is
    # conditioned here; executable knots and full-robot safety are evaluated
    # by the online PickV0 planner from the measured hand-off pose.
    vln_pick_approach_precheck_enabled: bool = True
    vln_pick_approach_precheck_min_alternatives: int = 1
    vln_pick_stow_precheck_enabled: bool = False
    # Opt-in experiment: permit <=10cm extra travel on a monotonic fixed
    # suffix, with a 1.35 ratio cap. Collision and execution checks still apply.
    vln_fixed_suffix_short_detour_tolerance_enabled: bool = False
    vln_transition_guide_candidates: int = 6
    # Reject an active platform pose before object sampling when none of its
    # collision-free stand sides shares a component with genuine distant VLN
    # starts. Retrying here changes platform/pose while it is still cheap and
    # prevents dozens of doomed object/start samples in the same episode.
    vln_platform_route_precheck_attempts: int = 24
    # Zero preserves the historical attempt-only budget for older releases.
    vln_platform_route_precheck_timeout_s: float = 0.0
    vln_platform_route_precheck_min_stand_directions: int = 2
    vln_grid_resolution: float = 0.20
    vln_grid_padding: float = 10.0
    vln_max_expansions: int = 50000
    vln_edge_step: float = 0.05
    vln_shortcut_max_dist: float = 3.0
    # AstraNavSim-style two-level clearance: the route is legal at the hard
    # footprint threshold, but A* and shortcutting prefer this absolute
    # center-to-obstacle clearance.
    vln_clearance_cost_weight: float = 2.0
    vln_preferred_clearance_m: float = 0.55
    vln_heuristic_weight: float = 1.05
    # The orientation lattice is a feasibility fallback rather than an
    # optimal-path benchmark. A stronger weighted-A* heuristic prevents large
    # open rooms from multiplying the search by all heading states.
    vln_se2_heuristic_weight: float = 2.0
    # Galbot may use its omni chassis for a local alignment correction, but a
    # heading phase must not turn into sustained lateral or diagonal travel.
    vln_se2_max_omni_adjust_distance_m: float = 0.10
    vln_hard_clearance_m: float = 0.30
    vln_route_footprint_radius_m: float = 0.30
    vln_traversability_grid_resolution_m: float = 0.05
    vln_traversability_collision_z_min_m: float = 0.05
    vln_traversability_collision_z_max_m: float = 1.65
    vln_traversability_obstacle_clearance_m: float = 0.0
    # Experimental: align A* platform cells with the analytic projection check.
    vln_exact_dynamic_clearance_enabled: bool = False
    # ``rectangle`` is the conservative Galbot envelope check. ``astra_circle``
    # reproduces AstraNavSim's circular center-clearance execution contract and
    # is useful for measuring the remaining sim-to-map mismatch in MuJoCo.
    vln_projection_mode: str = "rectangle"
    # Global-navigation-only escape hatch.  The distant VLN prefix is accepted
    # under Astra's circular A* contract and executed with robot contacts
    # disabled.  The transition-to-pick route, stand poses, and manipulation
    # remain subject to the normal rectangular/full-robot collision checks.
    vln_ghost_global_navigation: bool = False
    # The old strict turn/forward executor needed rectilinear diagonal repair.
    # Astra's differential pure-pursuit consumes the original 8-neighbour
    # centerline; repairing it creates wall-hugging right-angle zigzags.
    vln_diagonal_repair_enabled: bool = False
    # Multi-scene diversity validation showed that the circular route alone
    # rejects many otherwise executable narrow-passage episodes: 14 of its 24
    # successful trajectories used this rectangle fallback. Keep the validated
    # planner in the full task as well as navigation-only validation.
    vln_se2_fallback_enabled: bool = True
    # Measured from the settled navigation pose's chassis + leg collision
    # spheres.  In particular, the folded leg reaches about 0.368 m behind the
    # base frame; using the chassis-only 0.313 m bound caused real leg_link2
    # contacts in narrow turns.
    no_far_spawn_wall_route_envelope_front: float = 0.34
    no_far_spawn_wall_route_envelope_back: float = 0.37
    no_far_spawn_wall_route_envelope_half_width: float = 0.32
    no_far_spawn_wall_route_envelope_step: float = 0.08
    # Converter format v2 opens the invisible freemap collision boundary by
    # this amount to adapt Astra's 0.30 m robot to Galbot's 0.624 m base.
    vln_freemap_collision_boundary_inset_m: float = 0.04
    vln_visibility_observer_height_m: float = 1.25
    vln_visibility_target_height_offset_m: float = 0.10
    # Visibility at the sampled start is a dataset-difficulty preference, not
    # a navigation feasibility condition.  Do not reject an otherwise-valid
    # connected start merely because the target happens to be visible.
    vln_require_start_target_hidden: bool = False
    vln_instruction_min_forward_m: float = 0.6
    vln_instruction_turn_threshold_deg: float = 25.0
    # Spawn-turn data: the robot spawns rotated away from
    # the route heading and the expert first turns in place back to it; the
    # rest of the episode is the unchanged pipeline. Each reset draws one
    # signed turn from these choices; a 180 deg choice draws its direction.
    # The robot turns by the drawn angle (positive: left/CCW) to reach the
    # route heading, so spawn yaw = route yaw - turn.
    vln_spawn_turn_enabled: bool = False
    vln_spawn_turn_choices_deg: tuple[float, ...] = (90.0, -90.0, 180.0)
    # Share of resets that spawn rotated.
    # The others spawn at the route heading like normal data. 1.0 (default)
    # turns every reset and draws nothing extra, so older batches replay.
    vln_spawn_turn_probability: float = 1.0
    vln_spawn_turn_collision_step_deg: float = 5.0


class MomanipVLNPickV0Task(MomanipPickV0_5Task):
    """Route-grounded navigation followed by shared Pick v0.5.7.1.

    The task jointly selects a graspable base goal and a clearance-aware route
    from a distant, connected start.  The transition is the first point within
    the configured remaining distance to the PickV0 guide stand that also has
    line of sight to, and faces, the object.  Splitting one route avoids an
    independently sampled hand-off and path backtracking.
    """

    name = "momanip_vln_pick_v0"
    # Keep the compact VLN left-arm pose and mirror it onto the right arm.
    # These joint axes use opposite signs across the robot's sagittal plane;
    # the legacy MJCF FK regression checks both TCP position and orientation.
    # Shared Pick still starts stow from measured joints and owns its v0571
    # return target, independently of this clean initial/navigation pose.
    _INIT_JOINT_POSITIONS = {
        **MomanipPickV0_5Task._INIT_JOINT_POSITIONS,
        **COMPACT_ARM_JOINT_TARGETS,
    }

    def __init__(
        self,
        config: MomanipVLNPickV0TaskConfig | None = None,
        *,
        agent: Any = None,
    ) -> None:
        resolved = config or MomanipVLNPickV0TaskConfig()
        loaded_pick_version = pick_behavior_version(resolved, PICK_V0_5_BEHAVIOR_VERSION)
        if resolved.expected_pick_behavior_version != loaded_pick_version:
            raise ValueError(
                "VLN-Pick baseline mismatch: expected "
                f"{resolved.expected_pick_behavior_version}, loaded "
                f"{loaded_pick_version}"
            )
        if bool(resolved.far_spawn_enabled):
            raise ValueError(
                "MomanipVLNPickV0Task owns route-aware spawning; "
                "far_spawn_enabled must be False."
            )
        super().__init__(resolved, agent=agent)
        self.config: MomanipVLNPickV0TaskConfig
        # Task metadata stores JSON-safe paths for replay. The runtime config
        # keeps navmesh and obstacle paths as Path objects.
        def _metadata_json_paths(value: Any) -> Any:
            if isinstance(value, Path):
                return value.as_posix()
            if isinstance(value, dict):
                return {
                    key: _metadata_json_paths(item) for key, item in value.items()
                }
            if isinstance(value, list):
                return [_metadata_json_paths(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_metadata_json_paths(item) for item in value)
            return value

        self.metadata = _metadata_json_paths(self.metadata)
        self._vln_route_xy: list[list[float]] | None = None
        self._vln_transition_xy: list[float] | None = None
        self._vln_pick_route_xy: list[list[float]] | None = None
        self._vln_prevalidated_pick_approach_candidates: list[
            dict[str, Any]
        ] = []
        self._vln_prevalidated_pick_approach_alternatives: list[
            dict[str, Any]
        ] = []
        self._vln_traversability: MujocoTraversabilityGrid | None = None
        self._vln_traversability_source_mjcf: str | None = None

    def _vln_navigation_source_mjcf(self, scene_config_path):
        # Scene cleanup changes the live scene without rewriting the original
        # scene-config file. Rebuild the navigation grid for that same variant.
        cleanup = getattr(self, "_scene_cleanup_runtime", None)
        if getattr(self.config, "scene_cleanup_enabled", False) and cleanup is not None:
            return Path(cleanup.metadata()["mjcf"])
        return MujocoTraversabilityGrid.source_mjcf_from_scene_config(scene_config_path)

    def _before_bind_surfaces(self, env: Any, simulator: Any) -> None:
        platform_sampling_started = time.monotonic()
        super()._before_bind_surfaces(env, simulator)
        self._bind_vln_traversability(env)
        self._precheck_vln_platform_routes(
            env, simulator, platform_sampling_started=platform_sampling_started
        )

    def _bind_vln_traversability(self, env: Any) -> None:
        scene_config_path = getattr(env, "scene_config_path", None)
        if scene_config_path is None:
            raise RuntimeError("VLN traversability requires env.scene_config_path")
        source_mjcf = self._vln_navigation_source_mjcf(scene_config_path)
        source_key = source_mjcf.resolve().as_posix()
        if (
            self._vln_traversability is None
            or self._vln_traversability_source_mjcf != source_key
        ):
            # The previous scene's grid is no longer valid. Drop its native
            # model before compiling the replacement to avoid overlapping two
            # large navigation models, including when construction fails.
            self._vln_traversability = None
            self._vln_traversability_source_mjcf = None
            self._vln_traversability = MujocoTraversabilityGrid(
                source_mjcf=source_mjcf,
                resolution=float(
                    self.config.vln_traversability_grid_resolution_m
                ),
                collision_z_min=float(
                    self.config.vln_traversability_collision_z_min_m
                ),
                collision_z_max=float(
                    self.config.vln_traversability_collision_z_max_m
                ),
            )
            self._vln_traversability_source_mjcf = source_key
        self._vln_traversability.exact_dynamic_clearance = bool(
            self.config.vln_exact_dynamic_clearance_enabled
        )
        self.task_info.update(vln_traversability_source_mjcf=source_key)

    def _ensure_vln_traversability(self, env: Any) -> None:
        """Initialize collision queries without sampling a new layout."""
        self._bind_vln_traversability(env)

    def restore_dataset_navigation_context(self, env: Any) -> None:
        """Rebuild collision queries for a restored snapshot."""
        self._ensure_vln_traversability(env)
        self._set_vln_active_platform_obstacle()

    def _precheck_vln_platform_routes(
        self, env: Any, simulator: Any, *, platform_sampling_started: float
    ) -> None:
        source_key = self._vln_traversability_source_mjcf
        platform_precheck: list[dict[str, Any]] = []
        attempts = max(1, int(self.config.vln_platform_route_precheck_attempts))
        for attempt in range(attempts):
            self._set_vln_active_platform_obstacle()
            valid, metrics = self._vln_active_platform_route_support()
            platform_precheck.append(
                {
                    "attempt": int(attempt),
                    "platform": (
                        str(self._active_platform_spec.prim_path)
                        if self._active_platform_spec is not None
                        else None
                    ),
                    "spawn_mode": str(self._active_platform_spawn_mode),
                    "valid": bool(valid),
                    **metrics,
                }
            )
            timeout = float(self.config.vln_platform_route_precheck_timeout_s)
            elapsed = time.monotonic() - platform_sampling_started
            if valid or attempt + 1 >= attempts or (timeout > 0 and elapsed >= timeout):
                break
            # Re-select/re-place a platform while no object has been committed.
            # Every retry still samples uniformly from the configured split;
            # only route-infeasible placements are conditioned out.
            super()._before_bind_surfaces(env, simulator)
        self.task_info["vln_platform_route_precheck_budget"] = {
            "attempts": len(platform_precheck), "attempt_limit": attempts,
            "timeout_s": float(self.config.vln_platform_route_precheck_timeout_s),
            "elapsed_s": time.monotonic() - platform_sampling_started,
            "note": "Deadline checked between complete placement checks",
        }
        self.task_info["vln_platform_route_precheck"] = platform_precheck
        self.task_info["vln_platform_route_precheck_valid"] = bool(
            platform_precheck and platform_precheck[-1]["valid"]
        )
        self.task_info.update(
            {
                "vln_traversability_backend": (
                    "astra_freemap_grid"
                    if self._vln_traversability.navigation_source
                    == "astra_freemap"
                    else "mujoco_exact_mesh_grid"
                ),
                "vln_traversability_navigation_source": (
                    self._vln_traversability.navigation_source
                ),
                "vln_traversability_mujoco_collision_source": (
                    self._vln_traversability.mujoco_navigation_collision_source
                ),
                "vln_traversability_source_freemap": (
                    self._vln_traversability.source_freemap_path.as_posix()
                    if self._vln_traversability.source_freemap_path is not None
                    else None
                ),
                "vln_traversability_source_mjcf": self._vln_traversability_source_mjcf,
                "vln_traversability_grid_resolution_m": float(
                    self._vln_traversability.resolution
                ),
                "vln_traversability_collision_z_band_m": [
                    float(self.config.vln_traversability_collision_z_min_m),
                    float(self.config.vln_traversability_collision_z_max_m),
                ],
            }
        )

    def _set_vln_active_platform_obstacle(self) -> None:
        backend = self._require_vln_traversability()
        dynamic_obb = None
        if self._active_platform_obb is not None:
            center, axes, half_extents = self._active_platform_obb
            dynamic_obb = (
                center,
                axes,
                np.asarray(half_extents, dtype=float)
                + float(self.config.platform_nav_obstacle_padding),
            )
        backend.set_dynamic_obb(dynamic_obb)

    def _vln_active_platform_route_support(
        self,
    ) -> tuple[bool, dict[str, Any]]:
        """Cheap platform-pose gate for local stands plus distant starts."""
        if self._active_platform_obb is None:
            return False, {"reason": "missing_platform_obb"}
        backend = self._require_vln_traversability()
        center, axes, half_extents = self._active_platform_obb
        center = np.asarray(center, dtype=float)[:2]
        axes = np.asarray(axes, dtype=float)
        half_extents = np.asarray(half_extents, dtype=float)[:2]
        stand_distance = float(self.config.vln_goal_grasp_distance_preferred_m)
        anchors: list[np.ndarray] = []
        direction_indices: list[int] = []
        for direction_index, angle in enumerate(
            np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        ):
            direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=float)
            platform_radius = float(
                abs(np.dot(direction, axes[:, 0])) * half_extents[0]
                + abs(np.dot(direction, axes[:, 1])) * half_extents[1]
            )
            stand_xy = center + direction * (platform_radius + stand_distance)
            yaw = float(np.arctan2(center[1] - stand_xy[1], center[0] - stand_xy[0]))
            if self._vln_actual_pose_projection_valid(stand_xy, yaw):
                anchors.append(stand_xy)
                direction_indices.append(int(direction_index))
        min_directions = max(
            1,
            int(self.config.vln_platform_route_precheck_min_stand_directions),
        )
        if len(anchors) < min_directions:
            return False, {
                "reason": "insufficient_collision_free_stand_directions",
                "stand_direction_count": int(len(anchors)),
                "stand_direction_indices": direction_indices,
            }
        radius = max(
            float(self.config.vln_hard_clearance_m),
            float(self.config.vln_route_footprint_radius_m),
            float(self.config.furniture_footprint_radius),
        )
        component_ids, component_metrics = backend.component_ids_at_points(
            anchors,
            footprint_radius=radius,
            obstacle_clearance=float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
        )
        if not component_ids:
            return False, {
                "reason": "stand_components_missing",
                "stand_direction_count": int(len(anchors)),
                "component_metrics": component_metrics,
            }
        platform_aabb_max = self.task_info.get("active_platform_aabb_max")
        target_view_z = None
        if platform_aabb_max is not None:
            try:
                target_view_z = float(
                    np.asarray(platform_aabb_max, dtype=float)[2]
                ) + float(self.config.vln_visibility_target_height_offset_m)
            except (TypeError, ValueError, IndexError):
                target_view_z = None

        # Do not union disconnected components here. A previous version could
        # accept a platform because a stand in component A and a distant start
        # in component B existed, even though the actual object access stands
        # were all in A. Require the complete stand/start pair per component.
        anchor_components = list(component_metrics.get("anchor_components", []))
        component_details: dict[str, dict[str, Any]] = {}
        viable_components: set[int] = set()
        total_distant = 0
        total_hidden_distant = 0
        for component_id in sorted(int(value) for value in component_ids):
            stand_indices = [
                int(direction_indices[index])
                for index, value in enumerate(anchor_components)
                if value is not None
                and int(value) == int(component_id)
                and index < len(direction_indices)
            ]
            distant = backend.sample_positions(
                self._rng,
                count=8,
                footprint_radius=radius,
                obstacle_clearance=float(
                    self.config.vln_traversability_obstacle_clearance_m
                ),
                target_xy=center,
                distance_min=float(self.config.vln_start_target_distance_min),
                distance_max=float(self.config.vln_start_target_distance_max),
                spacing=max(float(self.config.vln_candidate_spacing_m), 1.0),
                preferred_clearance=None,
                allowed_component_ids={int(component_id)},
            )
            hidden_distant = list(distant)
            if bool(self.config.vln_require_start_target_hidden) and distant:
                hidden_distant = []
                for point in distant:
                    visible, _ = self._vln_target_visible(
                        np.asarray(point, dtype=float)[:2],
                        center,
                        target_view_z=target_view_z,
                    )
                    if not visible:
                        hidden_distant.append(point)
            total_distant += len(distant)
            total_hidden_distant += len(hidden_distant)
            if hidden_distant and len(stand_indices) >= min_directions:
                viable_components.add(int(component_id))
            component_details[str(component_id)] = {
                "stand_direction_count": int(len(stand_indices)),
                "stand_direction_indices": stand_indices,
                "distant_candidate_count": int(len(distant)),
                "hidden_distant_candidate_count": int(len(hidden_distant)),
            }
        viable_direction_indices = [
            int(direction_indices[index])
            for index, value in enumerate(anchor_components)
            if value is not None
            and int(value) in viable_components
            and index < len(direction_indices)
        ]
        valid = bool(viable_components)
        if total_distant <= 0:
            reason = "no_distant_start_in_stand_component"
        elif total_hidden_distant <= 0:
            reason = "no_hidden_distant_start_in_stand_component"
        elif not viable_components:
            reason = "insufficient_distant_connected_stand_directions"
        else:
            reason = None
        return valid, {
            "reason": reason,
            "stand_direction_count": int(len(anchors)),
            "stand_direction_indices": direction_indices,
            "component_ids": sorted(int(value) for value in component_ids),
            "component_details": component_details,
            "viable_component_ids": sorted(viable_components),
            "viable_stand_direction_indices": viable_direction_indices,
            "distant_candidate_count": int(total_distant),
            "hidden_distant_candidate_count": int(total_hidden_distant),
        }

    def reset(
        self,
        env: Any,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: Any | None = None,
    ) -> None:
        self._vln_route_xy = None
        self._vln_transition_xy = None
        self._vln_pick_route_xy = None
        self._vln_prevalidated_pick_approach_candidates = []
        self._vln_prevalidated_pick_approach_alternatives = []
        self._vln_pick_goal_route_alternatives = []
        self._vln_pick_neighbor_alternatives = []
        self._vln_reset_precheck_env = env
        try:
            super().reset(env, episode_id=episode_id, seed=seed, snapshot=snapshot)
        finally:
            self._vln_reset_precheck_env = None

    def _recovery_annotation(self) -> dict[str, Any]:
        annotation = super()._recovery_annotation()
        recovery = annotation["episode_variant"] == "recovery"
        annotation.update(
            dataset_version="v1.3.2",
            task_version="vln_pick_v1.3.2",
            task_behavior_version="vln_pick_v1.3.2",
            pick_behavior_version=PICK_V0_5_BEHAVIOR_VERSION,
            execution_scope="pick_recovery" if recovery else "vln_pick",
            vln_long_range_criterion=("object_distance_and_route_prefix"
                                     if self.config.vln_require_min_path_length
                                     else "object_distance"),
            vln_start_target_distance_min_m=float(self.config.vln_start_target_distance_min),
            vln_start_target_distance_max_m=float(self.config.vln_start_target_distance_max),
            local_navigation_behavior=(
                "pick_v0.5.7.1_recovery" if recovery else "v125_fixed_suffix_v0571_pick"
            ),
        )
        if shared_pick_release(getattr(self, "config", None)):
            annotation.update(dataset_version="v1.3.7", task_version="vln_pick_v1.3.7",
                              task_behavior_version="vln_pick_v1.3.7", pick_behavior_version="pick_v0.5.7",
                              local_navigation_behavior="pick_v0.5.7_recovery" if recovery else "v125_fixed_suffix_v057_pick")
        if not recovery and getattr(
            getattr(getattr(self, "agent", None), "config", None),
            "vln_shared_pick_stand_selection_enabled", False,
        ):
            annotation["local_navigation_behavior"] = "shared_pick_monotonic_connector"
        return annotation

    def refresh_pick_target_at_handoff(
        self, snapshot: Any, info: dict[str, Any]
    ) -> None:
        """Freeze the local Pick target from the measured post-VLN scene.

        Standalone Pick freezes its grasp after object settling. VLN can then
        run for tens of seconds; a movable support can settle/slide further.
        Reusing that pre-navigation world-space target grasps empty space.
        Keep the same object and use the shared grasp selector from the actual
        hand-off pose, once, before any manipulation commands are constructed.
        """
        if snapshot is None:
            raise ValueError("VLN-to-Pick handoff requires a physics snapshot")
        previous = np.asarray(self.task_info["target_pos"], dtype=float).copy()
        self._update_grasp_target(snapshot, info, force_reselect=True)
        current = np.asarray(self.task_info["target_pos"], dtype=float)
        self.task_info["vln_pick_target_refresh"] = {
            "source": "measured_handoff_snapshot",
            "previous_target_pos": previous.tolist(),
            "target_pos": current.tolist(),
            "target_shift_m": float(np.linalg.norm(current - previous)),
        }
        # A handoff reselect can replace a round grasp with a regular grasp.
        # Remove its withdrawn yaw request from the planner input as well.
        if COVERAGE_KEY not in self.task_info:
            info.pop(COVERAGE_KEY, None)
        info.update(self.task_info)

    def _sample_robot_and_target_for_active_platform(
        self, *, deadline: float | None = None,
    ) -> tuple[np.ndarray, float, list[float], str]:
        """Recover a platform sample after either form of floor fallback.

        Use the same support and stand checks as normal platform access. A
        generic free locomotion pose does not establish a usable grasp stand.
        The caller can retry the layout or clear furniture when no stand fits.
        """
        try:
            sample = super()._sample_robot_and_target_for_active_platform(
                deadline=deadline
            )
        except RuntimeError as exc:
            if "Failed to sample a robot spawn position" not in str(exc):
                raise
            fallback_reason = str(exc)
        else:
            if sample[3] != "floor" or not bool(self.config.vln_platform_only):
                return sample
            fallback_reason = "furniture_sampler_returned_floor"

        diagnostic = {
            "reason": fallback_reason, "support_attempts": 0,
            "valid_stands": 0, "recovered": False,
        }
        self.task_info["vln_platform_sample_recovery"] = diagnostic
        spec = self._active_platform_spec
        if spec is None or self._active_platform_spawn_mode == "offstage_fallback":
            diagnostic["failure"] = "no_active_platform_in_scene"
            raise RuntimeError("platform_access_sampling_failed:no_active_platform_in_scene")
        placement_mode = str(spec.prim_path)
        # Bound both time and support proposals. Do not spend an unbounded
        # access search inside each of the outer layout retries.
        recovery_deadline = time.monotonic() + 2.0
        deadline = min(deadline, recovery_deadline) if deadline is not None else recovery_deadline
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            diagnostic["support_attempts"] += 1
            support = self._furniture_sampler.sample_surface_position(
                self._rng, placement_mode,
                margin=float(self.config.furniture_surface_margin),
            )
            # Apply support corrections before checking the stand. Otherwise
            # the stand would be validated against a different target point.
            sample = (np.zeros(7), 0.0, list(support), placement_mode)
            sample = self._bias_wall_target_support_toward_access(sample)
            sample = self._clamp_target_support_to_active_platform_rect(
                sample, context="vln_platform_recovery",
            )
            support = sample[2]
            candidates = [dict(item) for item in self._target_access_stand_candidates(
                np.asarray(support[:2], dtype=float), robot_xy=None,
                placement_mode=placement_mode, deadline=deadline,
            ) if item.get("workspace_ok", False) and item.get("collision_free", False)]
            diagnostic["valid_stands"] = len(candidates)
            if not candidates:
                continue
            selected = candidates[int(self._rng.integers(len(candidates)))]
            xy = np.asarray(selected["stand_xy"], dtype=float)[:2]
            yaw = float(selected["robot_yaw"])
            pose = np.asarray([*xy, _CHASSIS_Z, *_yaw_to_quat_xyzw(yaw)])
            diagnostic["recovered"] = True
            diagnostic["stand_xy"] = xy.tolist()
            diagnostic["support"] = [float(x) for x in support]
            return pose, yaw, diagnostic["support"], placement_mode
        diagnostic["failure"] = "no_valid_stand_within_budget"
        raise RuntimeError("platform_access_sampling_failed:no_valid_stand_within_budget")

    def _select_executable_vln_guide(
        self,
        *,
        guide_goals: list[np.ndarray],
        start_xy: np.ndarray,
        target_xy: np.ndarray,
        radius: float,
        target_view_z: float,
        deadline: float,
        failures: dict[str, int],
        progress: dict[str, int],
        unreachable_paths: dict | None = None,
        local_failure_counts: dict | None = None,
    ):
        """Try other terminal guides when controller or handoff checks reject a route."""
        selection = None
        global_execution_precheck = {}
        had_geometric_route = False
        guide_results: list[dict[str, Any]] = []
        # Different stand sides can belong to different doorway/corridor
        # approaches. Try the small direction-diverse guide set instead
        # of declaring the whole object/platform sample impossible from
        # one inherited near pose.
        indexed_guides = list(enumerate(guide_goals))
        def local_key(goal):
            return (*map(float, start_xy[:2]), *map(float, target_xy[:2]),
                    *map(float, goal[:2]), float(radius), float(target_view_z))
        if local_failure_counts:
            # A rejected local leg must not monopolize a fixed shared start.
            # Stable ordering retains every guide, including fallback retries.
            indexed_guides.sort(key=lambda item: local_failure_counts.get(local_key(item[1]), 0))
        for guide_index, guide_goal in indexed_guides:
            if time.monotonic() >= deadline:
                break
            self.task_info.update(
                {
                    "vln_failure_debug_stage": "vln_route_sampling",
                    "vln_failure_debug_goal_xy": [
                        float(guide_goal[0]),
                        float(guide_goal[1]),
                    ],
                    "vln_failure_debug_path_xy": None,
                    "vln_failure_debug_validation": None,
                }
            )
            path_key = (*map(float, start_xy[:2]), *map(float, guide_goal[:2]), float(radius))
            cached_metrics = None if unreachable_paths is None else unreachable_paths.get(path_key)
            if cached_metrics is not None:
                # Only exhaustive A* failures are reused, within this reset's
                # immutable target-assignment snapshot. Other guides still run.
                self.task_info["vln_transition_candidate_results_last"] = [
                    {"accepted": False, "reason": "path", "path_metrics": dict(cached_metrics)}
                ]
                self.task_info["vln_failure_debug_validation"] = {
                    "reason": "path", "path_metrics": dict(cached_metrics),
                }
                selection = None
            else:
                selection = self._select_vln_transition_route(
                    start_xy=np.asarray(start_xy, dtype=float)[:2],
                    target_xy=target_xy,
                    guide_goal_xy=np.asarray(guide_goal, dtype=float)[:2],
                    footprint_radius=radius,
                    target_view_z=target_view_z,
                    deadline=deadline,
                )
                results = self.task_info.get("vln_transition_candidate_results_last") or []
                if (unreachable_paths is not None and selection is None and len(results) == 1
                        and results[0].get("reason") == "path"
                        and results[0].get("path_metrics", {}).get("failure_reason") == "astar_exhausted"):
                    unreachable_paths[path_key] = dict(results[0]["path_metrics"])
            guide_results.append(
                {
                    "guide_index": int(guide_index),
                    "guide_goal_xy": [
                        float(guide_goal[0]),
                        float(guide_goal[1]),
                    ],
                    "accepted": bool(selection is not None),
                    "path_cache_hit": cached_metrics is not None,
                    "prior_local_failures": (local_failure_counts or {}).get(local_key(guide_goal), 0),
                    "candidate_results": self.task_info.get(
                        "vln_transition_candidate_results_last"
                    ),
                }
            )
            if selection is None:
                continue
            had_geometric_route = True
            progress["global_route_accepted"] += 1
            global_execution_ok, global_execution_precheck = (
                self._prevalidate_vln_execution_selection(
                    selection,
                    rolling_handoff=True,
                )
            )
            if not global_execution_ok:
                failures["global_execution_precheck"] += 1
                self.task_info.update(
                    {
                        "vln_failure_debug_stage": (
                            "vln_route_execution_precheck"
                        ),
                        "vln_failure_debug_path_xy": self._xy_payload(
                            selection["full_route"]
                        ),
                        "vln_failure_debug_goal_xy": [
                            float(selection["full_route"][-1][0]),
                            float(selection["full_route"][-1][1]),
                        ],
                        "vln_failure_debug_validation": (
                            global_execution_precheck
                        ),
                    }
                )
                self.task_info["vln_global_execution_precheck_last"] = (
                    global_execution_precheck
                )
                guide_results[-1]["execution_accepted"] = False
                guide_results[-1]["execution_precheck"] = global_execution_precheck
                selection = None
                continue
            guide_results[-1]["execution_accepted"] = True
            guide_results[-1]["execution_precheck"] = global_execution_precheck
            break
        self.task_info["vln_transition_guide_results_last"] = guide_results
        return selection, global_execution_precheck, had_geometric_route

    def _sample_robot_and_target_with_nav_path(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        sampling_started_at = time.monotonic()
        deadline = sampling_started_at + max(
            float(self.config.vln_plan_timeout_s), 0.0
        )
        # One turn per reset, drawn before any start is tried: a start whose
        # turn sweep collides is resampled with the same turn, so collisions
        # cannot bias the 90/-90/180 mix.
        spawn_turn_deg = self._draw_vln_spawn_turn_deg()
        self.task_info["vln_spawn_turn"] = None
        route_attempt_limit = max(1, int(self.config.vln_route_attempts))
        cheap_resample_limit = max(
            1, int(self.config.vln_cheap_resample_attempts_per_reset)
        )
        route_attempt_count = 0
        cheap_resample_count = 0
        consecutive_cheap_resample_count = 0
        sample_count = 0
        unreachable_paths: dict = {}
        local_failure_counts: dict = {}
        last_near_sample: tuple[np.ndarray, float, list[float], str] | None = None
        last_global_sample: tuple[np.ndarray, float, list[float], str] | None = None
        last_start_sample: tuple[np.ndarray, float, list[float], str] | None = None
        failures: dict[str, int] = {
            "floor_placement": 0,
            "far_candidates": 0,
            "far_start_visible": 0,
            "start_pose_collision": 0,
            "spawn_turn_collision": 0,
            "vln_route": 0,
            "robot_projection": 0,
            "transition": 0,
            "path_length": 0,
            "global_execution_precheck": 0,
            "pick_approach_candidates": 0,
            "pick_approach_route": 0,
            "pick_approach_execution_precheck": 0,
        }
        progress: dict[str, int] = {
            "global_route_accepted": 0,
            "global_execution_accepted": 0,
            "pick_approach_precheck_attempted": 0,
        }

        self.task_info.update(
            {
                "vln_sampling_failure_category": None,
                "vln_failure_debug_stage": "vln_route_sampling",
                "vln_failure_debug_start_xy": None,
                "vln_failure_debug_goal_xy": None,
                "vln_failure_debug_path_xy": None,
                "vln_failure_debug_validation": None,
                "vln_pick_goal_validation": {"calls": 0},
                "vln_local_approach_rejection_last": None,
            }
        )

        # A sample rejected before any route query is cheap evidence about the
        # sampled endpoints, not a failed navigation episode.  Keep resampling
        # it inside reset.  Only samples that actually reach the global route
        # query consume ``vln_route_attempts``; the wall-clock deadline remains
        # the hard bound for a scene that never yields usable endpoints.
        while (
            route_attempt_count < route_attempt_limit
            and consecutive_cheap_resample_count < cheap_resample_limit
            and time.monotonic() < deadline
        ):
            sample_count += 1
            reached_route_query = False
            near_sample = self._sample_robot_and_target_for_active_platform()
            last_near_sample = near_sample
            near_pose, _unused_near_yaw, target_support, placement_mode = (
                near_sample
            )
            if (
                bool(self.config.vln_platform_only)
                and str(placement_mode) == _PLACEMENT_FLOOR
            ):
                failures["floor_placement"] += 1
                cheap_resample_count += 1
                consecutive_cheap_resample_count += 1
                continue
            target_xy = np.asarray(target_support[:2], dtype=float)
            self.task_info.update(
                {
                    # Until a distant start is selected, keep a truthful map
                    # fallback: the inherited near pose is only an anchor, not
                    # an accepted VLN start. This still lets far-candidate
                    # exhaustion emit a useful whole-scene top-down image.
                    "vln_failure_debug_start_xy": [
                        float(near_pose[0]),
                        float(near_pose[1]),
                    ],
                    "vln_failure_debug_goal_xy": [
                        float(target_xy[0]),
                        float(target_xy[1]),
                    ],
                    "vln_failure_debug_target_xy": [
                        float(target_xy[0]),
                        float(target_xy[1]),
                    ],
                    "vln_failure_debug_path_xy": None,
                    "vln_failure_debug_validation": {
                        "reason": "far_start_not_selected",
                        "start_marker_role": "near_pose_anchor",
                    },
                }
            )
            target_view_z = float(target_support[2]) + float(
                self.config.vln_visibility_target_height_offset_m
            )

            radius = max(
                float(self.config.vln_hard_clearance_m),
                float(self.config.vln_route_footprint_radius_m),
                float(
                    self._mode_footprint_radius.get(
                        str(placement_mode),
                        self.config.furniture_footprint_radius,
                    )
                ),
            )
            anchor_candidates = self._vln_pick_goal_candidates(
                target_xy=target_xy,
                start_xy=np.asarray(near_pose, dtype=float)[:2],
                placement_mode=str(placement_mode),
                footprint_radius=radius,
                deadline=deadline,
            )
            guide_limit = max(1, int(self.config.vln_transition_guide_candidates))
            anchor_goals = [
                np.asarray(item["goal_xy"], dtype=float)[:2]
                for item in anchor_candidates[:guide_limit]
            ]
            near_goal = np.asarray(near_pose, dtype=float)[:2]
            if not anchor_goals and self._vln_actual_start_pose_yaws(near_goal):
                anchor_goals = [near_goal]
            if not anchor_goals:
                failures["pick_approach_candidates"] += 1
                cheap_resample_count += 1
                consecutive_cheap_resample_count += 1
                continue

            candidate_starts = self._sample_vln_start_candidates(
                target_xy=target_xy,
                goal_anchor_xy=anchor_goals[0],
                goal_anchor_candidates_xy=anchor_goals,
                placement_mode=str(placement_mode),
                deadline=deadline,
            )
            if not candidate_starts:
                failures["far_candidates"] += 1
                cheap_resample_count += 1
                consecutive_cheap_resample_count += 1
                continue

            for start_xy in candidate_starts:
                if time.monotonic() >= deadline:
                    break
                # Physical mode needs a settled rectangular pose.  Ghost VLN
                # mode intentionally accepts the circular A* center here; the
                # hand-off itself is still conditioned on a physical local leg.
                feasible_start_yaws = self._vln_actual_start_pose_yaws(start_xy)
                if not feasible_start_yaws:
                    failures["start_pose_collision"] += 1
                    continue
                if bool(self.config.vln_require_start_target_hidden):
                    start_visible, _ = self._vln_target_visible(
                        start_xy,
                        target_xy,
                        target_view_z=target_view_z,
                    )
                    if start_visible:
                        failures["far_start_visible"] += 1
                        continue
                self.task_info["vln_start_xy_last"] = [
                    float(start_xy[0]),
                    float(start_xy[1]),
                ]
                self.task_info["vln_failure_debug_start_xy"] = [
                    float(start_xy[0]),
                    float(start_xy[1]),
                ]
                self.task_info["vln_start_feasible_yaws_rad_last"] = [
                    float(yaw) for yaw in feasible_start_yaws
                ]
                # A route can fail before global execution precheck. Retain a
                # candidate spawn independently so paired tasks can still plan
                # B from a distant common initial state. The fallback hook must
                # validate this pose; this does not accept A's failed route.
                candidate_yaw = float(feasible_start_yaws[0])
                last_start_sample = (
                    np.asarray(
                        [*start_xy[:2], _CHASSIS_Z, *_yaw_to_quat_xyzw(candidate_yaw)],
                        dtype=float,
                    ),
                    candidate_yaw,
                    list(target_support),
                    str(placement_mode),
                )
                # The inherited near pose is only a connectivity anchor.  It is
                # unrelated to the distant robot's actual approach direction,
                # so regenerate and rank manipulation stands from the accepted
                # VLN start before choosing the terminal guide.
                guide_candidates = self._vln_pick_goal_candidates(
                    target_xy=target_xy,
                    start_xy=np.asarray(start_xy, dtype=float)[:2],
                    placement_mode=str(placement_mode),
                    footprint_radius=radius,
                    deadline=deadline,
                )
                guide_goals = [
                    np.asarray(item["goal_xy"], dtype=float)[:2]
                    for item in guide_candidates[:guide_limit]
                ]
                if not guide_goals:
                    failures["pick_approach_candidates"] += 1
                    continue
                selection, global_execution_precheck, had_geometric_route = (
                    self._select_executable_vln_guide(
                        guide_goals=guide_goals,
                        start_xy=start_xy,
                        target_xy=target_xy,
                        radius=radius,
                        target_view_z=target_view_z,
                        deadline=deadline,
                        failures=failures,
                        progress=progress,
                        local_failure_counts=(
                            local_failure_counts
                            if self.task_info.get("vln_start_sampling_clearance", {}).get("source")
                            == "target_assignment_snapshot"
                            else None
                        ),
                        unreachable_paths=(
                            unreachable_paths
                            if self.task_info.get("vln_start_sampling_clearance", {}).get("source")
                            == "target_assignment_snapshot"
                            else None
                        ),
                    )
                )
                if (
                    self.task_info.get("vln_transition_guide_results_last")
                    and not reached_route_query
                ):
                    reached_route_query = True
                    route_attempt_count += 1
                    consecutive_cheap_resample_count = 0
                if selection is None:
                    if had_geometric_route:
                        continue
                    last_results = self.task_info.get(
                        "vln_transition_candidate_results_last"
                    )
                    last_reason = (
                        str(last_results[-1].get("reason"))
                        if isinstance(last_results, list)
                        and last_results
                        and isinstance(last_results[-1], dict)
                        else "path"
                    )
                    failure_key = {
                        "robot_projection": "robot_projection",
                        "transition": "transition",
                        "vln_path_length": "path_length",
                    }.get(last_reason, "vln_route")
                    failures[failure_key] += 1
                    continue
                full_route = selection["full_route"]
                projection = selection["projection"]
                full_route_yaw = selection.get("full_route_yaw")
                # Ghost navigation validates a circular center, but reset places
                # the rectangular base at this exact heading. Reject it before
                # spending the remaining reset budget on manipulation routes.
                start_yaw = self._vln_initial_route_yaw(full_route, full_route_yaw)
                if not self._vln_actual_pose_projection_valid(start_xy, start_yaw):
                    failures["start_pose_collision"] += 1
                    continue
                spawn_turn_deg = self._vln_spawn_turn_for_route(start_yaw, spawn_turn_deg)
                if not self._vln_spawn_turn_sweep_valid(start_xy, start_yaw, spawn_turn_deg):
                    failures["spawn_turn_collision"] += 1
                    continue
                long_route = selection["long_route"]
                short_pick_path = selection["short_pick_path"]
                transition_metrics = dict(selection["transition_metrics"])
                handoff_alignment = global_execution_precheck.get(
                    "handoff_alignment"
                )
                if isinstance(handoff_alignment, dict):
                    transition_metrics["handoff_alignment"] = dict(
                        handoff_alignment
                    )
                length_m = polyline_length(long_route)
                if length_m > float(self.config.vln_max_path_length_m):
                    failures["path_length"] += 1
                    continue
                progress["global_execution_accepted"] += 1
                # Retain the checked global start independently of local grasp
                # precheck. Paired tasks may need this same distant pose for B
                # even when A's local approach fails.
                global_start_yaw = self._vln_initial_route_yaw(full_route, full_route_yaw)
                last_global_sample = (
                    np.asarray(
                        [*start_xy[:2], _CHASSIS_Z, *_yaw_to_quat_xyzw(global_start_yaw)],
                        dtype=float,
                    ),
                    global_start_yaw,
                    list(target_support),
                    str(placement_mode),
                )
                geometric_transition_xy = np.asarray(long_route[-1], dtype=float)[:2]
                handoff_state = global_execution_precheck.get("handoff_state")
                if isinstance(handoff_state, dict):
                    predicted_xy = np.asarray(
                        handoff_state.get("xy", geometric_transition_xy),
                        dtype=float,
                    )[:2]
                    predicted_yaw = float(
                        handoff_state.get(
                            "yaw_rad",
                            transition_metrics["path_heading_rad"],
                        )
                    )
                else:
                    predicted_xy = geometric_transition_xy
                    predicted_yaw = float(transition_metrics["path_heading_rad"])
                if not (
                    predicted_xy.shape == (2,)
                    and bool(np.all(np.isfinite(predicted_xy)))
                    and bool(np.isfinite(predicted_yaw))
                ):
                    predicted_xy = geometric_transition_xy
                    predicted_yaw = float(transition_metrics["path_heading_rad"])
                # Keep the geometric boundary as the requested global-stage
                # transition.  Only the local precheck starts from the
                # controller-predicted crossing pose; changing the boundary
                # itself would make it disappear from the stored VLN route.
                transition_xy = geometric_transition_xy
                transition_distance = float(
                    np.linalg.norm(transition_xy - target_xy)
                )
                selected_guide_xy = np.asarray(
                    selection["candidate"]["guide_goal_xy"],
                    dtype=float,
                )[:2]
                selected_guide_candidates = [
                    dict(candidate)
                    for candidate in guide_candidates
                    if float(
                        np.linalg.norm(
                            np.asarray(candidate["goal_xy"], dtype=float)[:2]
                            - selected_guide_xy
                        )
                    )
                    <= 1e-5
                ]
                if not selected_guide_candidates:
                    failures["pick_approach_candidates"] += 1
                    continue
                progress["pick_approach_precheck_attempted"] += 1
                if self.config.vln_pick_candidate_pool_enabled:
                    local_precheck = self._prevalidate_pick_candidate_pool(
                        transition_xy=predicted_xy,
                        transition_yaw=predicted_yaw,
                        target_xy=target_xy,
                        placement_mode=str(placement_mode),
                        footprint_radius=radius,
                        target_view_z=target_view_z,
                        deadline=deadline,
                        candidates=guide_candidates,
                    )
                else:
                    local_precheck = self._prevalidate_pick_approach_from_transition(
                        transition_xy=predicted_xy,
                        transition_yaw=predicted_yaw,
                        target_xy=target_xy,
                        placement_mode=str(placement_mode),
                        footprint_radius=radius,
                        target_view_z=target_view_z,
                        deadline=deadline,
                        candidates=selected_guide_candidates,
                        fixed_route_xy=selection.get("transition_forward_route"),
                    )
                if local_precheck is None:
                    if self.task_info.get("vln_start_sampling_clearance", {}).get("source") == "target_assignment_snapshot":
                        key = (*map(float, start_xy[:2]), *map(float, target_xy[:2]),
                               *map(float, selected_guide_xy[:2]), float(radius), float(target_view_z))
                        local_failure_counts[key] = local_failure_counts.get(key, 0) + 1
                    self.task_info.update(
                        {
                            "vln_failure_debug_stage": (
                                "vln_pick_approach_precheck"
                            ),
                            "vln_failure_debug_path_xy": self._xy_payload(
                                full_route
                            ),
                            "vln_failure_debug_goal_xy": [
                                float(predicted_xy[0]),
                                float(predicted_xy[1]),
                            ],
                            "vln_failure_debug_validation": {
                                "reason": self.task_info.get(
                                    "vln_pick_approach_precheck_failure_reason"
                                ),
                                "execution": self.task_info.get(
                                    "vln_pick_approach_execution_precheck_last"
                                ),
                            },
                        }
                    )
                    # Later global candidates overwrite the generic failure
                    # detail. Preserve the last local rejection for diagnosis.
                    self.task_info["vln_local_approach_rejection_last"] = {
                        "attempt": int(progress["pick_approach_precheck_attempted"]),
                        "start_xy": self._xy_payload([start_xy])[0],
                        "target_xy": self._xy_payload([target_xy])[0],
                        "guide_xy": self._xy_payload([selected_guide_xy])[0],
                        "transition_xy": self._xy_payload([predicted_xy])[0],
                        "transition_yaw": float(predicted_yaw),
                        "validation": dict(self.task_info["vln_failure_debug_validation"]),
                    }
                    reason = str(
                        self.task_info.get(
                            "vln_pick_approach_precheck_failure_reason",
                            "route",
                        )
                    )
                    if reason == "no_grasp_stand_candidates":
                        failures["pick_approach_candidates"] += 1
                    elif reason == "no_smooth_execution_alternative":
                        failures["pick_approach_execution_precheck"] += 1
                    else:
                        failures["pick_approach_route"] += 1
                    continue
                # Keep the selected suffix first, but retain a few nearby
                # prevalidated stands.  Their routes start at the same measured
                # hand-off prediction; online Pick can choose a different one
                # when arm IK rejects the first stand.
                nearby_guides = []
                for guide in guide_candidates:
                    goal_xy = np.asarray(guide["goal_xy"], dtype=float)[:2]
                    separation = float(np.linalg.norm(goal_xy - selected_guide_xy))
                    # Adjacent sides are useful alternatives on open platforms.
                    # Preserve the established local search on wall placements.
                    open_platform = getattr(self, "_active_platform_spawn_mode", None) == "open_random"
                    if separation > 1e-5 and (open_platform or separation <= 0.45):
                        nearby_guides.append((separation, dict(guide)))
                nearby_guides.sort(key=lambda item: item[0])
                supplemental = None
                if (not self.config.vln_pick_candidate_pool_enabled
                        and nearby_guides and time.monotonic() + 8.0 < deadline):
                    supplemental_deadline = min(deadline, time.monotonic() + 8.0)
                    supplemental = self._prevalidate_pick_approach_from_transition(
                        transition_xy=predicted_xy,
                        transition_yaw=predicted_yaw,
                        target_xy=target_xy,
                        placement_mode=str(placement_mode),
                        footprint_radius=radius,
                        target_view_z=target_view_z,
                        deadline=supplemental_deadline,
                        candidates=[item for _distance, item in nearby_guides[:4]],
                    )
                if supplemental is not None:
                    local_precheck["evaluated_count"] += int(
                        supplemental["evaluated_count"]
                    )
                    for alternative in supplemental["alternatives"][:3]:
                        if time.monotonic() >= supplemental_deadline:
                            break
                        # Grid routes can stop a few centimetres from the
                        # grasp stand. Validate the exact terminal connector
                        # and monotonic heading before exposing this candidate.
                        exact = self._prevalidate_pick_approach_from_transition(
                            transition_xy=predicted_xy,
                            transition_yaw=predicted_yaw,
                            target_xy=target_xy,
                            placement_mode=str(placement_mode),
                            footprint_radius=radius,
                            target_view_z=target_view_z,
                            deadline=supplemental_deadline,
                            candidates=[alternative["candidate"]],
                            fixed_route_xy=alternative["full_route"],
                        )
                        if exact is not None:
                            local_precheck["alternatives"].extend(exact["alternatives"])
                            local_precheck["execution_precheck_results"].extend(
                                exact["execution_precheck_results"]
                            )
                self.task_info["vln_pick_approach_precheck_failure_reason"] = None
                self._vln_prevalidated_pick_approach_candidates = [
                    dict(item["candidate"])
                    for item in local_precheck["alternatives"]
                ]
                self._vln_prevalidated_pick_approach_alternatives = [
                    self._vln_route_alternative_payload(item)
                    for item in local_precheck["alternatives"]
                ]
                self._vln_pick_neighbor_alternatives = []
                if self.config.vln_pick_neighbor_fallback_enabled:
                    self._vln_pick_neighbor_alternatives = self._prepare_pick_neighbor_suffixes(
                        primary=local_precheck["alternatives"][0],
                        candidates=guide_candidates,
                        global_route=long_route,
                        transition_xy=predicted_xy,
                        transition_yaw=predicted_yaw,
                        target_xy=target_xy,
                        deadline=deadline,
                    )
                self._vln_route_xy = self._xy_payload(long_route)
                self._vln_transition_xy = [
                    float(transition_xy[0]),
                    float(transition_xy[1]),
                ]
                short_pick_path = local_precheck["full_route"]
                self._vln_pick_route_xy = self._xy_payload(short_pick_path)
                transition_forward_route = self._xy_payload(
                    selection.get("transition_forward_route", short_pick_path)
                )
                self._validated_nav_path_xy = self._xy_payload(full_route)
                self._validated_nav_goal_xy = [
                    float(transition_xy[0]),
                    float(transition_xy[1]),
                ]
                alternatives = selection.get("alternatives", [selection])
                self._vln_pick_goal_route_alternatives = [
                    self._vln_route_alternative_payload(item)
                    for item in alternatives
                ]
                self.task_info.update(
                    {
                        "vln_route_valid": True,
                        "vln_ghost_global_navigation": bool(
                            self.config.vln_ghost_global_navigation
                        ),
                        "vln_route_xy": self._vln_route_xy,
                        "vln_route_length_m": float(length_m),
                        "vln_start_target_distance_m": float(np.linalg.norm(
                            np.asarray(start_xy)[:2] - np.asarray(target_xy)[:2]
                        )),
                        "vln_transition_xy": self._vln_transition_xy,
                        "vln_transition_geometric_xy": [
                            float(value) for value in geometric_transition_xy
                        ],
                        "vln_transition_predicted_pose": {
                            "position_xy": [float(value) for value in predicted_xy],
                            "yaw_rad": float(predicted_yaw),
                            "speed_mps": (
                                float(handoff_state.get("speed_mps", 0.0))
                                if isinstance(handoff_state, dict)
                                else 0.0
                            ),
                            "yaw_rate_rad_s": (
                                float(handoff_state.get("yaw_rate_rad_s", 0.0))
                                if isinstance(handoff_state, dict)
                                else 0.0
                            ),
                        },
                        "vln_transition_target_distance_m": transition_distance,
                        "vln_transition_pick_goal_distance_m": float(
                            transition_metrics["handoff_goal_distance_m"]
                        ),
                        "vln_transition_target_visible": True,
                        "vln_transition_visibility": transition_metrics,
                        "vln_transition_path_progress_m": transition_metrics[
                            "path_progress_m"
                        ],
                        "vln_transition_path_heading_rad": transition_metrics[
                            "path_heading_rad"
                        ],
                        "vln_transition_handoff_alignment": (
                            dict(handoff_alignment)
                            if isinstance(handoff_alignment, dict)
                            else None
                        ),
                        "vln_pick_route_xy": self._vln_pick_route_xy,
                        "vln_transition_forward_route_xy": (
                            transition_forward_route
                        ),
                        "vln_full_route_xy": self._validated_nav_path_xy,
                        "vln_full_route_yaw_rad": full_route_yaw,
                        "vln_full_route_robot_projection": projection,
                        "vln_pick_goal_selection_mode": (
                            "online_pick_approach_after_vln_transition"
                        ),
                        "vln_transition_guide_goal_xy": [
                            float(selection["candidate"]["guide_goal_xy"][0]),
                            float(selection["candidate"]["guide_goal_xy"][1]),
                        ],
                        "vln_transition_guide_candidate_count": int(
                            len(guide_goals)
                        ),
                        "vln_global_execution_precheck": global_execution_precheck,
                        "vln_pick_approach_precheck": {
                            "accepted_count": int(
                                len(local_precheck["alternatives"])
                            ),
                            "candidate_count": int(
                                local_precheck["evaluated_count"]
                            ),
                            "goal_sampling": local_precheck.get("goal_sampling"),
                            "execution_results": local_precheck.get(
                                "execution_precheck_results"
                            ),
                        },
                        "vln_pick_approach_prevalidated_candidates": [
                            dict(item)
                            for item in self._vln_prevalidated_pick_approach_candidates
                        ],
                        "vln_pick_approach_prevalidated_alternatives": [
                            dict(item)
                            for item in self._vln_prevalidated_pick_approach_alternatives
                        ],
                        "vln_pick_goal_selected": None,
                        "vln_pick_goal_route_score": float(selection["score"]),
                        "vln_pick_goal_sampling": selection.get("goal_sampling"),
                        "vln_pick_goal_route_metrics": selection["route_metrics"],
                        "vln_global_planner": dict(
                            selection.get("path_metrics") or {}
                        ),
                        "vln_pick_goal_candidates_evaluated": int(
                            selection["evaluated_count"]
                        ),
                        "vln_pick_goal_candidate_results": selection[
                            "candidate_results"
                        ],
                        "initial_nav_path_candidates_xy": [
                            item["full_route"]
                            for item in self._vln_pick_goal_route_alternatives
                        ],
                        "vln_pick_goal_route_alternative_count": len(
                            self._vln_pick_goal_route_alternatives
                        ),
                        "vln_sampling_failures": dict(failures),
                        "vln_sampling_progress": dict(progress),
                    }
                )
                start_yaw = self._vln_initial_route_yaw(full_route, full_route_yaw)
                # This exact XY+yaw is what reset will place in MuJoCo. Keep a
                # final explicit guard even though the whole prefix projection
                # has already checked pose zero and its first swept edge.
                if not self._vln_actual_pose_projection_valid(start_xy, start_yaw):
                    failures["start_pose_collision"] += 1
                    continue
                spawn_turn_deg = self._vln_spawn_turn_for_route(start_yaw, spawn_turn_deg)
                if not self._vln_spawn_turn_sweep_valid(start_xy, start_yaw, spawn_turn_deg):
                    failures["spawn_turn_collision"] += 1
                    continue
                route_start_yaw = float(start_yaw)
                if spawn_turn_deg is not None:
                    # task_info["robot_yaw"] (the returned yaw) is the physical
                    # spawn; consumers that mean "the heading the normal
                    # pipeline starts from" read route_start_yaw.
                    start_yaw = float(wrap_angle(route_start_yaw - np.deg2rad(spawn_turn_deg)))
                    self.task_info["vln_spawn_turn"] = {
                        "version": 1,
                        "turn_deg": float(spawn_turn_deg),
                        "direction": "left" if spawn_turn_deg > 0.0 else "right",
                        "spawn_yaw": float(start_yaw),
                        "route_start_yaw": route_start_yaw,
                    }
                start_pose = np.array(
                    [
                        float(start_xy[0]),
                        float(start_xy[1]),
                        _CHASSIS_Z,
                        *_yaw_to_quat_xyzw(start_yaw),
                    ],
                    dtype=float,
                )
                self._initial_nav_validation_failed = False
                self._initial_nav_validation_failure_reason = None
                self.task_info["vln_sampling_failure_category"] = None
                self.task_info.update(
                    {
                        "vln_sampling_elapsed_s": float(
                            time.monotonic() - sampling_started_at
                        ),
                        "vln_sampling_sample_count": int(sample_count),
                        "vln_sampling_route_attempt_count": int(
                            route_attempt_count
                        ),
                        "vln_sampling_cheap_resample_count": int(
                            cheap_resample_count
                        ),
                        "vln_sampling_consecutive_cheap_resample_count": int(
                            consecutive_cheap_resample_count
                        ),
                        "vln_sampling_discard_episode": False,
                    }
                )
                return start_pose, start_yaw, target_support, str(placement_mode)

            if not reached_route_query:
                cheap_resample_count += 1
                consecutive_cheap_resample_count += 1

        self._initial_nav_validation_failed = True
        failure_category = self._classify_vln_sampling_failure(
            failures,
            progress=progress,
        )
        failure_subreason = self._vln_sampling_failure_subreason(
            failure_category,
            failures=failures,
        )
        timed_out = time.monotonic() >= deadline
        sampling_elapsed_s = float(time.monotonic() - sampling_started_at)
        discard_cheap_sampling_reset = bool(
            not timed_out
            and route_attempt_count == 0
            and consecutive_cheap_resample_count >= cheap_resample_limit
        )
        failure_detail = {
            "vln_route_sampling_failed": (
                "vln_route_sampling_timeout" if timed_out else "no_valid_vln_route"
            ),
            "vln_route_execution_precheck_failed": (
                "vln_route_execution_precheck_timeout"
                if timed_out
                else "no_executable_vln_route"
            ),
            "vln_pick_approach_precheck_failed": (
                "vln_pick_approach_precheck_timeout"
                if timed_out
                else "no_prevalidated_pick_approach"
            ),
        }[failure_category]
        self._initial_nav_validation_failure_reason = failure_detail
        self.task_info.update(
            {
                "vln_failure_debug_stage": failure_category.removesuffix(
                    "_failed"
                ),
                "vln_sampling_failure_category": failure_category,
                "vln_route_failure_subreason": failure_subreason,
            }
        )
        self.task_info.update(
            {
                "vln_route_valid": False,
                "vln_sampling_failures": dict(failures),
                "vln_sampling_progress": dict(progress),
                "vln_sampling_elapsed_s": sampling_elapsed_s,
                "vln_sampling_sample_count": int(sample_count),
                "vln_sampling_route_attempt_count": int(route_attempt_count),
                "vln_sampling_cheap_resample_count": int(cheap_resample_count),
                "vln_sampling_consecutive_cheap_resample_count": int(
                    consecutive_cheap_resample_count
                ),
                # The app consumes this reset without opening an episode, then
                # calls env.reset() again so platform pose and target sampling
                # can change.  It is deliberately not a success or a failure.
                "vln_sampling_discard_episode": discard_cheap_sampling_reset,
                "vln_route_failure_reason": self._initial_nav_validation_failure_reason,
            }
        )
        if last_near_sample is not None:
            return self._vln_failed_sampling_fallback(
                last_near_sample,
                last_global_sample if last_global_sample is not None else last_start_sample,
            )
        return self._sample_robot_and_target_for_active_platform()

    def _vln_failed_sampling_fallback(self, near_sample, global_sample):
        """Keep legacy failure placement; paired tasks can preserve a checked start."""
        return near_sample

    @staticmethod
    def _classify_vln_sampling_failure(
        failures: dict[str, int],
        *,
        progress: dict[str, int] | None = None,
    ) -> str:
        """Report the deepest independent stage reached during reset.

        The old single label made a valid global VLN route look like an A*
        failure when only its controller trace or the later manipulation
        approach was rejected.  Local precheck evidence is deepest, followed
        by global execution precheck; only the remaining cases are genuine
        point-to-point VLN route-sampling failures.
        """
        stage_progress = progress or {}
        if (
            int(stage_progress.get("pick_approach_precheck_attempted", 0)) > 0
            and any(
                int(failures.get(key, 0)) > 0
                for key in (
                    "pick_approach_candidates",
                    "pick_approach_route",
                    "pick_approach_execution_precheck",
                )
            )
        ):
            return "vln_pick_approach_precheck_failed"
        if (
            int(stage_progress.get("global_route_accepted", 0)) > 0
            and int(failures.get("global_execution_precheck", 0)) > 0
        ):
            return "vln_route_execution_precheck_failed"
        return "vln_route_sampling_failed"

    def _vln_sampling_failure_subreason(
        self,
        category: str,
        *,
        failures: dict[str, int],
    ) -> str:
        """Resolve one concise diagnostic below the independent stage label."""
        if category == "vln_pick_approach_precheck_failed":
            return str(
                self.task_info.get("vln_pick_approach_precheck_failure_reason")
                or "pick_approach_precheck_rejected"
            )
        if category == "vln_route_execution_precheck_failed":
            validation = self.task_info.get("vln_global_execution_precheck_last")
            if isinstance(validation, dict) and validation.get("reason"):
                return str(validation["reason"])
            return "global_controller_trace_rejected"

        validation = self.task_info.get("vln_failure_debug_validation")
        if isinstance(validation, dict):
            reason = str(validation.get("reason") or "")
            if reason == "robot_projection":
                projection = validation.get("projection")
                if isinstance(projection, dict) and projection.get("reason"):
                    return str(projection["reason"])
                return "rectangle_or_se2_projection_rejected"
            if reason == "path":
                return "astar_no_path"
            if reason == "transition":
                return "no_visible_vln_transition"
            if reason and reason != "far_start_not_selected":
                return reason

        # No global query ran for the final representative sample. Use the
        # dominant pre-query rejection rather than the generic timeout label.
        prequery_reasons = {
            "no_connected_far_start_candidates": int(
                failures.get("far_candidates", 0)
            ),
            "no_collision_free_start_pose": int(
                failures.get("start_pose_collision", 0)
            ),
            "start_target_not_hidden": int(failures.get("far_start_visible", 0)),
            "no_guide_goal_candidates": int(
                failures.get("pick_approach_candidates", 0)
            ),
            "platform_only_floor_sample": int(failures.get("floor_placement", 0)),
        }
        subreason, count = max(prequery_reasons.items(), key=lambda item: item[1])
        return subreason if count > 0 else "no_valid_vln_route"

    def _vln_actual_start_pose_yaws(self, start_xy: np.ndarray) -> list[float]:
        """Return collision-free settled yaws for a sampled start center.

        This is intentionally evaluated against the MuJoCo-derived rectangle,
        not the circular A* clearance map. The route-specific yaw is checked
        again after A*; this inexpensive precheck removes centers for which no
        realistic initial orientation exists at all.
        """
        yaw_count = 16
        if bool(
            getattr(
                getattr(self, "config", None),
                "vln_ghost_global_navigation",
                False,
            )
        ):
            if not self._vln_circle_pose_projection_valid(start_xy):
                return []
            return [
                float(yaw)
                for yaw in np.linspace(-np.pi, np.pi, yaw_count, endpoint=False)
            ]
        return [
            float(yaw)
            for yaw in np.linspace(-np.pi, np.pi, yaw_count, endpoint=False)
            if self._vln_actual_pose_projection_valid(start_xy, float(yaw))
        ]

    def _select_vln_transition_route(
        self,
        *,
        start_xy: np.ndarray,
        target_xy: np.ndarray,
        guide_goal_xy: np.ndarray,
        footprint_radius: float,
        target_view_z: float,
        deadline: float,
    ) -> dict[str, Any] | None:
        """Plan one route to the final PickV0 stand and split its controller leg.

        The guide goal is the immutable manipulation stand.  The returned VLN
        prefix and local suffix therefore share one centerline; the hand-off is
        only a controller boundary and cannot change either goal or topology.
        Rectangle/SE(2) validation is still applied separately to the physical
        suffix because the distant prefix may execute as a collision-disabled
        ghost.
        """
        backend = self._require_vln_traversability()
        start = np.asarray(start_xy, dtype=float)[:2]
        target = np.asarray(target_xy, dtype=float)[:2]
        guide = np.asarray(guide_goal_xy, dtype=float)[:2]

        # Check each target, including targets restored from a shared start.
        # Distance to the object defines eligibility in object-distance mode;
        # distance travelled before handing off to Pick is recorded separately.
        if not self.config.vln_require_min_path_length:
            distance = float(np.linalg.norm(target - start))
            minimum = float(self.config.vln_start_target_distance_min)
            maximum = float(self.config.vln_start_target_distance_max)
            if not np.isfinite(distance) or not minimum <= distance <= maximum:
                self.task_info["vln_transition_candidate_results_last"] = [{
                    "accepted": False, "reason": "vln_start_target_distance",
                    "distance_m": distance, "min_distance_m": minimum,
                    "max_distance_m": maximum,
                }]
                return None

        path = backend.plan_path(
            start,
            guide,
            footprint_radius=float(footprint_radius),
            obstacle_clearance=float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
            max_expansions=int(self.config.vln_max_expansions),
            edge_step=float(self.config.vln_edge_step),
            shortcut_max_dist=float(self.config.vln_shortcut_max_dist),
            clearance_cost_weight=float(self.config.vln_clearance_cost_weight),
            preferred_clearance=float(self.config.vln_preferred_clearance_m),
            heuristic_weight=float(self.config.vln_heuristic_weight),
        )
        path_metrics = dict(backend.last_path_metrics)
        path_metrics["terminal_path_constraint"] = "none"
        results: list[dict[str, Any]] = []
        if path is None:
            self.task_info.update(
                {
                    "vln_failure_debug_path_xy": None,
                    "vln_failure_debug_validation": {
                        "reason": "path",
                        "path_metrics": path_metrics,
                    },
                }
            )
            self.task_info["vln_transition_candidate_results_last"] = [
                {"accepted": False, "reason": "path", "path_metrics": path_metrics}
            ]
            return None
        if bool(self.config.vln_diagonal_repair_enabled):
            path, repair = self._vln_repair_diagonal_runs(path)
            path_metrics["galbot_diagonal_repair"] = repair

        transition = self._split_route_at_first_visible_transition(
            path,
            target_xy=target,
            handoff_goal_xy=guide,
            target_view_z=target_view_z,
        )
        if transition is None:
            self.task_info.update(
                {
                    "vln_failure_debug_path_xy": self._xy_payload(path),
                    "vln_failure_debug_validation": {"reason": "transition"},
                }
            )
            self.task_info["vln_transition_candidate_results_last"] = [
                {"accepted": False, "reason": "transition"}
            ]
            return None
        route, unused_suffix, transition_metrics = transition
        self.task_info.update(
            {
                "vln_failure_debug_path_xy": self._xy_payload(route),
                "vln_failure_debug_goal_xy": [
                    float(route[-1][0]),
                    float(route[-1][1]),
                ],
            }
        )
        final_yaw = float(transition_metrics["path_heading_rad"])
        route_yaw: list[float] | None = None
        projection_ok, projection = self._vln_global_path_projection_valid(
            route,
            final_yaw=final_yaw,
        )
        primary_projection = dict(projection)

        # If the very first route heading does not fit at the sampled start,
        # an expensive SE(2) search mostly spends the episode budget rotating
        # inside that same bottleneck. Start sampling already supplies many
        # target-relative regions, so reject this particular start cheaply and
        # preserve the fallback budget for routes blocked later in the scene.
        start_heading_blocked = bool(
            not projection_ok
            and int(primary_projection.get("edge_index", -1)) == 0
            and int(primary_projection.get("sample_index", -1)) == 0
        )
        if start_heading_blocked:
            results.append(
                {
                    "accepted": False,
                    "reason": "robot_projection",
                    "projection": {
                        **primary_projection,
                        "fast_reject": "sample_another_start_heading",
                    },
                    "path_metrics": dict(path_metrics),
                }
            )
            self.task_info["vln_transition_candidate_results_last"] = results
            return None

        # A polyline projection models every A* corner as an in-place turn.
        # Collection does not execute those artificial turns: differential
        # pure-pursuit rounds the corner continuously.  When the only primary
        # rejection is such a turn, accept the circular centerline only if (1)
        # every translated rectangle pose is safe and (2) the exact collection
        # controller trace is safe.  This removes a conservative modelling
        # mismatch without weakening the executed-footprint contract.
        primary_reason = str(primary_projection.get("reason") or "")
        if (
            not projection_ok
            and primary_reason
            in {
                "mujoco_grid_turn_projection_collision",
                "mujoco_grid_final_turn_projection_collision",
            }
            and time.monotonic() < deadline
        ):
            translation_ok, translation_projection = (
                self._vln_rectangle_path_translation_projection_valid(route)
            )
            controller_ok = False
            controller_projection: dict[str, Any] = {
                "ok": False,
                "reason": "translation_projection_failed",
            }
            if translation_ok:
                route_start_yaw = self._vln_route_first_heading(
                    route,
                    fallback=final_yaw,
                )
                validator = getattr(
                    self.agent,
                    "prevalidate_vln_route_execution",
                    None,
                )
                if callable(validator):
                    controller_ok, controller_projection = validator(
                        route_xy=route,
                        start_yaw=float(route_start_yaw),
                        final_yaw=float(final_yaw),
                        rolling_handoff=True,
                        task=self,
                    )
            if translation_ok and controller_ok:
                projection_ok = True
                projection = {
                    "reason": None,
                    "method": (
                        "mujoco_rectangle_translation_plus_collection_"
                        "pure_pursuit_trace"
                    ),
                    "astra_primary_projection": primary_projection,
                    "translation_projection": translation_projection,
                    "controller_projection": controller_projection,
                }
                path_metrics["galbot_controller_trace_turn_fallback"] = True
            else:
                primary_projection["controller_trace_turn_fallback"] = {
                    "translation_projection": translation_projection,
                    "controller_projection": controller_projection,
                }

        # First retry the same 2-D search against the MuJoCo clearance layer.
        # This is much cheaper than multiplying every cell by orientation and
        # often removes the Astra/MuJoCo raster mismatch directly.  The result
        # still has to pass the full rectangular path projection below.
        if not projection_ok and time.monotonic() < deadline:
            hybrid_path = backend.plan_path(
                start,
                np.asarray(route[-1], dtype=float)[:2],
                footprint_radius=float(footprint_radius),
                obstacle_clearance=float(
                    self.config.vln_traversability_obstacle_clearance_m
                ),
                max_expansions=int(self.config.vln_max_expansions),
                edge_step=float(self.config.vln_edge_step),
                shortcut_max_dist=float(self.config.vln_shortcut_max_dist),
                clearance_cost_weight=float(self.config.vln_clearance_cost_weight),
                preferred_clearance=float(self.config.vln_preferred_clearance_m),
                heuristic_weight=float(self.config.vln_heuristic_weight),
                require_mujoco_projection_clearance=True,
            )
            hybrid_metrics = dict(backend.last_path_metrics)
            if hybrid_path is not None:
                hybrid_ok, hybrid_projection = (
                    self._vln_rectangle_path_projection_valid(
                        hybrid_path,
                        final_yaw=final_yaw,
                    )
                )
                if hybrid_ok:
                    route = [np.asarray(point, dtype=float)[:2] for point in hybrid_path]
                    route_yaw = None
                    projection_ok = True
                    projection = dict(hybrid_projection)
                    projection["astra_primary_projection"] = primary_projection
                    projection["hybrid_mujoco_clearance_fallback"] = True
                    path_metrics = hybrid_metrics

        # The fallback goal is the transition itself, never the manipulation
        # stand. This is the key separation between VLN and local pick planning.
        # Only pay for the orientation lattice after the fast clearance-aware
        # replan has also failed.
        if (
            not projection_ok
            and bool(self.config.vln_se2_fallback_enabled)
            and time.monotonic() < deadline
        ):
            footprint_local = self._rectangle_perimeter_points_xy(
                front=float(self.config.no_far_spawn_wall_route_envelope_front),
                back=float(self.config.no_far_spawn_wall_route_envelope_back),
                half_width=float(
                    self.config.no_far_spawn_wall_route_envelope_half_width
                ),
                step=float(self.config.no_far_spawn_wall_route_envelope_step),
            )
            se2_path = backend.plan_path_se2_rectangle(
                start,
                np.asarray(route[-1], dtype=float)[:2],
                footprint_local_xy=footprint_local,
                final_yaw=final_yaw,
                max_expansions=max(int(self.config.vln_max_expansions), 120000),
                deadline=deadline,
                clearance_cost_weight=float(self.config.vln_clearance_cost_weight),
                preferred_clearance=float(self.config.vln_preferred_clearance_m),
                heuristic_weight=float(self.config.vln_se2_heuristic_weight),
                max_omni_adjust_distance=float(
                    self.config.vln_se2_max_omni_adjust_distance_m
                ),
            )
            se2_metrics = dict(backend.last_path_metrics)
            se2_yaw = getattr(backend, "last_se2_path_yaw", None)
            if se2_path is not None and se2_yaw is not None:
                se2_ok, se2_projection = self._vln_se2_pose_path_projection_valid(
                    se2_path,
                    se2_yaw,
                    final_yaw=final_yaw,
                )
                if se2_ok:
                    route = [np.asarray(point, dtype=float)[:2] for point in se2_path]
                    route_yaw = [float(value) for value in se2_yaw]
                    projection_ok = True
                    projection = dict(se2_projection)
                    projection["astra_primary_projection"] = primary_projection
                    projection["galbot_se2_fallback"] = True
                    path_metrics = se2_metrics

        # Preserve the contract in diagnostics even when a fallback replaced
        # the backend's metric dictionary.
        path_metrics["terminal_path_constraint"] = "none"
        if not projection_ok:
            self.task_info["vln_failure_debug_validation"] = {
                "reason": "robot_projection",
                "projection": dict(projection),
                "path_metrics": dict(path_metrics),
            }
            results.append(
                {
                    "accepted": False,
                    "reason": "robot_projection",
                    "projection": dict(projection),
                    "path_metrics": dict(path_metrics),
                }
            )
            self.task_info["vln_transition_candidate_results_last"] = results
            return None

        length_m = polyline_length(route)
        min_length_m = (float(self.config.vln_min_path_length_m)
                        if self.config.vln_require_min_path_length else 0.0)
        max_length_m = float(self.config.vln_max_path_length_m)
        if length_m < min_length_m or length_m > max_length_m:
            self.task_info["vln_transition_candidate_results_last"] = [
                {
                    "accepted": False,
                    "reason": "vln_path_length",
                    "path_length_m": float(length_m),
                    "min_path_length_m": min_length_m,
                    "max_path_length_m": max_length_m,
                }
            ]
            return None

        # Recompute hand-off metadata if the fallback changed the prefix.
        if route_yaw is not None:
            transition_metrics = dict(transition_metrics)
            transition_metrics["path_heading_rad"] = float(route_yaw[-1])
        short_pick_path = [np.asarray(route[-1], dtype=float)[:2]]
        route_metrics = {
            "path_length_m": float(length_m),
            "planner": path_metrics.get("planner"),
            "mean_clearance_m": path_metrics.get("mean_clearance_m"),
        }
        selected = {
            "score": float(length_m),
            "goal_xy": np.asarray(route[-1], dtype=float)[:2],
            "target_xy": [float(target[0]), float(target[1])],
            "candidate": {
                "source": "first_visible_vln_transition",
                "guide_goal_xy": [float(guide[0]), float(guide[1])],
            },
            "path_metrics": path_metrics,
            "full_route": route,
            "full_route_yaw": route_yaw,
            "projection": projection,
            "long_route": route,
            "short_pick_path": short_pick_path,
            # Keep the circular-A* continuation after the first visible
            # transition.  It is not injected into PickV0's local route; the
            # online VLN planner uses only a short prefix of it when the first
            # transition pose is invalid under PickV0's exact SE(2) footprint.
            "transition_forward_route": unused_suffix,
            "transition_metrics": transition_metrics,
            "route_metrics": route_metrics,
            "evaluated_count": 1,
            "candidate_results": [{"accepted": True, "reason": None}],
            "goal_sampling": {
                "mode": "fixed_first_visible_transition",
                "accepted_count": 1,
                "selected_rank": 0,
            },
        }
        selected["alternatives"] = [selected]
        self.task_info["vln_transition_candidate_results_last"] = [
            {"accepted": True, "reason": None, "path_length_m": float(length_m)}
        ]
        self.task_info["vln_failure_debug_validation"] = None
        return selected

    def _draw_vln_spawn_turn_deg(self) -> float | None:
        """The signed in-place turn of this reset's spawn (None: disabled or not drawn)."""
        if not bool(getattr(self.config, "vln_spawn_turn_enabled", False)):
            return None
        choices = [float(v) for v in self.config.vln_spawn_turn_choices_deg]
        if not choices or any(not 0.0 < abs(v) <= 180.0 for v in choices):
            raise ValueError(f"invalid vln_spawn_turn_choices_deg: {choices}")
        probability = float(getattr(self.config, "vln_spawn_turn_probability", 1.0))
        if not 0.0 < probability <= 1.0:
            raise ValueError(f"vln_spawn_turn_probability must be in (0, 1]: {probability}")
        if probability < 1.0 and float(self._rng.random()) >= probability:
            return None
        turn = choices[int(self._rng.integers(len(choices)))]
        if abs(abs(turn) - 180.0) < 1e-9:
            turn = 180.0 if int(self._rng.integers(2)) == 0 else -180.0
        return float(turn)

    def _vln_spawn_turn_for_route(self, route_yaw: float, drawn_deg: float | None) -> float | None:
        """The in-place turn this reset's start needs before ``route_yaw``.

        A free start spawns at route yaw - drawn turn. Tasks whose start pose
        is given (a paired episode's shared start) override this.
        """
        return drawn_deg

    def _vln_spawn_turn_sweep_valid(self, start_xy: Any, route_yaw: float,
                                    turn_deg: float | None) -> bool:
        """The rectangular base fits at every heading of the in-place turn.

        The turn runs from spawn yaw (route yaw - turn) to the route heading,
        in the drawn direction; the route heading itself is checked by the
        caller. Ghost navigation does not collide during the turn, so this
        is the only guard against turning through furniture.
        """
        if turn_deg is None:
            return True
        step = np.deg2rad(max(0.5, float(self.config.vln_spawn_turn_collision_step_deg)))
        turn = np.deg2rad(float(turn_deg))
        count = max(1, int(np.ceil(abs(turn) / step)))
        spawn_yaw = float(route_yaw) - turn
        for alpha in np.linspace(0.0, 1.0, count + 1)[:-1]:
            if not self._vln_actual_pose_projection_valid(start_xy, spawn_yaw + float(alpha) * turn):
                return False
        return True

    def _vln_initial_route_yaw(self, route: Any, route_yaw: Any = None) -> float:
        """Default route heading; paired tasks can keep an existing start yaw."""
        if isinstance(route_yaw, (list, tuple, np.ndarray)) and len(route_yaw) == len(route):
            return float(route_yaw[0])
        delta = np.asarray(route[1], dtype=float)[:2] - np.asarray(route[0], dtype=float)[:2]
        return float(np.arctan2(delta[1], delta[0]))

    def _prevalidate_vln_execution_selection(
        self,
        selection: dict[str, Any],
        *,
        rolling_handoff: bool,
    ) -> tuple[bool, dict[str, Any]]:
        """Run the collection controller before accepting a geometric route."""
        route = [
            np.asarray(point, dtype=float)[:2]
            for point in selection.get("full_route", [])
        ]
        if len(route) < 2:
            return False, {"ok": False, "reason": "invalid_route"}
        route_yaw = selection.get("full_route_yaw")
        start_yaw = self._vln_initial_route_yaw(route, route_yaw)
        if rolling_handoff:
            final_yaw = float(
                selection.get("transition_metrics", {}).get(
                    "controller_heading_rad",
                    selection.get("transition_metrics", {}).get("path_heading_rad", start_yaw),
                )
            )
        else:
            goal = selection.get("candidate", {})
            final_yaw = float(
                goal.get(
                    "robot_yaw",
                    selection.get("transition_metrics", {}).get(
                        "path_heading_rad",
                        start_yaw,
                    ),
                )
            )
        validator = getattr(self.agent, "prevalidate_vln_route_execution", None)
        if not callable(validator):
            return True, {
                "ok": True,
                "method": "planner_precheck_unavailable",
            }
        valid, validation = validator(
            route_xy=route,
            start_yaw=start_yaw,
            final_yaw=final_yaw,
            rolling_handoff=bool(rolling_handoff),
            task=self,
            handoff_target_xy=selection.get("target_xy"),
            handoff_heading_half_angle_deg=float(
                self.config.vln_transition_heading_half_angle_deg
            ),
            handoff_alignment_enabled=bool(
                self.config.vln_transition_in_place_alignment_enabled
            ),
            handoff_alignment_max_turn_deg=float(
                self.config.vln_transition_in_place_alignment_max_turn_deg
            ),
        )
        return bool(valid), dict(validation)

    def _prevalidate_pick_candidate_pool(
        self, *, transition_xy: np.ndarray, transition_yaw: float,
        target_xy: np.ndarray, placement_mode: str, footprint_radius: float,
        target_view_z: float, deadline: float,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Validate stands independently of which stand supplied the VLN guide."""
        ordered = sorted(candidates, key=lambda item: (
            self._cheap_goal_approach_cost(
                transition_xy, target_xy, np.asarray(item["goal_xy"], dtype=float)
            ) + float(self.config.vln_goal_grasp_distance_weight) * abs(
                float(np.linalg.norm(np.asarray(item["goal_xy"]) - target_xy))
                - self._vln_preferred_grasp_distance()
            )
        ))
        accepted = []
        results = []
        evaluated = 0
        routed_evaluated = 0
        deferred = []
        limit = max(1, int(self.config.vln_pick_goal_candidates))
        # Cover direct connectors before spending the remaining budget on
        # obstacle detours. A difficult early stand must not hide other stands.
        for direct, pool in ((True, ordered), (False, deferred)):
            for candidate in pool:
                if time.monotonic() >= deadline or len(accepted) >= limit:
                    break
                common = dict(
                    transition_xy=transition_xy, transition_yaw=transition_yaw,
                    target_xy=target_xy, placement_mode=placement_mode,
                    footprint_radius=footprint_radius, target_view_z=target_view_z,
                    deadline=deadline, candidates=[candidate],
                )
                checked = None
                if direct:
                    evaluated += 1
                    checked = self._prevalidate_pick_approach_from_transition(
                        **common, fixed_route_xy=[transition_xy, candidate["goal_xy"]],
                    )
                    if checked is None:
                        deferred.append(candidate)
                else:
                    routed_evaluated += 1
                    routed = self._prevalidate_pick_approach_from_transition(**common)
                    if routed is not None and time.monotonic() < deadline:
                        # Recheck the exact endpoint and controller yaw sweep.
                        checked = self._prevalidate_pick_approach_from_transition(
                            **common, fixed_route_xy=routed["full_route"],
                        )
                if checked is None:
                    results.append({
                        "goal_xy": candidate["goal_xy"], "ok": False,
                        "connector": "direct" if direct else "routed",
                        "reason": self.task_info.get("vln_pick_approach_precheck_failure_reason"),
                    })
                    continue
                accepted.extend(checked["alternatives"])
                results.extend(checked["execution_precheck_results"])
        audit = dict(
            available=len(ordered), evaluated=evaluated, accepted=len(accepted),
            routed_evaluated=routed_evaluated,
            deadline_reached=time.monotonic() >= deadline, results=results,
        )
        self.task_info["vln_pick_candidate_pool"] = audit
        if not accepted:
            return None
        self.task_info["vln_pick_approach_precheck_failure_reason"] = None
        return {
            **accepted[0], "alternatives": accepted,
            "evaluated_count": evaluated,
            "execution_precheck_results": results,
            "goal_sampling": {"mode": "uniform_candidate_pool", **audit},
        }

    def _prevalidate_pick_approach_from_transition(
        self,
        *,
        transition_xy: np.ndarray,
        transition_yaw: float,
        target_xy: np.ndarray,
        placement_mode: str,
        footprint_radius: float,
        target_view_z: float,
        deadline: float,
        candidates: list[dict[str, Any]] | None = None,
        fixed_route_xy: Any | None = None,
        validate_stow: bool = True,
    ) -> dict[str, Any] | None:
        """Validate the immutable suffix from the VLN seam to its pick stand."""
        self.task_info.pop("vln_pick_approach_precheck_failure_reason", None)
        self.task_info.pop("vln_pick_approach_execution_precheck_last", None)
        if not bool(self.config.vln_pick_approach_precheck_enabled):
            return {
                "alternatives": [],
                "evaluated_count": 0,
                "goal_sampling": {"mode": "disabled"},
                "execution_precheck_results": [],
            }
        if candidates is None:
            candidates = self._vln_pick_goal_candidates(
                target_xy=np.asarray(target_xy, dtype=float)[:2],
                start_xy=np.asarray(transition_xy, dtype=float)[:2],
                placement_mode=str(placement_mode),
                footprint_radius=float(footprint_radius),
                deadline=deadline,
            )
        if not candidates:
            self.task_info["vln_pick_approach_precheck_failure_reason"] = (
                "no_grasp_stand_candidates"
            )
            return None
        selection: dict[str, Any] | None = None
        fixed_points = (
            [np.asarray(point, dtype=float)[:2] for point in fixed_route_xy]
            if isinstance(fixed_route_xy, (list, tuple))
            else []
        )
        if len(fixed_points) >= 2 and len(candidates) == 1:
            candidate = dict(candidates[0])
            goal_xy = np.asarray(candidate["goal_xy"], dtype=float)[:2]
            fixed_points[0] = np.asarray(transition_xy, dtype=float)[:2]
            if float(np.linalg.norm(fixed_points[-1] - goal_xy)) > 1e-5:
                fixed_points.append(goal_xy)
            fixed_points = concatenate_paths(fixed_points)
            segment_lengths = np.asarray(
                [
                    float(np.linalg.norm(end - start))
                    for start, end in zip(fixed_points, fixed_points[1:])
                ],
                dtype=float,
            )
            cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
            total_length = float(cumulative[-1])
            final_yaw = float(
                candidate.get(
                    "robot_yaw",
                    self._target_facing_yaw(goal_xy, target_xy),
                )
            )
            yaw_delta = float(
                (final_yaw - float(transition_yaw) + np.pi)
                % (2.0 * np.pi)
                - np.pi
            )
            route_yaw = [
                float(transition_yaw)
                + yaw_delta
                * (float(distance) / total_length if total_length > 1e-9 else 1.0)
                for distance in cumulative
            ]
            projection_ok, projection = self._vln_se2_pose_path_projection_valid(
                fixed_points,
                route_yaw,
                final_yaw=final_yaw,
                start_yaw=float(transition_yaw),
                interpolate_yaw=True,
            )
            if projection_ok:
                path_metrics = {
                    "planner": "fixed_complete_route_suffix",
                    "handoff_split_distance_m": float(total_length),
                }
                route_metrics = self._vln_goal_route_metrics(
                    fixed_points,
                    start_xy=np.asarray(transition_xy, dtype=float)[:2],
                    target_xy=np.asarray(target_xy, dtype=float)[:2],
                    goal_xy=goal_xy,
                    final_yaw=final_yaw,
                    route_yaw=route_yaw,
                    path_metrics=path_metrics,
                )
                score = self._vln_goal_route_score(route_metrics)
                alternative = {
                    "score": float(score),
                    "goal_xy": goal_xy,
                    "candidate": candidate,
                    "path_metrics": path_metrics,
                    "full_route": fixed_points,
                    "full_route_yaw": route_yaw,
                    "projection": projection,
                    "long_route": [fixed_points[0]],
                    "short_pick_path": fixed_points,
                    "transition_metrics": {
                        "path_heading_rad": float(transition_yaw),
                        "handoff_goal_distance_m": float(total_length),
                    },
                    "route_metrics": route_metrics,
                }
                selection = {
                    **alternative,
                    "alternatives": [alternative],
                    "evaluated_count": 1,
                    "candidate_results": [
                        {"accepted": True, "reason": None}
                    ],
                    "goal_sampling": {
                        "mode": "fixed_complete_route_suffix",
                        "accepted_count": 1,
                        "selected_rank": 0,
                    },
                }
            else:
                self.task_info["vln_pick_approach_execution_precheck_last"] = [
                    {
                        "rank": 0,
                        "source": candidate.get("source"),
                        "ok": False,
                        "validation": projection,
                    }
                ]
        else:
            selection = self._select_vln_pick_goal_route(
                start_xy=np.asarray(transition_xy, dtype=float)[:2],
                start_yaw=float(transition_yaw),
                target_xy=np.asarray(target_xy, dtype=float)[:2],
                candidates=candidates,
                footprint_radius=float(footprint_radius),
                target_view_z=float(target_view_z),
                deadline=deadline,
                enforce_vln_path_length=False,
            )
        if selection is None:
            self.task_info["vln_pick_approach_precheck_failure_reason"] = (
                "no_valid_rectangle_or_se2_route"
            )
            return None

        accepted: list[dict[str, Any]] = []
        execution_results: list[dict[str, Any]] = []
        route_quality_rejected = 0
        route_metrics_fn = getattr(
            self.agent,
            "_base_nav_path_detour_metrics",
            None,
        )
        route_reject_fn = getattr(
            self.agent,
            "_base_nav_path_detour_too_large",
            None,
        )
        for rank, alternative in enumerate(selection.get("alternatives", [selection])):
            candidate = dict(alternative.get("candidate") or {})
            route = [
                np.asarray(point, dtype=float)[:2]
                for point in alternative.get("full_route", [])
            ]
            if len(route) < 2:
                execution_results.append(
                    {
                        "rank": int(rank),
                        "source": candidate.get("source"),
                        "ok": False,
                        "validation": {
                            "ok": False,
                            "reason": "invalid_route",
                        },
                    }
                )
                continue
            route_quality_metrics: dict[str, float] | None = None
            if callable(route_metrics_fn) and callable(route_reject_fn):
                route_quality_metrics = route_metrics_fn(route)
                fixed_suffix = (
                    str(
                        (alternative.get("path_metrics") or {}).get(
                            "planner",
                            "",
                        )
                    )
                    == "fixed_complete_route_suffix"
                )
                strict_fixed_suffix_reject = bool(
                    fixed_suffix
                    and (
                        (
                            float(route_quality_metrics["detour_ratio"]) > 1.15
                            and (
                                not self.config.vln_fixed_suffix_short_detour_tolerance_enabled
                                or float(route_quality_metrics["path_excess"]) > 0.10
                                or float(route_quality_metrics["detour_ratio"]) > 1.35
                            )
                        )
                        or float(
                            route_quality_metrics.get(
                                "max_goal_progress_regression",
                                0.0,
                            )
                        )
                        > 0.02
                    )
                )
                if bool(route_reject_fn(route_quality_metrics)) or (
                    strict_fixed_suffix_reject
                ):
                    route_quality_rejected += 1
                    execution_results.append(
                        {
                            "rank": int(rank),
                            "source": candidate.get("source"),
                            "ok": False,
                            "validation": {
                                "ok": False,
                                "reason": "redundant_local_route",
                                "route_quality_metrics": route_quality_metrics,
                            },
                        }
                    )
                    continue
            final_yaw = float(
                candidate.get(
                    "robot_yaw",
                    self._target_facing_yaw(route[-1], target_xy),
                )
            )
            ok, payload = True, {
                "ok": True,
                "method": "pick_v0_local_execution_deferred_to_online_planner",
                "route_quality_metrics": route_quality_metrics,
            }
            if validate_stow and self.config.vln_pick_stow_precheck_enabled:
                from .vln_stow_precheck import precheck_local_stow

                stow_started = time.monotonic()
                ok, payload = precheck_local_stow(
                    self, route=route, start_yaw=transition_yaw,
                    final_yaw=final_yaw, target_xy=target_xy,
                    placement_mode=placement_mode,
                )
                payload["elapsed_s"] = time.monotonic() - stow_started
                payload["route_quality_metrics"] = route_quality_metrics
            execution_results.append(
                {
                    "rank": int(rank),
                    "goal_xy": [float(value) for value in alternative["goal_xy"]],
                    "source": candidate.get("source"),
                    "ok": bool(ok),
                    "validation": payload,
                }
            )
            if ok:
                accepted.append(alternative)
        min_accepted = max(
            1,
            int(self.config.vln_pick_approach_precheck_min_alternatives),
        )
        if len(accepted) < min_accepted:
            self.task_info["vln_pick_approach_precheck_failure_reason"] = (
                "no_nonredundant_pick_v0_route"
                if route_quality_rejected > 0
                else "no_valid_pick_v0_route_payload"
            )
            self.task_info["vln_pick_approach_execution_precheck_last"] = (
                execution_results
            )
            return None
        selected = dict(accepted[0])
        selected["alternatives"] = accepted
        selected["evaluated_count"] = int(selection.get("evaluated_count", len(candidates)))
        selected["goal_sampling"] = {
            **dict(selection.get("goal_sampling") or {}),
            "mode": "success_conditioned_direction_diverse_score_order",
            "execution_accepted_count": int(len(accepted)),
        }
        selected["execution_precheck_results"] = execution_results
        self.task_info["vln_pick_approach_precheck_failure_reason"] = None
        return selected

    def _vln_preferred_grasp_distance(self) -> float:
        if not self.config.vln_shared_pick_distance_preference_enabled:
            return float(self.config.vln_goal_grasp_distance_preferred_m)
        preview = self.task_info.get("vln_grasp_distance_policy")
        if (isinstance(preview, dict)
                and preview.get("target_prim_path") == self._target_prim_path):
            return float(preview["preferred_distance_m"])
        return float(self.config.vln_goal_grasp_distance_preferred_m)

    def _vln_stand_distances(self) -> tuple[float, ...]:
        distances = list(self.config.platform_wall_spawn_target_stand_distances)
        if self.config.vln_shared_pick_distance_preference_enabled:
            preferred = self._vln_preferred_grasp_distance()
            # Sample the configured radii plus the current policy preference.
            # The preference affects ranking, not the feasible search domain.
            if not any(abs(value - preferred) < 1e-6 for value in distances):
                distances.append(preferred)
        return tuple(distances)

    def _vln_pick_goal_candidates(
        self,
        *,
        target_xy: np.ndarray,
        start_xy: np.ndarray,
        placement_mode: str,
        footprint_radius: float,
        deadline: float,
        first_valid_only: bool = False,
        goal_filter: Callable[[np.ndarray], bool] | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, int(self.config.vln_pick_goal_candidates))
        target = np.asarray(target_xy, dtype=float)[:2]
        start = np.asarray(start_xy, dtype=float)[:2]

        # Furniture stands carry the actual PickV0 workspace and rectangular
        # collision checks.  This is stronger than accepting an arbitrary
        # navmesh point in the old local-goal sampler.
        if placement_mode != _PLACEMENT_FLOOR:
            stands = []
            # Open-platform placement records an object edge for layout and
            # grasp selection. That edge does not exclude other navigation
            # approaches; validate the complete direction library here.
            respect_access_axis = (
                getattr(self, "_active_platform_spawn_mode", None) != "open_random"
            )
            raw_stands = list(self._target_access_stand_candidates(
                target,
                robot_xy=start,
                placement_mode=placement_mode,
                respect_access_axis=respect_access_axis,
                # VLN validates every candidate against its actual mesh grid below.
                check_navmesh_collision=False,
                stand_distances=self._vln_stand_distances(),
            ))
            if respect_access_axis and self._active_platform_access_axis is not None:
                raw_stands.extend(
                    self._vln_incoming_front_stand_candidates(
                        target_xy=target,
                        start_xy=start,
                    )
                )
            validation = dict(self.task_info.get("vln_pick_goal_validation") or {})
            validation["calls"] = int(validation.get("calls", 0)) + 1
            counts = {
                "raw": len(raw_stands),
                "workspace_rejected": 0,
                "pose_projection_rejected": 0,
                "traversability_rejected": 0,
                "goal_filter_rejected": 0,
            }
            for raw_item in raw_stands:
                item = dict(raw_item)
                item["pickv0_collision_free_original"] = item.get("collision_free")
                if not bool(item.get("workspace_ok", False)):
                    counts["workspace_rejected"] += 1
                    continue
                goal = np.asarray(item["stand_xy"], dtype=float)[:2]
                yaw = float(
                    item.get("robot_yaw", self._target_facing_yaw(goal, target))
                )
                if not self._vln_pose_projection_valid(goal, yaw):
                    counts["pose_projection_rejected"] += 1
                    continue
                if first_valid_only and not self._require_vln_traversability().is_position_valid(
                    goal,
                    footprint_radius=footprint_radius,
                    obstacle_clearance=float(self.config.vln_traversability_obstacle_clearance_m),
                ):
                    counts["traversability_rejected"] += 1
                    continue
                if goal_filter is not None and not goal_filter(goal):
                    counts["goal_filter_rejected"] += 1
                    continue
                item["collision_free"] = True
                item["collision_validation"] = "mujoco_exact_mesh_grid"
                goal = np.asarray(item["stand_xy"], dtype=float)[:2]
                item["goal_xy"] = [float(goal[0]), float(goal[1])]
                item.setdefault("source", "pickv0_graspable_stand")
                item["cheap_vln_cost"] = self._cheap_goal_approach_cost(
                    start,
                    target,
                    goal,
                )
                item["cheap_vln_cost"] += float(
                    self.config.vln_goal_grasp_distance_weight
                ) * abs(
                    float(np.linalg.norm(goal - target))
                    - self._vln_preferred_grasp_distance()
                )
                if first_valid_only:
                    filtered = self._filter_vln_pick_goal_stands([item], deadline=deadline)
                    if not filtered:
                        continue
                    item = filtered[0]
                stands.append(item)
                if first_valid_only:
                    # Layout composition asks only whether a safe stand exists.
                    # Actual route selection still scores the complete library.
                    break
            backend = self._require_vln_traversability()
            before_traversability = len(stands)
            stands = stands if first_valid_only else [
                item
                for item in stands
                if backend.is_position_valid(
                    np.asarray(item["goal_xy"], dtype=float),
                    footprint_radius=footprint_radius,
                    obstacle_clearance=float(
                        self.config.vln_traversability_obstacle_clearance_m
                    ),
                )
            ]
            if not first_valid_only:
                counts["traversability_rejected"] = before_traversability - len(stands)
            selected = self._vln_direction_diverse_stands(
                (stands if first_valid_only else
                 self._filter_vln_pick_goal_stands(stands, deadline=deadline)),
                limit=limit,
            )
            if self.config.vln_pick_candidate_pool_enabled:
                # The route guide budget must not erase manipulation candidates.
                # Keep its direction-diverse prefix, then every remaining stand.
                selected_ids = {id(item) for item in selected}
                selected.extend(sorted(
                    (item for item in stands if id(item) not in selected_ids),
                    key=lambda item: float(item["cheap_vln_cost"]),
                ))
            counts["accepted_before_limit"] = len(stands)
            counts["selected"] = len(selected)
            totals = dict(validation.get("candidate_counts") or {})
            for key, value in counts.items():
                totals[key] = int(totals.get(key, 0)) + value
            validation.update(
                candidate_counts=totals,
                last_call={
                    "target_xy": target.tolist(),
                    "start_xy": start.tolist(),
                    "counts": counts,
                    "first_valid_only": bool(first_valid_only),
                },
            )
            self.task_info["vln_pick_goal_validation"] = validation
            return selected

        # Floor placement has no furniture stand library.  Preserve PickV0's
        # reachable annulus, but sample multiple goals and let the full VLN
        # route score decide between them.
        dist_min = float(self.config.nav_path_validation_goal_dist_min)
        dist_max = float(self.config.nav_path_validation_goal_dist_max)
        candidates: dict[tuple[int, int], dict[str, Any]] = {}
        backend = self._require_vln_traversability()
        sampled_goals = backend.sample_positions(
            self._rng,
            count=max(limit * 4, limit),
            footprint_radius=footprint_radius,
            obstacle_clearance=float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
            target_xy=target,
            distance_min=dist_min,
            distance_max=dist_max,
            spacing=0.10,
        )
        for goal in sampled_goals:
            if time.monotonic() >= deadline:
                break
            goal = np.asarray(goal, dtype=float)[:2]
            key = tuple(np.round(goal / 0.10).astype(int).tolist())
            candidates.setdefault(
                key,
                {
                    "goal_xy": [float(goal[0]), float(goal[1])],
                    "stand_xy": [float(goal[0]), float(goal[1])],
                    "robot_yaw": float(
                        np.arctan2(target[1] - goal[1], target[0] - goal[0])
                    ),
                    "workspace_ok": True,
                    "collision_free": True,
                    "source": "floor_navmesh_grasp_annulus",
                    "cheap_vln_cost": self._cheap_goal_approach_cost(
                        start,
                        target,
                        goal,
                    ),
                },
            )
            if len(candidates) >= limit:
                break
        result = list(candidates.values())
        result.sort(key=lambda item: float(item["cheap_vln_cost"]))
        return result[:limit]

    def _filter_vln_pick_goal_stands(self, stands, *, deadline):
        """Optional scene-specific hint before the existing candidate budget."""
        return stands

    def _vln_incoming_front_stand_candidates(
        self,
        *,
        target_xy: np.ndarray,
        start_xy: np.ndarray,
    ) -> list[dict[str, Any]]:
        """Add wall-platform stands facing the robot's incoming free-space side.

        The wall access axis is a placement constraint, not proof that every
        executable navigation route should terminate on that exact ray.  These
        extra candidates let the full validation stack decide whether the side
        from which the robot actually approaches is also manipulation-safe.
        """
        target = np.asarray(target_xy, dtype=float)[:2]
        incoming = np.asarray(start_xy, dtype=float)[:2] - target
        norm = float(np.linalg.norm(incoming))
        if norm <= 1e-6:
            return []
        direction = incoming / norm
        tangent = np.asarray([-direction[1], direction[0]], dtype=float)
        envelope = self._rectangle_perimeter_points_xy(
            front=float(self.config.platform_wall_spawn_robot_envelope_front),
            back=float(self.config.platform_wall_spawn_robot_envelope_back),
            half_width=float(
                self.config.platform_wall_spawn_robot_envelope_half_width
            ),
            step=0.12,
        )
        x_min, x_max = self.config.platform_wall_spawn_target_base_x_range
        y_min, y_max = self.config.platform_wall_spawn_target_base_y_range
        candidates: list[dict[str, Any]] = []
        for distance in self._vln_stand_distances():
            for lateral in self.config.platform_wall_spawn_target_stand_lateral_offsets:
                stand_xy = (
                    target
                    + direction * float(distance)
                    + tangent * float(lateral)
                )
                delta = target - stand_xy
                robot_yaw = float(np.arctan2(delta[1], delta[0]))
                c, s = float(np.cos(robot_yaw)), float(np.sin(robot_yaw))
                rot = np.asarray([[c, -s], [s, c]], dtype=float)
                target_in_base = np.asarray(
                    [c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]],
                    dtype=float,
                )
                workspace_ok = bool(
                    float(x_min) <= float(target_in_base[0]) <= float(x_max)
                    and float(y_min) <= float(target_in_base[1]) <= float(y_max)
                )
                world_points = envelope @ rot.T + stand_xy
                collision_free = self._all_wall_stand_points_valid(world_points)
                candidates.append(
                    {
                        "direction_index": -1,
                        "direction_xy": [
                            float(direction[0]),
                            float(direction[1]),
                        ],
                        "distance": float(distance),
                        "lateral": float(lateral),
                        "stand_xy": [float(stand_xy[0]), float(stand_xy[1])],
                        "robot_yaw": float(robot_yaw),
                        "target_base_xy": [
                            float(target_in_base[0]),
                            float(target_in_base[1]),
                        ],
                        "workspace_ok": bool(workspace_ok),
                        "collision_free": bool(collision_free),
                        "source": "vln_incoming_front_stand",
                    }
                )
        return candidates

    @staticmethod
    def _vln_direction_diverse_stands(
        stands: list[dict[str, Any]],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Keep the route budget from being consumed by one target side.

        PickV0 emits several distance/lateral variants for every radial access
        direction. Sorting that flat list by start-to-goal distance used to
        spend the entire VLN candidate budget on nearly identical stands from
        the start-facing side. A stand aligned with the actual doorway/corridor
        could therefore never reach A*, even when it had the straightest route.

        Select one best stand per access direction first, in farthest-angle
        order, then use any remaining budget for same-direction variants. The
        full route, projection, and manipulation checks still make the final
        choice; this method only gives geometrically different sides a chance.
        """
        resolved_limit = max(1, int(limit))

        def stand_key(item: dict[str, Any]) -> tuple[float, float]:
            return (
                float(item["cheap_vln_cost"]),
                abs(float(item.get("lateral", 0.0))),
            )

        ordered = sorted(stands, key=stand_key)
        if len(ordered) <= resolved_limit:
            return ordered

        best_by_direction: dict[int, dict[str, Any]] = {}
        for item in ordered:
            direction_index = item.get("direction_index")
            direction_xy = item.get("direction_xy")
            if direction_index is None or direction_xy is None:
                continue
            best_by_direction.setdefault(int(direction_index), item)
        representatives = list(best_by_direction.values())
        if len(representatives) <= 1:
            return ordered[:resolved_limit]

        def direction_angle(item: dict[str, Any]) -> float:
            direction = np.asarray(item["direction_xy"], dtype=float)[:2]
            return float(np.arctan2(direction[1], direction[0]))

        selected = [min(representatives, key=stand_key)]
        remaining = [item for item in representatives if item is not selected[0]]
        while remaining and len(selected) < resolved_limit:
            selected_angles = [direction_angle(item) for item in selected]

            def diversity_key(item: dict[str, Any]) -> tuple[float, float, float]:
                angle = direction_angle(item)
                separation = min(
                    abs(float((angle - other + np.pi) % (2.0 * np.pi) - np.pi))
                    for other in selected_angles
                )
                cheap_cost, lateral = stand_key(item)
                return (-separation, cheap_cost, lateral)

            next_item = min(remaining, key=diversity_key)
            selected.append(next_item)
            remaining.remove(next_item)

        if len(selected) < resolved_limit:
            selected_ids = {id(item) for item in selected}
            selected.extend(
                item
                for item in ordered
                if id(item) not in selected_ids
            )
        return selected[:resolved_limit]

    def _require_vln_traversability(self) -> MujocoTraversabilityGrid:
        backend = getattr(self, "_vln_traversability", None)
        if backend is None:
            raise RuntimeError("VLN traversability grid was not initialized")
        return backend

    def _vln_pose_projection_valid(self, xy: np.ndarray, yaw: float) -> bool:
        if str(self.config.vln_projection_mode) == "astra_circle":
            return self._vln_circle_pose_projection_valid(xy)
        return self._vln_actual_pose_projection_valid(xy, yaw)

    def _vln_circle_pose_projection_valid(self, xy: np.ndarray) -> bool:
        required = max(
            float(self.config.vln_hard_clearance_m),
            float(self.config.vln_route_footprint_radius_m),
        ) + max(
            float(self.config.vln_traversability_obstacle_clearance_m),
            0.0,
        )
        # Match AstraNavSim exactly: validate against the same freemap
        # clearance layer used by circular A*, independent of robot yaw.
        clearance = self._require_vln_traversability().clearance_at(xy)
        return clearance > 0.0 and clearance + 1e-5 >= required

    def _vln_global_path_projection_valid(
        self,
        path: Any,
        *,
        final_yaw: float,
    ) -> tuple[bool, dict[str, Any]]:
        if not bool(self.config.vln_ghost_global_navigation):
            return self._vln_rectangle_path_projection_valid(
                path,
                final_yaw=float(final_yaw),
            )

        points = [np.asarray(point, dtype=float)[:2] for point in path]
        if len(points) < 2:
            return False, {"reason": "empty_path"}
        sample_step = max(
            float(self.config.no_far_spawn_wall_route_sample_step),
            0.02,
        )
        checked = 0
        for edge_index, (start, end) in enumerate(zip(points, points[1:])):
            delta = end - start
            distance = float(np.linalg.norm(delta))
            sample_count = max(1, int(np.ceil(distance / sample_step)))
            for sample_index, alpha in enumerate(
                np.linspace(0.0, 1.0, sample_count + 1)
            ):
                xy = start + float(alpha) * delta
                checked += 1
                if self._vln_circle_pose_projection_valid(xy):
                    continue
                return False, {
                    "reason": "astra_circle_projection_collision",
                    "method": "astra_freemap_circle_projection",
                    "edge_index": int(edge_index),
                    "sample_index": int(sample_index),
                    "checked_poses": int(checked),
                }
        return True, {
            "reason": None,
            "method": "astra_freemap_circle_projection",
            "checked_poses": int(checked),
            "ghost_global_navigation": True,
        }

    def _vln_actual_pose_projection_valid(
        self,
        xy: np.ndarray,
        yaw: float,
    ) -> bool:
        """Validate Galbot's real base envelope on MuJoCo collision geometry."""
        backend = self._require_vln_traversability()
        envelope = self._rectangle_perimeter_points_xy(
            front=float(self.config.no_far_spawn_wall_route_envelope_front),
            back=float(self.config.no_far_spawn_wall_route_envelope_back),
            half_width=float(
                self.config.no_far_spawn_wall_route_envelope_half_width
            ),
            step=float(self.config.no_far_spawn_wall_route_envelope_step),
        )
        envelope_radius = float(np.max(np.linalg.norm(envelope, axis=1)))
        if backend.mujoco_navigation_collision_source == "astra_freemap_extrusion":
            # The continuous freemap clearance is O(1), whereas querying every
            # perimeter point against all extruded obstacle boxes is O(N).
            # A half-cell diagonal margin keeps this shortcut conservative.
            raster_margin = float(backend.resolution) / np.sqrt(2.0)
            if (
                backend.continuous_navigation_clearance_at(xy)
                >= envelope_radius + raster_margin
            ):
                return True
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        rotation = np.asarray([[c, -s], [s, c]], dtype=float)
        world_points = envelope @ rotation.T + np.asarray(xy, dtype=float)[:2]
        return backend.are_points_valid(
            world_points,
            obstacle_clearance=float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
            use_mujoco_projection=True,
        )

    def _vln_rectangle_path_projection_valid(
        self,
        path: Any,
        *,
        final_yaw: float,
        start_yaw: float | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        points = [np.asarray(point, dtype=float)[:2] for point in path]
        if len(points) < 2:
            return False, {"reason": "empty_path"}
        sample_step = max(
            float(self.config.no_far_spawn_wall_route_sample_step),
            0.02,
        )
        checked = 0
        previous_yaw: float | None = (
            float(start_yaw) if start_yaw is not None else None
        )
        if previous_yaw is not None:
            checked += 1
            if not self._vln_pose_projection_valid(points[0], previous_yaw):
                return False, {
                    "reason": "mujoco_grid_start_pose_collision",
                    "sample_xy": [float(points[0][0]), float(points[0][1])],
                    "sample_yaw": float(previous_yaw),
                    "checked_poses": int(checked),
                }
        for edge_index, (start, goal) in enumerate(zip(points, points[1:])):
            delta = goal - start
            distance = float(np.linalg.norm(delta))
            if distance <= 1e-9:
                continue
            yaw = float(np.arctan2(delta[1], delta[0]))
            if previous_yaw is not None:
                turn_ok, turn_checked = self._vln_turn_projection_valid(
                    start,
                    previous_yaw,
                    yaw,
                )
                checked += turn_checked
                if not turn_ok:
                    return False, {
                        "reason": "mujoco_grid_turn_projection_collision",
                        "edge_index": int(edge_index),
                        "sample_xy": [float(start[0]), float(start[1])],
                        "start_yaw": float(previous_yaw),
                        "goal_yaw": float(yaw),
                        "checked_poses": int(checked),
                    }
            count = max(1, int(np.ceil(distance / sample_step)))
            for sample_index, alpha in enumerate(np.linspace(0.0, 1.0, count + 1)):
                xy = (1.0 - alpha) * start + alpha * goal
                checked += 1
                if not self._vln_pose_projection_valid(xy, yaw):
                    return False, {
                        "reason": "mujoco_grid_projection_collision",
                        "edge_index": int(edge_index),
                        "sample_index": int(sample_index),
                        "sample_xy": [float(xy[0]), float(xy[1])],
                        "sample_yaw": yaw,
                        "checked_poses": int(checked),
                    }
            previous_yaw = yaw
        if previous_yaw is not None:
            turn_ok, turn_checked = self._vln_turn_projection_valid(
                points[-1], previous_yaw, float(final_yaw)
            )
            checked += turn_checked
        else:
            turn_ok = self._vln_pose_projection_valid(points[-1], float(final_yaw))
            checked += 1
        if not turn_ok:
            return False, {
                "reason": "mujoco_grid_final_turn_projection_collision",
                "checked_poses": int(checked),
            }
        return True, {
            "reason": None,
            "method": "mujoco_exact_mesh_grid_rectangle_projection",
            "checked_poses": int(checked + 1),
        }

    @staticmethod
    def _vln_route_first_heading(
        path: Any,
        *,
        fallback: float,
    ) -> float:
        points = [np.asarray(point, dtype=float)[:2] for point in path]
        for start, goal in zip(points, points[1:]):
            delta = goal - start
            if float(np.linalg.norm(delta)) > 1e-9:
                return float(np.arctan2(delta[1], delta[0]))
        return float(fallback)

    def _vln_rectangle_path_translation_projection_valid(
        self,
        path: Any,
    ) -> tuple[bool, dict[str, Any]]:
        """Check edge motion while leaving corner interpolation to PP trace."""
        points = [np.asarray(point, dtype=float)[:2] for point in path]
        if len(points) < 2:
            return False, {"reason": "empty_path"}
        sample_step = max(
            float(self.config.no_far_spawn_wall_route_sample_step),
            0.02,
        )
        checked = 0
        for edge_index, (start, goal) in enumerate(zip(points, points[1:])):
            delta = goal - start
            distance = float(np.linalg.norm(delta))
            if distance <= 1e-9:
                continue
            yaw = float(np.arctan2(delta[1], delta[0]))
            count = max(1, int(np.ceil(distance / sample_step)))
            for sample_index, alpha in enumerate(
                np.linspace(0.0, 1.0, count + 1)
            ):
                xy = (1.0 - alpha) * start + alpha * goal
                checked += 1
                if self._vln_pose_projection_valid(xy, yaw):
                    continue
                return False, {
                    "reason": "mujoco_grid_translation_projection_collision",
                    "edge_index": int(edge_index),
                    "sample_index": int(sample_index),
                    "sample_xy": [float(xy[0]), float(xy[1])],
                    "sample_yaw": float(yaw),
                    "checked_poses": int(checked),
                }
        return True, {
            "reason": None,
            "method": "mujoco_exact_mesh_grid_rectangle_translation_projection",
            "checked_poses": int(checked),
        }

    def _vln_se2_pose_path_projection_valid(
        self,
        path: Any,
        path_yaw: Any,
        *,
        final_yaw: float,
        start_yaw: float | None = None,
        interpolate_yaw: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Validate an SE(2) lattice path without discarding its headings."""
        points = [np.asarray(point, dtype=float)[:2] for point in path]
        if not isinstance(path_yaw, (list, tuple, np.ndarray)):
            return False, {"reason": "invalid_se2_path_yaw"}
        yaws = [float(value) for value in path_yaw]
        if len(points) < 2 or len(points) != len(yaws):
            return False, {"reason": "invalid_se2_path"}
        sample_step = max(
            float(self.config.no_far_spawn_wall_route_sample_step),
            0.02,
        )
        checked = 0
        if not self._vln_pose_projection_valid(points[0], yaws[0]):
            return False, {
                "reason": "mujoco_grid_se2_start_collision",
                "pose_index": 0,
                "sample_xy": [float(points[0][0]), float(points[0][1])],
                "sample_yaw": float(yaws[0]),
                "checked_poses": 1,
            }
        checked += 1
        if start_yaw is not None:
            turn_ok, turn_checked = self._vln_turn_projection_valid(
                points[0],
                float(start_yaw),
                yaws[0],
            )
            checked += turn_checked
            if not turn_ok:
                return False, {
                    "reason": "mujoco_grid_se2_initial_turn_collision",
                    "pose_index": 0,
                    "sample_xy": [float(points[0][0]), float(points[0][1])],
                    "start_yaw": float(start_yaw),
                    "goal_yaw": float(yaws[0]),
                    "checked_poses": int(checked),
                }
        for edge_index, (start, goal) in enumerate(zip(points, points[1:])):
            edge_start_yaw = yaws[edge_index]
            edge_goal_yaw = yaws[edge_index + 1]
            distance = float(np.linalg.norm(goal - start))
            if interpolate_yaw:
                yaw_delta = float(
                    (edge_goal_yaw - edge_start_yaw + np.pi) % (2.0 * np.pi) - np.pi
                )
                count = max(
                    1, int(np.ceil(distance / sample_step)),
                    int(np.ceil(abs(yaw_delta) / np.deg2rad(5.0))),
                )
                for sample_index, alpha in enumerate(np.linspace(0.0, 1.0, count + 1)[1:]):
                    xy = (1.0 - alpha) * start + alpha * goal
                    yaw = edge_start_yaw + float(alpha) * yaw_delta
                    checked += 1
                    if not self._vln_pose_projection_valid(xy, yaw):
                        return False, {
                            "reason": "mujoco_grid_se2_interpolated_collision",
                            "edge_index": int(edge_index),
                            "sample_index": int(sample_index + 1),
                            "sample_xy": [float(xy[0]), float(xy[1])],
                            "sample_yaw": float(yaw),
                            "checked_poses": int(checked),
                        }
                continue
            if distance > 1e-9:
                count = max(1, int(np.ceil(distance / sample_step)))
                for sample_index, alpha in enumerate(
                    np.linspace(0.0, 1.0, count + 1)[1:]
                ):
                    xy = (1.0 - alpha) * start + alpha * goal
                    checked += 1
                    if not self._vln_pose_projection_valid(xy, edge_start_yaw):
                        return False, {
                            "reason": "mujoco_grid_se2_translation_collision",
                            "edge_index": int(edge_index),
                            "sample_index": int(sample_index + 1),
                            "sample_xy": [float(xy[0]), float(xy[1])],
                            "sample_yaw": float(edge_start_yaw),
                            "checked_poses": int(checked),
                        }
            turn_ok, turn_checked = self._vln_turn_projection_valid(
                goal,
                edge_start_yaw,
                edge_goal_yaw,
            )
            checked += turn_checked
            if not turn_ok:
                return False, {
                    "reason": "mujoco_grid_se2_turn_collision",
                    "edge_index": int(edge_index),
                    "sample_xy": [float(goal[0]), float(goal[1])],
                    "start_yaw": float(edge_start_yaw),
                    "goal_yaw": float(edge_goal_yaw),
                    "checked_poses": int(checked),
                }
        turn_ok, turn_checked = self._vln_turn_projection_valid(
            points[-1],
            yaws[-1],
            float(final_yaw),
        )
        checked += turn_checked
        if not turn_ok:
            return False, {
                "reason": "mujoco_grid_se2_final_turn_collision",
                "checked_poses": int(checked),
            }
        return True, {
            "reason": None,
            "method": "mujoco_exact_mesh_grid_se2_pose_projection",
            "checked_poses": int(checked),
        }

    def _vln_turn_projection_valid(
        self,
        xy: np.ndarray,
        start_yaw: float,
        goal_yaw: float,
    ) -> tuple[bool, int]:
        delta = float(
            (float(goal_yaw) - float(start_yaw) + np.pi) % (2.0 * np.pi) - np.pi
        )
        step = np.deg2rad(5.0)
        count = max(1, int(np.ceil(abs(delta) / step)))
        for index, alpha in enumerate(np.linspace(0.0, 1.0, count + 1)):
            yaw = float(start_yaw) + float(alpha) * delta
            if not self._vln_pose_projection_valid(xy, yaw):
                return False, int(index + 1)
        return True, int(count + 1)

    def _vln_repair_diagonal_runs(
        self,
        path: Any,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        """Replace unsafe diagonal runs with collision-checked rectilinear bends."""

        points = [np.asarray(point, dtype=float)[:2] for point in path]
        if len(points) < 2:
            return points, {"diagonal_runs": 0, "repaired_runs": 0}
        output = [points[0]]
        diagonal_runs = 0
        repaired_runs = 0
        unresolved_runs = 0
        index = 0
        while index < len(points) - 1:
            delta = points[index + 1] - points[index]
            is_diagonal = abs(float(delta[0])) > 1e-8 and abs(float(delta[1])) > 1e-8
            if not is_diagonal:
                output.append(points[index + 1])
                index += 1
                continue
            diagonal_runs += 1
            end_index = index + 1
            heading = delta / max(float(np.linalg.norm(delta)), 1e-9)
            while end_index < len(points) - 1:
                next_delta = points[end_index + 1] - points[end_index]
                next_norm = float(np.linalg.norm(next_delta))
                if next_norm <= 1e-9:
                    end_index += 1
                    continue
                next_heading = next_delta / next_norm
                if (
                    abs(float(next_heading[0])) <= 1e-8
                    or abs(float(next_heading[1])) <= 1e-8
                    or float(np.dot(heading, next_heading)) < 1.0 - 1e-6
                ):
                    break
                end_index += 1
            start = points[index]
            end = points[end_index]
            yaw = float(np.arctan2(end[1] - start[1], end[0] - start[0]))
            diagonal_ok, _ = self._vln_rectangle_path_projection_valid(
                [start, end], final_yaw=yaw
            )
            if diagonal_ok:
                output.append(end)
                index = end_index
                continue

            bends = (
                np.asarray([end[0], start[1]], dtype=float),
                np.asarray([start[0], end[1]], dtype=float),
            )
            valid_bends: list[tuple[float, np.ndarray]] = []
            for bend in bends:
                candidate = [start, bend, end]
                last_yaw = float(np.arctan2(end[1] - bend[1], end[0] - bend[0]))
                candidate_ok, _ = self._vln_rectangle_path_projection_valid(
                    candidate,
                    final_yaw=last_yaw,
                )
                if not candidate_ok:
                    continue
                clearance = self._require_vln_traversability().mujoco_projection_clearance_at(
                    bend
                )
                valid_bends.append((float(clearance), bend))
            if valid_bends:
                valid_bends.sort(key=lambda item: item[0], reverse=True)
                output.extend([valid_bends[0][1], end])
                repaired_runs += 1
            else:
                output.extend(points[index + 1 : end_index + 1])
                unresolved_runs += 1
            index = end_index
        return output, {
            "diagonal_runs": int(diagonal_runs),
            "repaired_runs": int(repaired_runs),
            "unresolved_runs": int(unresolved_runs),
            "input_waypoint_count": int(len(points)),
            "output_waypoint_count": int(len(output)),
        }

    def _vln_target_visible(
        self,
        observer_xy: np.ndarray,
        target_xy: np.ndarray,
        *,
        target_view_z: float | None,
    ) -> tuple[bool, dict[str, Any]]:
        backend = getattr(self, "_vln_traversability", None)
        if backend is None or target_view_z is None:
            return self._segment_visible_against_static_scene(observer_xy, target_xy)
        return backend.line_of_sight(
            [
                float(observer_xy[0]),
                float(observer_xy[1]),
                float(self.config.vln_visibility_observer_height_m),
            ],
            [float(target_xy[0]), float(target_xy[1]), float(target_view_z)],
        )

    @staticmethod
    def _cheap_goal_approach_cost(
        start_xy: np.ndarray,
        target_xy: np.ndarray,
        goal_xy: np.ndarray,
    ) -> float:
        """Cheap pre-ranking before the expensive A* comparison.

        A stand on the side from which the long route arrives usually avoids a
        loop around the target platform.  This only limits the A* candidate
        budget; it is not the final route score.
        """
        start = np.asarray(start_xy, dtype=float)[:2]
        target = np.asarray(target_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        direct = float(np.linalg.norm(goal - start))
        start_side = start - target
        goal_side = goal - target
        denom = float(np.linalg.norm(start_side) * np.linalg.norm(goal_side))
        side_penalty = 0.0
        if denom > 1e-9:
            side_penalty = 0.5 * (1.0 - float(np.dot(start_side, goal_side) / denom))
        return direct + side_penalty

    def _select_vln_pick_goal_route(
        self,
        *,
        start_xy: np.ndarray,
        start_yaw: float | None = None,
        target_xy: np.ndarray,
        candidates: list[dict[str, Any]],
        footprint_radius: float,
        target_view_z: float,
        deadline: float,
        enforce_vln_path_length: bool = True,
    ) -> dict[str, Any] | None:
        accepted: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        min_accepted = max(1, int(self.config.vln_pick_goal_min_accepted))
        for candidate_index, candidate in enumerate(candidates):
            if time.monotonic() >= deadline:
                break
            goal_xy = np.asarray(candidate["goal_xy"], dtype=float)[:2]
            backend = self._require_vln_traversability()
            final_yaw = float(
                candidate.get(
                    "robot_yaw",
                    self._target_facing_yaw(goal_xy, target_xy),
                )
            )
            path = backend.plan_path(
                start_xy,
                goal_xy,
                footprint_radius=footprint_radius,
                obstacle_clearance=float(
                    self.config.vln_traversability_obstacle_clearance_m
                ),
                max_expansions=int(self.config.vln_max_expansions),
                edge_step=float(self.config.vln_edge_step),
                shortcut_max_dist=float(self.config.vln_shortcut_max_dist),
                clearance_cost_weight=float(self.config.vln_clearance_cost_weight),
                preferred_clearance=float(self.config.vln_preferred_clearance_m),
                heuristic_weight=float(self.config.vln_heuristic_weight),
            )
            path_metrics = dict(backend.last_path_metrics)
            path_metrics["terminal_path_constraint"] = "none"
            if path is not None and bool(self.config.vln_diagonal_repair_enabled):
                path, diagonal_repair = self._vln_repair_diagonal_runs(path)
                path_metrics["galbot_diagonal_repair"] = diagonal_repair
            elif path is not None:
                path_metrics["galbot_diagonal_repair"] = {
                    "enabled": False,
                    "reason": "astranavsim_original_diagonal_centerline",
                }
            result: dict[str, Any] = {
                "candidate_index": int(candidate_index),
                "goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
                "source": candidate.get("source"),
            }
            if path is None:
                result.update(
                    {
                        "accepted": False,
                        "reason": "path",
                        "path_metrics": dict(path_metrics),
                    }
                )
                results.append(result)
                self.task_info["vln_pick_goal_candidate_results_last"] = list(
                    results
                )
                continue
            projection_ok, projection = self._vln_rectangle_path_projection_valid(
                path,
                final_yaw=final_yaw,
                start_yaw=start_yaw,
            )
            path_yaw: list[float] | None = None
            if not projection_ok and time.monotonic() < deadline:
                astra_path_metrics = dict(path_metrics)
                astra_projection = dict(projection)
                footprint_local = self._rectangle_perimeter_points_xy(
                    front=float(
                        self.config.no_far_spawn_wall_route_envelope_front
                    ),
                    back=float(
                        self.config.no_far_spawn_wall_route_envelope_back
                    ),
                    half_width=float(
                        self.config.no_far_spawn_wall_route_envelope_half_width
                    ),
                    step=float(
                        self.config.no_far_spawn_wall_route_envelope_step
                    ),
                )
                se2_path = (
                    backend.plan_path_se2_rectangle(
                        start_xy,
                        goal_xy,
                        footprint_local_xy=footprint_local,
                        final_yaw=final_yaw,
                        start_yaw=start_yaw,
                        max_expansions=max(
                            int(self.config.vln_max_expansions), 120000
                        ),
                        deadline=deadline,
                        clearance_cost_weight=float(
                            self.config.vln_clearance_cost_weight
                        ),
                        preferred_clearance=float(
                            self.config.vln_preferred_clearance_m
                        ),
                        heuristic_weight=float(
                            self.config.vln_se2_heuristic_weight
                        ),
                        max_omni_adjust_distance=float(
                            self.config.vln_se2_max_omni_adjust_distance_m
                        ),
                    )
                    if bool(self.config.vln_se2_fallback_enabled)
                    else None
                )
                se2_metrics = (
                    dict(backend.last_path_metrics)
                    if bool(self.config.vln_se2_fallback_enabled)
                    else {"enabled": False}
                )
                se2_projection: dict[str, Any] | None = None
                if se2_path is not None:
                    se2_path_yaw = getattr(backend, "last_se2_path_yaw", None)
                    se2_ok, se2_projection = (
                        self._vln_se2_pose_path_projection_valid(
                            se2_path,
                            se2_path_yaw,
                            final_yaw=final_yaw,
                            start_yaw=start_yaw,
                        )
                    )
                    if se2_ok:
                        path = se2_path
                        path_yaw = [float(value) for value in se2_path_yaw]
                        projection_ok = True
                        projection = dict(se2_projection)
                        projection["astra_primary_projection"] = astra_projection
                        projection["galbot_se2_fallback"] = True
                        path_metrics = se2_metrics
                        path_metrics["astra_primary"] = astra_path_metrics

                hybrid_path = None if projection_ok else backend.plan_path(
                    start_xy,
                    goal_xy,
                    footprint_radius=footprint_radius,
                    obstacle_clearance=float(
                        self.config.vln_traversability_obstacle_clearance_m
                    ),
                    max_expansions=int(self.config.vln_max_expansions),
                    edge_step=float(self.config.vln_edge_step),
                    shortcut_max_dist=float(self.config.vln_shortcut_max_dist),
                    clearance_cost_weight=float(self.config.vln_clearance_cost_weight),
                    preferred_clearance=float(self.config.vln_preferred_clearance_m),
                    heuristic_weight=float(self.config.vln_heuristic_weight),
                    require_mujoco_projection_clearance=True,
                )
                hybrid_metrics = (
                    {} if projection_ok else dict(backend.last_path_metrics)
                )
                if hybrid_path is not None and bool(
                    self.config.vln_diagonal_repair_enabled
                ):
                    hybrid_path, hybrid_repair = self._vln_repair_diagonal_runs(
                        hybrid_path
                    )
                    hybrid_metrics["galbot_diagonal_repair"] = hybrid_repair
                elif hybrid_path is not None:
                    hybrid_metrics["galbot_diagonal_repair"] = {
                        "enabled": False,
                        "reason": "astranavsim_original_diagonal_centerline",
                    }
                if hybrid_path is not None:
                    hybrid_ok, hybrid_projection = (
                        self._vln_rectangle_path_projection_valid(
                            hybrid_path,
                            final_yaw=final_yaw,
                            start_yaw=start_yaw,
                        )
                    )
                    if hybrid_ok:
                        path = hybrid_path
                        path_yaw = None
                        projection_ok = True
                        projection = dict(hybrid_projection)
                        projection["astra_primary_projection"] = astra_projection
                        projection["hybrid_mujoco_clearance_fallback"] = True
                        path_metrics = hybrid_metrics
                        path_metrics["astra_primary"] = astra_path_metrics
                if not projection_ok:
                    projection = dict(projection)
                    projection["galbot_se2_fallback"] = {
                        "path_metrics": se2_metrics,
                        "projection": se2_projection,
                    }
                    projection["hybrid_mujoco_clearance_fallback"] = {
                        "path_metrics": hybrid_metrics,
                    }
            # Preserve the contract in diagnostics even when a fallback
            # replaced the backend's metric dictionary.
            path_metrics["terminal_path_constraint"] = "none"
            if not projection_ok:
                result.update(
                    {
                        "accepted": False,
                        "reason": "robot_projection",
                        "projection": dict(projection),
                        "path_metrics": dict(path_metrics),
                    }
                )
                results.append(result)
                self.task_info["vln_pick_goal_candidate_results_last"] = list(
                    results
                )
                continue
            if enforce_vln_path_length:
                transition = self._split_route_at_first_visible_transition(
                    path,
                    target_xy=target_xy,
                    handoff_goal_xy=goal_xy,
                    target_view_z=target_view_z,
                )
            else:
                # This route already starts at the validated VLN handoff.
                # Requiring another distant/visible transition rejects nearby
                # grasp stands before their local motion can be checked.
                transition = (
                    [path[0]],
                    path,
                    {
                        "transition_xy": np.asarray(start_xy, dtype=float)[:2].tolist(),
                        "path_heading_rad": float(start_yaw if start_yaw is not None else final_yaw),
                        "source": "existing_vln_handoff",
                    },
                )
            if transition is None:
                result.update({"accepted": False, "reason": "transition"})
                results.append(result)
                self.task_info["vln_pick_goal_candidate_results_last"] = list(
                    results
                )
                continue
            long_route, short_pick_path, transition_metrics = transition
            vln_length = polyline_length(long_route)
            if (
                bool(enforce_vln_path_length)
                and vln_length > float(self.config.vln_max_path_length_m)
            ):
                result.update({"accepted": False, "reason": "vln_path_length"})
                results.append(result)
                self.task_info["vln_pick_goal_candidate_results_last"] = list(
                    results
                )
                continue
            route_metrics = self._vln_goal_route_metrics(
                path,
                start_xy=start_xy,
                target_xy=target_xy,
                goal_xy=goal_xy,
                final_yaw=final_yaw,
                route_yaw=path_yaw,
                path_metrics=path_metrics,
            )
            score = self._vln_goal_route_score(route_metrics)
            result.update(
                {
                    "accepted": True,
                    "score": float(score),
                    "route_metrics": route_metrics,
                }
            )
            results.append(result)
            accepted.append(
                {
                    "score": float(score),
                    "goal_xy": goal_xy,
                    "candidate": dict(candidate),
                    "path_metrics": dict(path_metrics),
                    "full_route": path,
                    "full_route_yaw": path_yaw,
                    "projection": projection,
                    "long_route": long_route,
                    "short_pick_path": short_pick_path,
                    "transition_metrics": transition_metrics,
                    "route_metrics": route_metrics,
                }
            )
            self.task_info["vln_pick_goal_candidate_results_last"] = list(results)
            if len(accepted) >= min_accepted:
                break
        if not accepted:
            return None
        accepted.sort(key=lambda item: float(item["score"]))
        selected = accepted[0]
        # Preserve score order all the way into the manipulation planner. It
        # evaluates the exact PickV0 knots, full-robot projection and grasp
        # reachability for each candidate from the measured hand-off pose.
        ordered_alternatives = list(accepted)
        selected["evaluated_count"] = len(results)
        selected["candidate_results"] = results
        selected["alternatives"] = ordered_alternatives
        selected["goal_sampling"] = {
            "mode": "deterministic_score_order",
            "accepted_count": int(len(accepted)),
            "selected_rank": 0,
            "ordered_scores": [float(item["score"]) for item in accepted],
        }
        return selected

    def _prepare_pick_neighbor_suffixes(
        self, *, primary, candidates, global_route, transition_xy,
        transition_yaw, target_xy, deadline,
    ):
        """Keep bounded alternatives reachable via this episode's VLN prefix.

        These are route-checked proposals, not complete manipulation proofs.
        At handoff each must pass the unchanged shared Pick planner and QC.
        No new global route or free local path search is introduced here.
        """
        cfg = self.config
        mode = cfg.vln_pick_neighbor_selection_mode
        if mode not in {"primary_neighborhood", "shared_prefix"}:
            raise ValueError(f"Unknown Pick neighbor selection mode: {mode}")
        shared_prefix = mode == "shared_prefix"
        seam = np.asarray(transition_xy, dtype=float)[:2]
        goal = np.asarray(primary["goal_xy"], dtype=float)[:2]
        primary_yaw = float(primary["candidate"]["robot_yaw"])
        primary_length = polyline_length(primary["full_route"])
        prefix = [np.asarray(p, dtype=float)[:2] for p in global_route]
        accepted, checked = [], []
        seen = set() if shared_prefix else {tuple(np.round([*goal, primary_yaw], 6))}
        candidates = [dict(c) for c in candidates]
        if shared_prefix:
            proposer = getattr(getattr(self, "agent", None), "_base_nav_start_side_goal_proposals", None)
            direct = []
            if callable(proposer):
                for proposal in proposer(
                    base_pos=np.asarray([*seam, _CHASSIS_Z]),
                    # This runs during target placement, before task_info has
                    # target_pos. These planar proposals do not use target z.
                    target_pos_world=np.asarray([*target_xy, 0.0], dtype=float),
                    placement_mode=str(self.task_info.get("target_placement_mode", "platform")),
                    info=self.task_info,
                ):
                    xy = np.asarray(proposal["final_base_pos"], dtype=float)[:2]
                    direct.append({
                        "goal_xy": xy.tolist(), "stand_xy": xy.tolist(),
                        "robot_yaw": float(proposal["final_yaw"]),
                        "distance": float(np.linalg.norm(xy - target_xy)),
                        "source": proposal["source"],
                    })
            candidates = [*direct, dict(primary["candidate"], goal_xy=goal.tolist()), *candidates]
        distance_range = getattr(getattr(self, "agent", None), "_base_nav_goal_dist_range", None)
        if callable(distance_range):
            # Stand sampling uses a coarse placement grid, whereas shared Pick
            # also uses the midpoint of its dynamic reachability range. Include
            # that existing distance on the same rays; the original neighbor
            # bounds and full SE(2)/Pick checks below still apply to every one.
            lo, hi = distance_range(
                placement_mode=str(self.task_info.get("target_placement_mode", "platform")),
                info=self.task_info,
            )
            radius = 0.5 * (lo + hi)
            for parent in list(candidates):
                xy = np.asarray(parent["goal_xy"], dtype=float)[:2]
                outward = xy - target_xy
                length = float(np.linalg.norm(outward))
                if length < 1e-6 or abs(length - radius) < 1e-5:
                    continue
                xy = target_xy + outward * (radius / length)
                yaw = float(parent.get("robot_yaw", self._target_facing_yaw(xy, target_xy)))
                delta = target_xy - xy
                c, s = np.cos(yaw), np.sin(yaw)
                candidates.append({
                    **parent, "goal_xy": xy.tolist(), "stand_xy": xy.tolist(),
                    "source": "shared_pick_distance_midpoint", "distance": radius,
                    "lateral": 0.0, "direction_xy": (outward / length).tolist(),
                    "target_base_xy": [float(c * delta[0] + s * delta[1]),
                                       float(-s * delta[0] + c * delta[1])],
                })
        # Use the candidates already generated with the actual episode start.
        for candidate in candidates:
            if time.monotonic() >= deadline:
                break
            xy = np.asarray(candidate["goal_xy"], dtype=float)[:2]
            yaw = float(candidate.get("robot_yaw", self._target_facing_yaw(xy, target_xy)))
            key = tuple(np.round([*xy, yaw], 6))
            if key in seen:
                continue
            seen.add(key)
            yaw_delta = abs((yaw - primary_yaw + np.pi) % (2 * np.pi) - np.pi)
            distance = float(np.linalg.norm(xy - seam))
            if ((not shared_prefix and (
                        np.linalg.norm(xy - goal) > cfg.vln_pick_neighbor_radius_m
                        or yaw_delta > np.deg2rad(cfg.vln_pick_neighbor_yaw_delta_deg)))
                    or distance > primary_length + cfg.vln_pick_neighbor_extra_path_m
                    or distance > cfg.vln_transition_target_distance_max
                    or np.dot(xy - target_xy, (seam if shared_prefix else goal) - target_xy) <= 0):
                continue
            # Continue from the same seam without a new turn/forward search.
            route = [seam, xy]
            route_yaw = [float(transition_yaw), float(transition_yaw) +
                         (yaw - transition_yaw + np.pi) % (2 * np.pi) - np.pi]
            valid, projection = self._vln_se2_pose_path_projection_valid(
                route, route_yaw, final_yaw=yaw, start_yaw=float(transition_yaw),
            )
            record = {"goal_xy": xy.tolist(), "yaw_rad": yaw, "source": candidate.get("source"),
                      "accepted": bool(valid), "projection": projection}
            checked.append(record)
            if not valid:
                continue
            # Whole-route score includes the real start and existing prefix;
            # candidates are never ranked by grasp IK or local distance alone.
            full_route = [*prefix, seam, xy]
            metrics = self._vln_goal_route_metrics(
                full_route, start_xy=prefix[0], target_xy=target_xy,
                goal_xy=xy, final_yaw=yaw,
            )
            score = self._vln_goal_route_score(metrics)
            alternative = {
                **primary, "candidate": {**candidate, "robot_yaw": yaw},
                "goal_xy": xy, "score": score, "full_route": route,
                "full_route_yaw": route_yaw, "short_pick_path": route,
                "transition_forward_route": route, "long_route": [seam],
                "projection": projection,
                "path_metrics": {"planner": "fixed_complete_route_suffix"},
                "route_metrics": metrics,
                "transition_metrics": {"path_heading_rad": transition_yaw,
                                       "handoff_goal_distance_m": distance},
            }
            accepted.append(self._vln_route_alternative_payload(alternative))
            record["whole_route_score"] = score
        accepted.sort(key=lambda item: item["score"])
        accepted = accepted[:max(0, int(cfg.vln_pick_neighbor_max_candidates)) + int(shared_prefix)]
        self.task_info["vln_pick_neighbor_proposals"] = {
            "source": "episode_start_candidates_with_shared_vln_prefix",
            "selection_mode": mode,
            "global_start_xy": prefix[0].tolist(),
            "global_prefix": self._xy_payload(prefix),
            "checked": checked, "retained_count": len(accepted),
            "ranked_goals": [{"goal_xy": item["goal_xy"], "score": item["score"],
                              "source": item["candidate"].get("source")} for item in accepted],
            "manipulation_validation": "deferred_to_shared_pick_at_handoff",
        }
        return accepted

    @staticmethod
    def _sample_near_optimal_goal_index(
        scores: list[float],
        *,
        rng: np.random.Generator,
        score_margin: float,
        temperature: float,
    ) -> tuple[int, int, list[float]]:
        """Sample a safe near-optimal goal without turning diversity into a gate."""

        if not scores:
            raise ValueError("scores must be non-empty")
        values = np.asarray(scores, dtype=float)
        best = float(np.min(values))
        eligible = np.flatnonzero(values <= best + max(float(score_margin), 0.0))
        if eligible.size <= 1 or float(temperature) <= 0.0:
            best_index = int(np.argmin(values))
            return int(eligible.size), best_index, [1.0]
        logits = -(values[eligible] - best) / max(float(temperature), 1e-6)
        weights = np.exp(logits - float(np.max(logits)))
        probabilities = weights / float(np.sum(weights))
        chosen_offset = int(rng.choice(eligible.size, p=probabilities))
        return (
            int(eligible.size),
            int(eligible[chosen_offset]),
            [float(value) for value in probabilities],
        )

    def _vln_route_alternative_payload(
        self,
        item: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "score": float(item["score"]),
            "goal_xy": self._xy_payload([item["goal_xy"]])[0],
            "candidate": dict(item["candidate"]),
            "path_metrics": dict(item.get("path_metrics") or {}),
            "full_route": self._xy_payload(item["full_route"]),
            "full_route_yaw": item.get("full_route_yaw"),
            "projection": dict(item["projection"]),
            "long_route": self._xy_payload(item["long_route"]),
            "short_pick_path": self._xy_payload(item["short_pick_path"]),
            "transition_forward_route": self._xy_payload(
                item.get("transition_forward_route", item["short_pick_path"])
            ),
            "transition_metrics": dict(item["transition_metrics"]),
            "route_metrics": dict(item["route_metrics"]),
        }

    def activate_vln_route_alternative(
        self,
        selected_path_xy: Any,
    ) -> bool:
        """Activate the planner-selected grasp-safe preset route."""
        selected = [np.asarray(point, dtype=float)[:2] for point in selected_path_xy]
        if len(selected) < 2:
            return False
        alternatives = getattr(self, "_vln_pick_goal_route_alternatives", [])
        match: dict[str, Any] | None = None
        for item in alternatives:
            route = [np.asarray(point, dtype=float)[:2] for point in item["full_route"]]
            if len(route) != len(selected):
                continue
            if all(
                float(np.linalg.norm(expected - actual)) <= 0.05
                for expected, actual in zip(route, selected, strict=True)
            ):
                match = item
                break
        if match is None:
            return False

        long_route = [np.asarray(point, dtype=float)[:2] for point in match["long_route"]]
        short_route = [
            np.asarray(point, dtype=float)[:2] for point in match["short_pick_path"]
        ]
        full_route = [np.asarray(point, dtype=float)[:2] for point in match["full_route"]]
        transition_xy = long_route[-1]
        target_xy = np.asarray(self.task_info["target_pos"], dtype=float)[:2]
        self._vln_route_xy = self._xy_payload(long_route)
        self._vln_transition_xy = [float(transition_xy[0]), float(transition_xy[1])]
        self._vln_pick_route_xy = self._xy_payload(short_route)
        transition_forward_route = self._xy_payload(
            match.get("transition_forward_route", short_route)
        )
        self._validated_nav_path_xy = self._xy_payload(full_route)
        self._validated_nav_goal_xy = list(match["goal_xy"])
        self.task_info.update(
            {
                "vln_route_xy": self._vln_route_xy,
                "vln_route_length_m": float(polyline_length(long_route)),
                "vln_transition_xy": self._vln_transition_xy,
                "vln_transition_target_distance_m": float(
                    np.linalg.norm(transition_xy - target_xy)
                ),
                "vln_transition_pick_goal_distance_m": float(
                    match["transition_metrics"]["handoff_goal_distance_m"]
                ),
                "vln_transition_target_visible": True,
                "vln_transition_visibility": dict(match["transition_metrics"]),
                "vln_transition_path_progress_m": match["transition_metrics"][
                    "path_progress_m"
                ],
                "vln_transition_path_heading_rad": match["transition_metrics"][
                    "path_heading_rad"
                ],
                "vln_pick_route_xy": self._vln_pick_route_xy,
                "vln_transition_forward_route_xy": transition_forward_route,
                "vln_full_route_xy": self._validated_nav_path_xy,
                "vln_full_route_yaw_rad": match.get("full_route_yaw"),
                "vln_full_route_robot_projection": dict(match["projection"]),
                "vln_pick_goal_selected": dict(match["candidate"]),
                "vln_pick_goal_route_score": float(match["score"]),
                "vln_pick_goal_route_metrics": dict(match["route_metrics"]),
                "vln_global_planner": dict(match.get("path_metrics") or {}),
                "vln_pick_goal_route_selected_by_planner": True,
            }
        )
        self._refresh_episode_annotations()
        return True

    @staticmethod
    def _target_facing_yaw(goal_xy: np.ndarray, target_xy: np.ndarray) -> float:
        delta = np.asarray(target_xy, dtype=float)[:2] - np.asarray(
            goal_xy,
            dtype=float,
        )[:2]
        return float(np.arctan2(delta[1], delta[0]))

    def _vln_goal_route_metrics(
        self,
        route: Any,
        *,
        start_xy: np.ndarray,
        target_xy: np.ndarray,
        goal_xy: np.ndarray,
        final_yaw: float,
        route_yaw: Any | None = None,
        path_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        points = [np.asarray(point, dtype=float)[:2] for point in route]
        headings: list[float] = []
        for src, dst in zip(points, points[1:]):
            delta = dst - src
            if float(np.linalg.norm(delta)) > 1e-9:
                headings.append(float(np.arctan2(delta[1], delta[0])))
        yaw_values = (
            [float(value) for value in route_yaw]
            if route_yaw is not None
            else []
        )
        use_se2_yaw = (
            len(yaw_values) == len(points)
            and bool(yaw_values)
            and bool(np.all(np.isfinite(yaw_values)))
        )
        orientation_values = yaw_values if use_se2_yaw else headings
        turn_sum = sum(
            abs(
                float(
                    (current - previous + np.pi)
                    % (2.0 * np.pi)
                    - np.pi
                )
            )
            for previous, current in zip(
                orientation_values,
                orientation_values[1:],
            )
        )
        terminal_turn = (
            abs(
                float(
                    (final_yaw - orientation_values[-1] + np.pi)
                    % (2.0 * np.pi)
                    - np.pi
                )
            )
            if orientation_values
            else 0.0
        )
        path_length = polyline_length(points)
        lookback = max(
            0.0,
            float(self.config.vln_goal_arrival_front_lookback_m),
        )
        approach_point = points[-1].copy()
        remaining = lookback
        for start, end in reversed(list(zip(points, points[1:]))):
            segment = end - start
            length = float(np.linalg.norm(segment))
            if length <= 1e-9:
                continue
            if length >= remaining:
                approach_point = end - segment * (remaining / length)
                break
            remaining -= length
            approach_point = start.copy()
        arrival_delta = points[-1] - approach_point
        if float(np.linalg.norm(arrival_delta)) > 1e-9:
            arrival_heading = float(np.arctan2(arrival_delta[1], arrival_delta[0]))
            target_from_approach = np.asarray(target_xy, dtype=float)[:2] - approach_point
            target_heading = float(
                np.arctan2(target_from_approach[1], target_from_approach[0])
            )
            arrival_front_error = abs(
                float(
                    (target_heading - arrival_heading + np.pi)
                    % (2.0 * np.pi)
                    - np.pi
                )
            )
        else:
            arrival_heading = float(final_yaw)
            arrival_front_error = 0.0
        direct_distance = float(
            np.linalg.norm(
                np.asarray(goal_xy, dtype=float)[:2]
                - np.asarray(start_xy, dtype=float)[:2]
            )
        )
        raw_clearance = (path_metrics or {}).get("mean_clearance")
        mean_clearance = (
            float(raw_clearance) if raw_clearance is not None else None
        )
        return {
            "path_length_m": float(path_length),
            "direct_distance_m": float(direct_distance),
            "detour_m": float(max(0.0, path_length - direct_distance)),
            "turn_sum_rad": float(turn_sum),
            "terminal_turn_rad": float(terminal_turn),
            "arrival_front_error_rad": float(arrival_front_error),
            "arrival_heading_rad": float(arrival_heading),
            "arrival_front_lookback_m": float(lookback),
            "arrival_approach_xy": [
                float(approach_point[0]),
                float(approach_point[1]),
            ],
            "orientation_metric_source": (
                "se2_route_yaw" if use_se2_yaw else "xy_path_tangent"
            ),
            "mean_clearance_m": mean_clearance,
            "grasp_distance_m": float(
                np.linalg.norm(
                    np.asarray(goal_xy, dtype=float)[:2]
                    - np.asarray(target_xy, dtype=float)[:2]
                )
            ),
        }

    def _vln_goal_route_score(self, metrics: dict[str, Any]) -> float:
        clearance = metrics.get("mean_clearance_m")
        clearance_deficit = (
            max(0.0, float(self.config.vln_preferred_clearance_m) - float(clearance))
            if clearance is not None
            else 0.0
        )
        return float(
            float(metrics["path_length_m"] or 0.0)
            + float(self.config.vln_goal_detour_weight)
            * float(metrics["detour_m"] or 0.0)
            + float(self.config.vln_goal_turn_weight)
            * float(metrics["turn_sum_rad"] or 0.0)
            + float(self.config.vln_goal_terminal_turn_weight)
            * float(metrics["terminal_turn_rad"] or 0.0)
            + float(self.config.vln_goal_arrival_front_weight)
            * float(metrics.get("arrival_front_error_rad") or 0.0)
            + float(self.config.vln_goal_clearance_weight) * clearance_deficit
            + float(self.config.vln_goal_grasp_distance_weight)
            * abs(
                float(metrics.get("grasp_distance_m") or 0.0)
                - self._vln_preferred_grasp_distance()
            )
        )

    def _vln_transition_pose_precheck(self, xy, yaw):
        """Optional task-specific handoff check during the existing route scan."""
        return True, {"enabled": False}

    def _split_route_at_first_visible_transition(
        self,
        route: Any,
        *,
        target_xy: np.ndarray,
        handoff_goal_xy: np.ndarray | None = None,
        target_view_z: float | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]] | None:
        points = [np.asarray(point, dtype=float)[:2] for point in route]
        if len(points) < 2:
            return None
        # The configured hand-off range describes how much local navigation
        # remains, not robot-to-object distance.  Measuring against the object
        # can put the chassis inside the legal manipulation stand radius and
        # necessarily creates a reverse/loop when PickV0 takes over.
        handoff_goal = (
            np.asarray(handoff_goal_xy, dtype=float)[:2]
            if handoff_goal_xy is not None
            else np.asarray(target_xy, dtype=float)[:2]
        )
        max_distance = float(self.config.vln_transition_target_distance_max)
        min_distance = float(self.config.vln_transition_target_distance_min)
        scan_step = max(float(self.config.vln_transition_scan_step_m), 1e-3)
        heading_half = float(
            np.deg2rad(self.config.vln_transition_heading_half_angle_deg)
        )
        alignment_enabled = bool(
            self.config.vln_transition_in_place_alignment_enabled
        )
        alignment_max_turn = float(
            np.deg2rad(
                self.config.vln_transition_in_place_alignment_max_turn_deg
            )
        )
        progress = 0.0
        previous_scan: dict[str, Any] | None = None
        for edge_index, (edge_start, edge_end) in enumerate(
            zip(points, points[1:])
        ):
            delta = edge_end - edge_start
            edge_length = float(np.linalg.norm(delta))
            if edge_length <= 1e-9:
                continue
            heading = float(np.arctan2(delta[1], delta[0]))
            sample_count = max(1, int(np.ceil(edge_length / scan_step)))
            for sample_index in range(1, sample_count + 1):
                alpha = float(sample_index) / float(sample_count)
                point = edge_start + alpha * delta
                target_delta = target_xy[:2] - point
                target_distance = float(np.linalg.norm(target_delta))
                handoff_goal_distance = float(np.linalg.norm(handoff_goal - point))
                current_scan: dict[str, Any] = {
                    "xy": [float(point[0]), float(point[1])],
                    "target_distance_m": target_distance,
                    "handoff_goal_distance_m": handoff_goal_distance,
                    "path_progress_m": float(progress + alpha * edge_length),
                }
                if (
                    handoff_goal_distance > max_distance
                    or handoff_goal_distance < min_distance
                ):
                    current_scan["rejection_reason"] = "handoff_goal_distance"
                    previous_scan = current_scan
                    continue
                target_heading = float(
                    np.arctan2(target_delta[1], target_delta[0])
                )
                heading_error = float(
                    abs(
                        (target_heading - heading + np.pi)
                        % (2.0 * np.pi)
                        - np.pi
                    )
                )
                visible, visibility = self._vln_target_visible(
                    point,
                    target_xy,
                    target_view_z=target_view_z,
                )
                if not visible:
                    current_scan.update(
                        {
                            "rejection_reason": "target_occluded",
                            "visibility": visibility,
                        }
                    )
                    previous_scan = current_scan
                    continue
                if heading_error > heading_half and (
                    not alignment_enabled
                    or heading_error > alignment_max_turn + 1e-9
                ):
                    current_scan.update(
                        {
                            "rejection_reason": (
                                "handoff_alignment_disabled"
                                if not alignment_enabled
                                else "handoff_alignment_turn_too_large"
                            ),
                            "heading_error_deg": float(
                                np.rad2deg(heading_error)
                            ),
                            "alignment_max_turn_deg": float(
                                self.config.vln_transition_in_place_alignment_max_turn_deg
                            ),
                            "visibility": visibility,
                        }
                    )
                    previous_scan = current_scan
                    continue
                pose_ok, pose_report = self._vln_transition_pose_precheck(
                    point, target_heading if heading_error > heading_half else heading
                )
                if not pose_ok:
                    current_scan.update(
                        rejection_reason="handoff_pose_precheck",
                        handoff_pose_precheck=pose_report,
                    )
                    previous_scan = current_scan
                    continue
                prefix = [*points[: edge_index + 1], point.copy()]
                suffix = [point.copy(), edge_end.copy(), *points[edge_index + 2 :]]
                prefix = concatenate_paths(prefix)
                suffix = concatenate_paths(suffix)
                metrics = dict(visibility)
                if pose_report.get("enabled"):
                    metrics["handoff_pose_precheck"] = pose_report
                metrics.update(
                    {
                        "path_progress_m": float(progress + alpha * edge_length),
                        "path_heading_rad": heading,
                        "controller_heading_rad": (
                            target_heading if self.config.vln_handoff_target_bearing_enabled else heading
                        ),
                        "target_heading_rad": target_heading,
                        "target_distance_m": target_distance,
                        "handoff_goal_distance_m": handoff_goal_distance,
                        "heading_error_deg": float(np.rad2deg(heading_error)),
                        "arrival_heading_satisfied": bool(
                            heading_error <= heading_half
                        ),
                        "handoff_alignment_required": bool(
                            heading_error > heading_half
                        ),
                        "handoff_alignment_yaw_rad": target_heading,
                        "handoff_alignment_delta_rad": float(
                            (target_heading - heading + np.pi)
                            % (2.0 * np.pi)
                            - np.pi
                        ),
                        "edge_index": int(edge_index),
                        "edge_alpha": alpha,
                        "first_valid_on_route": True,
                        "previous_scan": previous_scan,
                    }
                )
                return prefix, suffix, metrics
            progress += edge_length
        return None

    def _sample_vln_start_candidates(
        self,
        *,
        target_xy: np.ndarray,
        goal_anchor_xy: np.ndarray,
        goal_anchor_candidates_xy: list[np.ndarray] | None = None,
        placement_mode: str,
        deadline: float,
    ) -> list[np.ndarray]:
        radius = max(
            float(self.config.vln_hard_clearance_m),
            float(self.config.vln_route_footprint_radius_m),
            float(
                self._mode_footprint_radius.get(
                    placement_mode,
                    self.config.furniture_footprint_radius,
                )
            ),
        )
        if time.monotonic() >= deadline:
            return []
        backend = self._require_vln_traversability()
        anchor_points = (
            [np.asarray(point, dtype=float)[:2] for point in goal_anchor_candidates_xy]
            if goal_anchor_candidates_xy
            else [np.asarray(goal_anchor_xy, dtype=float)[:2]]
        )
        allowed_components, component_metrics = backend.component_ids_at_points(
            anchor_points,
            footprint_radius=radius,
            obstacle_clearance=float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
        )
        component_metrics["filter_source"] = (
            "direction_diverse_validated_pick_stand_anchors"
        )
        component_metrics["anchor_count"] = int(len(anchor_points))
        self.task_info["vln_start_component_filter"] = component_metrics
        if not allowed_components:
            return []
        forced_start = self.config.vln_debug_forced_start_xy
        if forced_start is not None:
            point = np.asarray(forced_start, dtype=float)
            if point.shape != (2,) or not bool(np.all(np.isfinite(point))):
                return []
            self.task_info["vln_start_sampling_clearance"] = {
                "source": "debug_forced_start_xy",
                "candidate_count": 1,
                "forced_start_xy": [float(point[0]), float(point[1])],
            }
            return [point]
        candidate_count = max(1, int(self.config.vln_candidate_samples))
        # Use one explicit distance contract for every episode.  Keep the old
        # config fields serializable for backward compatibility, but do not let
        # them silently turn a >=3 m request into a >=6 m request.
        distance_min = float(self.config.vln_start_target_distance_min)
        preferred_fraction = float(
            np.clip(self.config.vln_start_preferred_clearance_fraction, 0.0, 1.0)
        )
        preferred_count = int(round(candidate_count * preferred_fraction))
        hard_count = candidate_count - preferred_count
        sampling_kwargs = {
            "footprint_radius": radius,
            "obstacle_clearance": float(
                self.config.vln_traversability_obstacle_clearance_m
            ),
            "target_xy": np.asarray(target_xy, dtype=float)[:2],
            "distance_min": distance_min,
            "distance_max": float(self.config.vln_start_target_distance_max),
            "spacing": max(float(self.config.vln_candidate_spacing_m), 1e-3),
            "allowed_component_ids": allowed_components,
        }
        preferred_candidates = (
            backend.sample_positions(
                self._rng,
                count=preferred_count,
                preferred_clearance=float(self.config.vln_preferred_clearance_m),
                **sampling_kwargs,
            )
            if preferred_count > 0
            else []
        )
        # Ask for a full-sized hard-clearance pool before deduplication because
        # some of these cells may share a spacing bucket with preferred cells.
        hard_candidates = (
            backend.sample_positions(
                self._rng,
                count=candidate_count,
                preferred_clearance=None,
                **sampling_kwargs,
            )
            if hard_count > 0 or not preferred_candidates
            else []
        )
        spacing = max(float(self.config.vln_candidate_spacing_m), 1e-3)
        candidates = list(preferred_candidates)
        used_buckets = {
            tuple(np.floor(np.asarray(point, dtype=float)[:2] / spacing).astype(int))
            for point in candidates
        }
        selected_hard_count = 0
        hard_target_count = hard_count if preferred_candidates else candidate_count
        for point in hard_candidates:
            bucket = tuple(
                np.floor(np.asarray(point, dtype=float)[:2] / spacing).astype(int)
            )
            if bucket in used_buckets:
                continue
            used_buckets.add(bucket)
            candidates.append(point)
            selected_hard_count += 1
            if selected_hard_count >= hard_target_count:
                break
        self.task_info["vln_start_sampling_clearance"] = {
            "distance_pool": "uniform_configured_minimum",
            "distance_min_m": float(distance_min),
            "broad_distance_sampling_fraction": 1.0,
            "preferred_clearance_m": float(
                self.config.vln_preferred_clearance_m
            ),
            "preferred_fraction": preferred_fraction,
            "preferred_candidate_count": int(len(preferred_candidates)),
            "hard_candidate_count": int(selected_hard_count),
            "fallback_to_hard_clearance": bool(
                not preferred_candidates and bool(hard_candidates)
            ),
            "candidate_count": int(len(candidates)),
        }
        candidates, stratified_metrics = self._stratified_start_candidate_order(
            candidates,
            target_xy=np.asarray(target_xy, dtype=float)[:2],
        )
        self.task_info["vln_start_sampling_stratification"] = stratified_metrics
        return candidates

    def _stratified_start_candidate_order(
        self,
        candidates: list[np.ndarray],
        *,
        target_xy: np.ndarray,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        """Randomize over polar regions, not in proportion to free-cell area."""

        if not candidates:
            return [], {
                "enabled": bool(
                    self.config.vln_start_stratified_sampling_enabled
                ),
                "region_count": 0,
            }
        if not bool(self.config.vln_start_stratified_sampling_enabled):
            order = self._rng.permutation(len(candidates))
            return [candidates[int(index)] for index in order], {
                "enabled": False,
                "mode": "free_space_proportional",
                "region_count": 1,
                "candidate_count": int(len(candidates)),
            }
        fraction = float(
            np.clip(self.config.vln_start_stratified_sampling_fraction, 0.0, 1.0)
        )
        if float(self._rng.random()) >= fraction:
            order = self._rng.permutation(len(candidates))
            return [candidates[int(index)] for index in order], {
                "enabled": True,
                "mode": "free_space_proportional_mixture_component",
                "stratified_sampling_fraction": fraction,
                "region_count": 1,
                "candidate_count": int(len(candidates)),
            }
        angular_bins = max(1, int(self.config.vln_start_angular_bins))
        radial_bin_m = max(float(self.config.vln_start_radial_bin_m), 1e-3)
        target = np.asarray(target_xy, dtype=float)[:2]
        regions: dict[tuple[int, int], list[np.ndarray]] = {}
        for candidate in candidates:
            delta = np.asarray(candidate, dtype=float)[:2] - target
            angle = float(np.arctan2(delta[1], delta[0])) % (2.0 * np.pi)
            angle_bin = min(
                angular_bins - 1,
                int(np.floor(angle * angular_bins / (2.0 * np.pi))),
            )
            radial_bin = int(np.floor(float(np.linalg.norm(delta)) / radial_bin_m))
            regions.setdefault((angle_bin, radial_bin), []).append(candidate)
        region_keys = list(regions)
        key_order = self._rng.permutation(len(region_keys))
        region_keys = [region_keys[int(index)] for index in key_order]
        for key in region_keys:
            values = regions[key]
            order = self._rng.permutation(len(values))
            regions[key] = [values[int(index)] for index in order]
        ordered: list[np.ndarray] = []
        offset = 0
        while len(ordered) < len(candidates):
            added = False
            for key in region_keys:
                values = regions[key]
                if offset < len(values):
                    ordered.append(values[offset])
                    added = True
            if not added:
                break
            offset += 1
        return ordered, {
            "enabled": True,
            "mode": "target_relative_region_balanced_mixture_component",
            "stratified_sampling_fraction": fraction,
            "candidate_count": int(len(candidates)),
            "region_count": int(len(regions)),
            "angular_bins": int(angular_bins),
            "radial_bin_m": float(radial_bin_m),
            "region_candidate_counts": {
                f"angle_{key[0]}_radial_{key[1]}": int(len(regions[key]))
                for key in region_keys
            },
        }

    def on_step(
        self,
        obs: dict[str, Any],
        info: dict[str, Any],
        *,
        action: Any = None,
        reward: float | None = None,
        terminated: bool | None = None,
        truncated: bool | None = None,
    ) -> tuple[float, bool, bool]:
        reward_value, terminated_value, truncated_value = super().on_step(
            obs,
            info,
            action=action,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        if (
            self.task_info.get("episode_variant") == "recovery"
            or self.task_info.get("vln_route_valid") is True
        ):
            return reward_value, terminated_value, truncated_value
        failure_category = str(
            self.task_info.get("vln_sampling_failure_category")
            or "vln_route_sampling_failed"
        )
        self.task_info.update(
            {
                "success": False,
                "failure_reason": failure_category,
                failure_category: True,
            }
        )
        return min(float(reward_value), -1.0), False, True

    def _vln_instruction_descriptions(self) -> tuple[str, str]:
        target_description = str(
            self.task_info.get("target_language_description")
            or self.task_info.get("target_name")
            or self.task_info.get("target_category")
            or "target object"
        ).replace("_", " ")
        platform_description = str(
            self.task_info.get("platform_name") or "platform"
        ).replace("_", " ")
        return target_description, platform_description

    def _vln_instruction_initial_yaw(self) -> float | None:
        return None

    def _refresh_episode_annotations(self) -> None:
        super()._refresh_episode_annotations()
        pick_instruction = str(self.task_info.get("language_instruction") or "")
        target_description, platform_description = self._vln_instruction_descriptions()
        segments = route_motion_segments(
            self._vln_route_xy or [],
            initial_yaw=self._vln_instruction_initial_yaw(),
            min_forward_m=float(self.config.vln_instruction_min_forward_m),
            turn_threshold_deg=float(
                self.config.vln_instruction_turn_threshold_deg
            ),
        )
        steps = template_step_instructions(
            segments,
            target_description=target_description,
            platform_description=platform_description,
        )
        combined = combined_vln_pick_instruction(
            steps,
            pick_instruction=pick_instruction,
        )
        self.task_info.update(
            {
                "task_type": self.name,
                "pick_instruction": pick_instruction,
                "vln_instruction_source": "route_template",
                "vln_instruction_steps": steps,
                "vln_motion_segments": [segment.as_dict() for segment in segments],
                "language_instruction": combined or pick_instruction,
                "language_instruction_zh": None,
                "preserve_recorded_instruction": True,
            }
        )
        self.metadata["description"] = self.task_info["language_instruction"]

    def _append_episode_init_metric(self) -> None:
        from long_horizon_vla.utils.momanip_single_clean_benchmark import metric_fields
        annotation = self._recovery_annotation()
        if annotation["episode_variant"] == "recovery":
            # The parent snapshot carries the full clean instruction. Recovery
            # starts beside the target, so only its pick suffix is executable.
            self.task_info["source_language_instruction"] = self.task_info.get(
                "language_instruction"
            )
            pick_instruction = str(self.task_info.get("pick_instruction") or "")
            if not pick_instruction:
                raise ValueError("VLN recovery is missing its source pick instruction")
            self.task_info["language_instruction"] = pick_instruction
            self.task_info["language_instruction_zh"] = None
            for key in list(self.task_info):
                if key.startswith("vln_") or key.startswith("online_pick_approach_"):
                    self.task_info.pop(key, None)
            self.task_info["vln_navigation_stage"] = "pick_recovery"
            self.task_info["preserve_recorded_instruction"] = True
            self.metadata["description"] = pick_instruction
        self.task_info.update(annotation)
        self.append_metric_line(
            {
                "event": "episode_init",
                **metric_fields(),
                **annotation,
                "source_language_instruction": self.task_info.get(
                    "source_language_instruction"
                ),
                "task_type": self.name,
                "scene_id": self.task_info.get("scene_id"),
                "platform_id": self.task_info.get("platform_id"),
                "platform_name": self.task_info.get("platform_name"),
                "active_platform": self.task_info.get("active_platform"),
                "target_placement_mode": self.task_info.get("target_placement_mode"),
                "target_object_id": self.task_info.get("target_object_id"),
                "target_category": self.task_info.get("target_category"),
                "target_name": self.task_info.get("target_name"),
                "target_language_description": self.task_info.get(
                    "target_language_description"
                ),
                "target_color": self.task_info.get("target_color"),
                "language_instruction": self.task_info.get("language_instruction"),
                "pick_instruction": self.task_info.get("pick_instruction"),
                "vln_instruction_source": self.task_info.get(
                    "vln_instruction_source"
                ),
                "vln_instruction_steps": self.task_info.get("vln_instruction_steps"),
                "vln_motion_segments": self.task_info.get("vln_motion_segments"),
                "vln_route_xy": self.task_info.get("vln_route_xy"),
                "vln_spawn_turn": self.task_info.get("vln_spawn_turn"),
                "vln_route_length_m": self.task_info.get("vln_route_length_m"),
                "vln_start_target_distance_m": self.task_info.get("vln_start_target_distance_m"),
                "vln_transition_xy": self.task_info.get("vln_transition_xy"),
                "vln_transition_target_distance_m": self.task_info.get(
                    "vln_transition_target_distance_m"
                ),
                "vln_transition_target_visible": self.task_info.get(
                    "vln_transition_target_visible"
                ),
                "vln_transition_visibility": self.task_info.get(
                    "vln_transition_visibility"
                ),
                "vln_transition_handoff_alignment": self.task_info.get(
                    "vln_transition_handoff_alignment"
                ),
                "vln_transition_handoff_mode": self.task_info.get(
                    "vln_transition_handoff_mode"
                ),
                "vln_pick_route_xy": self.task_info.get("vln_pick_route_xy"),
                "vln_full_route_xy": self.task_info.get("vln_full_route_xy"),
                "preserve_recorded_instruction": True,
                "used_arm": self.task_info.get("used_arm"),
                "robot_initial_distance_to_target": self.task_info.get(
                    "robot_initial_distance_to_target"
                ),
                "objects": self.task_info.get("objects", []),
            }
        )

    @staticmethod
    def _xy_payload(points: Any) -> list[list[float]]:
        return [
            [
                float(np.asarray(point, dtype=float)[0]),
                float(np.asarray(point, dtype=float)[1]),
            ]
            for point in points
        ]


__all__ = ["MomanipVLNPickV0Task", "MomanipVLNPickV0TaskConfig"]
