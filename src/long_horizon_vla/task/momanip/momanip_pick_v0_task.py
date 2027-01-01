from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from long_horizon_vla.solver import matrix_to_quat, quat_to_matrix
from long_horizon_vla.task.common.furniture_surface_sampler import FurnitureSurface, local_surface_world_z
from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.common.robot_constants import RIGHT_ARM_REST_POS_IN_BASE
from long_horizon_vla.utils.momanip_eef_rest import V149_COMPACT_TARGET
from long_horizon_vla.task.momanip.base_pick_task import (
    _CHASSIS_Z,
    _PLACEMENT_FLOOR,
    MomanipBasePickTask,
    MomanipBasePickTaskConfig,
    _sample_position_in_sector,
    _yaw_to_quat_xyzw,
)
from long_horizon_vla.runtime.pick_success import MAX_GRASP_TRANSLATION_M, StableGrasp
from long_horizon_vla.runtime.contact_params import TargetContactParamManager
from long_horizon_vla.task.momanip.grasp_execution import monitors_post_lift_loss
from long_horizon_vla.task.momanip.scene_config import (
    MOMANIP_NAVMESH_OBJ_PATH,
    MOMANIP_SCENE_OBSTACLE_AABBS_PATH,
    MomanipObjectSpec,
    MomanipPlatformSpec,
    default_object_specs,
    default_platform_specs,
    default_platform_surfaces,
)
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state

_PLATFORM_ZH = {
    "floor": "地面",
    "sofa": "沙发",
    "tea_table": "茶几",
}

_CLOSED_LOOP_SUCCESS_MODE_LEGACY = "legacy_joint_reset"
_CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE = "eef_stable_hold"
_CLOSED_LOOP_SUCCESS_MODES = {
    _CLOSED_LOOP_SUCCESS_MODE_LEGACY,
    _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE,
}
CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES = {
    "legacy": (
        0.36352104,
        -0.24332581,
        0.38304183,
    ),
    "v125": RIGHT_ARM_REST_POS_IN_BASE,
    "v149_compact": V149_COMPACT_TARGET,
}
DEFAULT_CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILE = "legacy"


@dataclass
class MomanipPickV0TaskConfig(MomanipBasePickTaskConfig):
    """Config for momanip_pick_v0.

    Defaults intentionally reuse the current available scene assets so this task
    is runnable today. The object/platform fields are config driven, so later
    household scenes can be plugged in without changing this task boundary.
    """

    scene_id: str = "momanip_pick_v0_scene"
    arm: str = "right"
    navmesh_path: str | Path | None = None
    object_specs: list[MomanipObjectSpec] = field(default_factory=default_object_specs)
    # Assets Lab N3 occluders are loaded into the world but are never target
    # candidates.  They live outside the configured object registry.
    external_object_specs: list[MomanipObjectSpec] = field(default_factory=list)
    platform_specs: list[MomanipPlatformSpec] = field(
        default_factory=lambda: list(default_platform_specs())
    )
    furniture_surfaces: list[FurnitureSurface] = field(
        default_factory=default_platform_surfaces
    )

    # Near-target sampling parameters are still used to choose target/platform
    # placements, but robot spawn can be moved farther away by far_spawn_*.
    target_radius_min: float = 1.0
    target_radius_max: float = 3.0
    furniture_robot_dist_min: float = 1.0
    furniture_robot_dist_max: float = 3.0
    front_furniture_robot_dist_min: float = 1.0
    front_furniture_robot_dist_max: float = 3.0
    max_target_reachable_radius: float = 3.0
    furniture_front_yaw_half_angle: float = 0.7853981633974483  # 45 deg
    far_spawn_enabled: bool = True
    far_spawn_distance_min: float = 3.0
    far_spawn_distance_max: float = 8.0
    far_spawn_max_attempts: int = 256

    # Prefer tabletop/platform samples for the new data task. The order is
    # [floor, *furniture_surfaces].
    placement_weights: list[float] = field(default_factory=lambda: [0.0, 0.35, 0.65])

    # One distractor is currently supported by the P0 reset contract.
    distractor_enabled: bool = False
    distractor_on_same_platform: bool = True
    distractor_min_separation: float = 0.18
    distractor_platform_retries: int = 20
    # In this task, furniture_drop_offset is interpreted as object bottom
    # clearance above the platform surface, not raw body-origin z offset.
    furniture_drop_offset: float = 0.03
    validate_initial_nav_path: bool = True
    nav_path_validation_retries: int = 24
    nav_path_validation_goal_attempts: int = 12
    nav_path_validation_timeout_s: float = 6.0
    nav_path_validation_goal_dist_min: float = 0.6
    nav_path_validation_goal_dist_max: float = 0.7
    nav_path_validation_platform_goal_dist_min: float = 0.80
    nav_path_validation_platform_goal_dist_max: float = 1.00
    nav_path_validation_goal_angle_half: float = 3.141592653589793
    nav_path_validation_platform_goal_angle_half: float = 1.0471975511965976
    nav_path_validation_grid_res: float = 0.25
    nav_path_validation_padding: float = 8.0
    nav_path_validation_max_expansions: int = 20000
    no_far_spawn_require_platform_visibility: bool = True
    no_far_spawn_visibility_retries: int = 64
    no_far_spawn_visibility_sample_step: float = 0.05
    no_far_spawn_visibility_obstacle_clearance: float = 0.01
    no_far_spawn_wall_route_validation: bool = True
    no_far_spawn_wall_stand_fallback: bool = True
    no_far_spawn_wall_route_grid_res: float = 0.15
    no_far_spawn_wall_route_footprint_radius: float = 0.30
    no_far_spawn_wall_route_envelope_front: float = 0.36
    no_far_spawn_wall_route_envelope_back: float = 0.28
    no_far_spawn_wall_route_envelope_half_width: float = 0.30
    no_far_spawn_wall_route_envelope_step: float = 0.12
    no_far_spawn_wall_route_sample_step: float = 0.10
    no_far_spawn_wall_route_clearance_margin: float = 0.01
    no_far_spawn_wall_route_max_expansions: int = 20000
    no_far_spawn_platform_initial_target_dist_min: float = 1.15
    no_far_spawn_platform_fallback_target_dist: float = 1.25
    platform_support_xy_tolerance: float = 0.08
    platform_support_z_tolerance: float = 0.04
    platform_support_pre_ready_fall_tolerance: float = 0.20
    lift_success_height: float = 0.08
    lift_success_hold_steps: int = 5
    plan_exhausted_failure_enabled: bool = True
    plan_exhausted_failure_hold_steps: int = 8
    platform_spawn_z: float = 0.02
    platform_spawn_footprint_radius: float = 0.8
    platform_open_spawn_center_proposals: bool = False
    platform_open_spawn_region_balanced_proposals: bool = False
    platform_region_asset_sampling_enabled: bool = False
    platform_wall_spawn_enabled: bool = True
    platform_wall_spawn_prob: float = 0.7
    platform_wall_spawn_max_attempts: int = 256
    platform_wall_spawn_center_radius: float = 0.08
    platform_wall_spawn_wall_probe_distance: float = 0.12
    platform_wall_spawn_wall_probe_radius: float = 0.03
    platform_wall_spawn_robot_radius: float = 0.3
    platform_wall_spawn_approach_distance: float = 0.85
    platform_wall_spawn_approach_clearance: float = 0.02
    platform_wall_spawn_stand_distances: tuple[float, ...] = (0.74, 0.9, 1.05)
    platform_wall_spawn_lateral_offsets: tuple[float, ...] = (0.0, -0.25, 0.25)
    platform_wall_spawn_min_valid_stand_offsets: int = 2
    platform_wall_spawn_robot_envelope_front: float = 0.48
    platform_wall_spawn_robot_envelope_back: float = 0.38
    platform_wall_spawn_robot_envelope_half_width: float = 0.55
    platform_wall_spawn_front_band_ratio: float = 0.65
    platform_wall_spawn_target_access_min_ratio: float = 0.45
    platform_wall_spawn_target_access_max_ratio: float = 0.85
    platform_wall_spawn_target_reachability_validation: bool = True
    platform_wall_spawn_target_stand_distances: tuple[float, ...] = (
        0.72,
        0.84,
        0.96,
    )
    platform_wall_spawn_target_stand_lateral_offsets: tuple[float, ...] = (
        0.0,
        -0.12,
        0.12,
    )
    platform_wall_spawn_target_base_x_range: tuple[float, float] = (0.55, 1.05)
    platform_wall_spawn_target_base_y_range: tuple[float, float] = (-0.30, 0.30)
    platform_wall_spawn_target_region_access_samples: int = 3
    platform_wall_spawn_target_region_lateral_ratios: tuple[float, ...] = (
        -0.55,
        0.0,
        0.55,
    )
    platform_wall_spawn_target_lateral_max_ratio: float = 0.45
    platform_wall_spawn_min_valid_target_region_samples: int = 2
    platform_wall_spawn_min_valid_target_stands: int = 1
    platform_wall_spawn_surface_retries: int = 24
    platform_wall_spawn_align_object_yaw_for_grasp: bool = False
    platform_wall_spawn_object_yaw_jitter_deg: float = 0.0
    platform_open_spawn_min_valid_approach_dirs: int = 4
    platform_open_spawn_fallback_min_valid_approach_dirs: int = 0
    platform_open_spawn_approach_directions: int = 16
    platform_open_spawn_approach_distances: tuple[float, ...] = (0.84, 1.0)
    platform_open_spawn_surface_retries: int = 24
    platform_open_spawn_target_reachability_validation: bool = True
    platform_open_spawn_min_valid_target_stands: int = 1
    platform_offstage_origin: tuple[float, float, float] = (120.0, 120.0, 0.5)
    # Navigation-only 2D inflation for active platform obstacles. This does not
    # change the real MuJoCo collision geometry or surface support checks.
    platform_nav_obstacle_padding: float = 0.0
    scene_obstacle_aabbs_path: str | Path | None = MOMANIP_SCENE_OBSTACLE_AABBS_PATH
    platform_scene_obstacle_clearance: float = 0.08
    # Reject spawned platform poses whose support footprint is partly outside
    # navigable floor. The footprint is inset from the visual/tabletop bounds so
    # wall-placed tables can still sit close to a wall without requiring the
    # full tabletop overhang to be walkable.
    platform_spawn_support_check_enabled: bool = True
    platform_spawn_support_inset: float = 0.12
    platform_spawn_support_sample_step: float = 0.30
    platform_spawn_support_clearance_margin: float = 0.0

    language_templates: tuple[str, ...] = (
        "pick up the {object_name} on the {platform}",
        "grasp the {color} {category} on the {platform}",
    )
    language_templates_zh: tuple[str, ...] = (
        "抓取{platform_zh}上的{object_name_zh}",
        "拿起{platform_zh}上的{color_zh}{category_zh}",
    )


@dataclass
class MomanipPickV0ClosedLoopEvalTaskConfig(MomanipPickV0TaskConfig):
    """Formal-evaluation-only success settings.

    Keeping these fields out of :class:`MomanipPickV0TaskConfig` means datagen
    config serialization and validation remain byte-for-byte compatible unless
    the closed-loop evaluator explicitly constructs this subclass.
    """

    closed_loop_success_mode: str = _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE
    closed_loop_eef_base_pos_target: tuple[float, float, float] = (
        CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES[
            DEFAULT_CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILE
        ]
    )
    closed_loop_eef_base_pos_tolerance: float = 0.10
    closed_loop_grasp_stability_window_steps: int = 5
    closed_loop_grasp_relative_pos_tolerance: float = MAX_GRASP_TRANSLATION_M
    closed_loop_grasp_release_relative_pos_tolerance: float = 0.04
    # Refresh only during very stable holding; do not follow a sliding object.
    closed_loop_grasp_reference_update_pos_tolerance: float = 0.002
    closed_loop_grasp_release_hold_steps: int = 3
    closed_loop_grasp_max_obj_to_tcp: float = 0.16
    closed_loop_gripper_command_closed_width_threshold: float = 0.06


class MomanipPickV0Task(StableGrasp, MomanipBasePickTask):
    """Config-driven move-then-pick P0 task for momanip."""

    name = "momanip_pick_v0"

    def __init__(
        self,
        config: MomanipPickV0TaskConfig | None = None,
        *,
        agent: Any = None,
    ) -> None:
        config = config or MomanipPickV0TaskConfig()
        closed_loop_success_mode = str(
            getattr(
                config,
                "closed_loop_success_mode",
                _CLOSED_LOOP_SUCCESS_MODE_LEGACY,
            )
        )
        if closed_loop_success_mode not in _CLOSED_LOOP_SUCCESS_MODES:
            raise ValueError(
                "Unsupported closed_loop_success_mode: "
                f"{closed_loop_success_mode!r}; expected one of "
                f"{sorted(_CLOSED_LOOP_SUCCESS_MODES)}"
            )
        if closed_loop_success_mode == _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE:
            if not isinstance(config, MomanipPickV0ClosedLoopEvalTaskConfig):
                raise TypeError(
                    "eef_stable_hold requires "
                    "MomanipPickV0ClosedLoopEvalTaskConfig"
                )
            if int(config.closed_loop_grasp_stability_window_steps) <= 0:
                raise ValueError(
                    "closed_loop_grasp_stability_window_steps must be positive"
                )
            if int(config.closed_loop_grasp_release_hold_steps) <= 0:
                raise ValueError(
                    "closed_loop_grasp_release_hold_steps must be positive"
                )
            for field_name in (
                "closed_loop_eef_base_pos_tolerance",
                "closed_loop_grasp_relative_pos_tolerance",
                "closed_loop_grasp_release_relative_pos_tolerance",
                "closed_loop_grasp_reference_update_pos_tolerance",
                "closed_loop_grasp_max_obj_to_tcp",
                "closed_loop_gripper_command_closed_width_threshold",
            ):
                value = float(getattr(config, field_name))
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{field_name} must be positive and finite")
            # Clone before overriding inherited reset fields so a caller that
            # later reuses its config for datagen still sees the legacy values.
            config = replace(
                config,
                right_eef_base_pos_target=tuple(
                    config.closed_loop_eef_base_pos_target
                ),
                right_eef_base_pos_tolerance=float(
                    config.closed_loop_eef_base_pos_tolerance
                ),
            )
        if config.arm != "right":
            raise NotImplementedError(
                "MomanipPickV0Task P0 currently supports arm='right' only. "
                "The config field is present so the left-arm pipeline can be "
                "added without changing the data schema."
            )
        min_object_specs = 2 if config.distractor_enabled else 1
        if len(config.object_specs) < min_object_specs:
            raise ValueError(
                "MomanipPickV0Task P0 expects at least "
                f"{min_object_specs} object_specs when "
                f"distractor_enabled={config.distractor_enabled}."
            )

        super().__init__(config, agent=agent)
        self.config = config
        self.metadata = {
            "description": "momanip_pick_v0 move then pick task",
            # Task metadata is written as JSON when recording starts. Several
            # path-valued config fields legitimately use pathlib.Path.
            "config": json.loads(json.dumps(asdict(config), default=str)),
        }

        self._object_specs = list(config.object_specs)
        self._spec_by_prim = {
            spec.prim_path: spec
            for spec in [*self._object_specs, *(getattr(config, "external_object_specs", []) or [])]
        }
        # Shadow MomanipBasePickTask.REMOTE_PRIM_PATHS at instance level so inherited
        # helpers and contact hardening work with the configured object pool.
        self.REMOTE_PRIM_PATHS = list(self._spec_by_prim)
        self._target_prim_path = self.REMOTE_PRIM_PATHS[0]
        self._distractor_prim_path: str | None = (
            self.REMOTE_PRIM_PATHS[1] if len(self.REMOTE_PRIM_PATHS) > 1 else None
        )
        self._target_contact_params = TargetContactParamManager(self.REMOTE_PRIM_PATHS)
        self._distractor_initial_quat: list[float] | None = None
        self._lift_success_steps = 0
        self._closed_loop_success_mode = closed_loop_success_mode
        if closed_loop_success_mode == _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE:
            self._reset_closed_loop_grasp_tracking()
        self._max_target_lift_height = float("-inf")
        self._manipulation_started = False
        self._plan_exhausted_steps = 0
        self._validated_nav_goal_xy: list[float] | None = None
        self._validated_nav_path_xy: list[list[float]] | None = None
        self._initial_nav_validation_failed = False
        self._initial_nav_validation_failure_reason: str | None = None
        self._platform_specs = list(config.platform_specs)
        self._platform_spec_by_prim = {
            spec.prim_path: spec for spec in self._platform_specs
        }
        self._active_platform_spec: MomanipPlatformSpec | None = None
        self._active_platform_obb: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._active_platform_spawn_mode: str = "unknown"
        self._active_platform_access_dir_xy: np.ndarray | None = None
        self._active_platform_access_axis: int | None = None
        self._active_platform_access_sign: float = 1.0
        self._episode_active_candidate_prims: set[str] = set()
        self._last_target_support_z: float | None = None
        self._scene_obstacle_aabbs_xyz = self._load_scene_obstacle_aabbs(
            config.scene_obstacle_aabbs_path
        )
        if self._scene_obstacle_aabbs_xyz:
            self._navmesh_sampler.set_static_obstacle_aabbs(
                self._scene_obstacle_aabbs_xyz
            )

    def reset(
        self,
        env,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: Any | None = None,
    ) -> None:
        self._lift_success_steps = 0
        if self._closed_loop_success_mode == _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE:
            self._reset_closed_loop_grasp_tracking()
        self._max_target_lift_height = float("-inf")
        self._manipulation_started = False
        self._plan_exhausted_steps = 0
        self._validated_nav_goal_xy = None
        self._validated_nav_path_xy = None
        self._initial_nav_validation_failed = False
        self._initial_nav_validation_failure_reason = None
        self._active_platform_obb = None
        self._active_platform_spawn_mode = "unknown"
        self._active_platform_access_dir_xy = None
        self._active_platform_access_axis = None
        self._active_platform_access_sign = 1.0
        self._last_target_support_z = None
        super().reset(env, episode_id=episode_id, seed=seed, snapshot=snapshot)
        if snapshot is not None:
            return
        if self._last_target_support_z is not None:
            self.task_info["target_support_z"] = float(self._last_target_support_z)
        self._refresh_episode_annotations()
        self._append_episode_init_metric()

    def _before_bind_surfaces(self, env: Any, simulator: Any) -> None:
        self._episode_active_candidate_prims.clear()
        self._configure_candidate_pool(env)
        self._activate_episode_platform(simulator)
        active = self._active_platform_spec
        if active is not None and not active.scene_existing:
            self._episode_active_candidate_prims.add(str(active.prim_path))
        self._configure_candidate_pool(env)

    def _before_apply_randomized_poses(
        self,
        env: Any,
        simulator: Any,
        *,
        distractor_prim_path: str | None,
    ) -> None:
        del simulator
        self._episode_active_candidate_prims.add(str(self._target_prim_path))
        if distractor_prim_path is not None:
            self._episode_active_candidate_prims.add(str(distractor_prim_path))
        self._configure_candidate_pool(env)

    def _candidate_prim_paths(self) -> set[str]:
        paths = {str(spec.prim_path) for spec in self._object_specs}
        # N3 external occluders are world objects too (never target candidates).
        paths.update(
            str(spec.prim_path)
            for spec in getattr(getattr(self, "config", None), "external_object_specs", None) or []
        )
        paths.update(
            str(spec.prim_path)
            for spec in self._platform_specs
            if not spec.scene_existing
        )
        return paths

    def _configure_candidate_pool(self, env: Any) -> None:
        configure = getattr(env, "configure_momanip_candidate_pool", None)
        if not callable(configure):
            return
        result = configure(
            candidate_prim_paths=self._candidate_prim_paths(),
            active_prim_paths=self._episode_active_candidate_prims,
        )
        if isinstance(result, dict):
            self.task_info["candidate_pool_physics"] = dict(result)

    def _active_platform_candidates(self) -> list[MomanipPlatformSpec]:
        """Return the per-task active-platform pool.

        v0/v0.5 retain the complete configured pool. Newer task variants may
        prefilter platforms for task-specific placement requirements without
        changing the legacy sampling behavior.
        """

        return list(self._platform_specs)

    def _activate_episode_platform(self, simulator: Any) -> None:
        if not self._platform_specs:
            return
        self._navmesh_sampler.clear_obstacle_aabbs()
        self.task_info["scene_obstacle_aabb_count"] = len(
            self._scene_obstacle_aabbs_xyz
        )
        candidates = self._active_platform_candidates()
        if not candidates:
            raise RuntimeError("No active platform satisfies task requirements")
        sampled_pose = None
        if self.config.platform_region_asset_sampling_enabled:
            from .spatial_platform_sampling import sample_platform_and_pose_by_region
            if any(spec.scene_existing for spec in candidates):
                raise ValueError("Region asset sampling requires movable platform assets")
            # Park the old layout before evaluating a different asset's pose.
            for platform_idx, spec in enumerate(self._platform_specs):
                if not spec.scene_existing:
                    simulator.get_object(spec.prim_path).set_world_pose(
                        self._offstage_platform_pose(platform_idx))
            simulator.forward()
            active, sampled_pose = sample_platform_and_pose_by_region(self, candidates)
        else:
            idx = int(self._rng.integers(0, len(candidates)))
            active = candidates[idx]
        self._active_platform_spec = active

        for platform_idx, spec in enumerate(self._platform_specs):
            if spec.scene_existing:
                continue
            pose = self._offstage_platform_pose(platform_idx)
            if spec.prim_path == active.prim_path:
                pose = (sampled_pose if sampled_pose is not None
                        else self._sample_active_platform_pose(active))
            try:
                simulator.get_object(spec.prim_path).set_world_pose(pose)
            except Exception:
                # If a platform failed to load, keep reset robust and let the
                # downstream sampler fail this episode if the active one is absent.
                continue

        simulator.forward()
        self._set_active_platform_obstacle(simulator, active)
        surface = active.to_surface()
        self._furniture_sampler = FurnitureSurfaceSampler([surface])
        self._placement_modes = [_PLACEMENT_FLOOR, surface.prim_path]
        self._mode_footprint_radius = {
            _PLACEMENT_FLOOR: self.config.floor_footprint_radius,
            surface.prim_path: self.config.furniture_footprint_radius,
        }
        self.config.placement_weights = [0.0, 1.0]

    def _sample_active_platform_pose(self, spec: MomanipPlatformSpec) -> list[float]:
        self._active_platform_spawn_mode = "open_random"
        self._active_platform_access_dir_xy = None
        self._active_platform_access_axis = None
        self._active_platform_access_sign = 1.0
        if (
            bool(self.config.platform_wall_spawn_enabled)
            and spec.dimensions is not None
            and float(self._rng.random())
            < float(np.clip(self.config.platform_wall_spawn_prob, 0.0, 1.0))
        ):
            wall_pose = self._sample_active_platform_wall_pose(spec)
            if wall_pose is not None:
                return wall_pose

        return self._sample_active_platform_open_pose(spec)

    def _sample_active_platform_open_pose(
        self,
        spec: MomanipPlatformSpec,
    ) -> list[float]:
        radius = float(self.config.platform_spawn_footprint_radius)
        if spec.dimensions is not None:
            radius = max(
                radius,
                0.5 * float(np.hypot(spec.dimensions[0], spec.dimensions[1])) + 0.15,
            )
        if self.config.platform_open_spawn_center_proposals and spec.dimensions is not None:
            # A circumscribed disk is sufficient, but not necessary, for a
            # rotated rectangle to fit. Propose centers and retain the full
            # oriented support, obstacle and robot-access checks below.
            radius = 0.0
        region_proposals = None
        if self.config.platform_open_spawn_region_balanced_proposals:
            region_proposals = self._open_platform_region_proposals(radius)
        fallback_pose = None
        fallback_metrics = None
        fallback_min = max(
            0, int(self.config.platform_open_spawn_fallback_min_valid_approach_dirs)
        )
        for _ in range(64):
            try:
                if region_proposals is None:
                    pose = self._navmesh_sampler.sample_pose(
                        self._rng, footprint_radius=radius,
                    )
                else:
                    pose = next(region_proposals)
            except (RuntimeError, StopIteration):
                break
            pose = np.asarray(pose, dtype=float)
            pose[2] = float(self.config.platform_spawn_z)
            if not self._platform_pose_scene_collision_free(spec, pose):
                continue
            if self._platform_open_pose_has_operational_clearance(spec, pose):
                self._active_platform_spawn_mode = "open_random"
                self._active_platform_access_dir_xy = None
                self._active_platform_access_axis = None
                self._active_platform_access_sign = 1.0
                return pose.tolist()
            # Keep searching for the preferred multi-direction layout first.
            # A fallback still passed platform collision/support checks and
            # the same robot envelope test in each recorded valid direction.
            metrics = getattr(self, "task_info", {}).get(
                "platform_open_operational_clearance_last", {}
            )
            valid_directions = int(metrics.get("valid_directions", 0))
            if fallback_min > 0 and valid_directions >= fallback_min and (
                fallback_metrics is None
                or valid_directions > int(fallback_metrics["valid_directions"])
            ):
                fallback_pose = pose.copy()
                fallback_metrics = dict(metrics)
        if fallback_pose is not None:
            self._active_platform_spawn_mode = "open_random"
            self._active_platform_access_dir_xy = None
            self._active_platform_access_axis = None
            self._active_platform_access_sign = 1.0
            self.task_info["platform_open_operational_clearance_last"] = {
                **fallback_metrics,
                "ok": True,
                "preferred_min_valid_directions": int(
                    self.config.platform_open_spawn_min_valid_approach_dirs
                ),
                "min_valid_directions": fallback_min,
                "fallback_used": True,
            }
            return fallback_pose.tolist()
        x, y, z = self.config.platform_offstage_origin
        self._active_platform_spawn_mode = "offstage_fallback"
        self._active_platform_access_dir_xy = None
        self._active_platform_access_axis = None
        self._active_platform_access_sign = 1.0
        return [float(x), float(y), float(z), 0.0, 0.0, 0.0, 1.0]

    def _open_platform_region_proposals(self, radius):
        """Try fresh poses in shuffled 2 m cells, with eight trials per cell.

        Grouped trials give a smaller feasible part of a cell a chance before
        moving on. Only proposal geometry is cached; robot/target sampling and
        all support, collision and operational checks remain with the caller.
        """
        from .spatial_platform_sampling import SpatialPlatformRegions

        nav = self._navmesh_sampler
        cache = getattr(self, "_open_platform_region_cache", None)
        if cache is None or cache[0] is not nav:
            cache = (nav, SpatialPlatformRegions(nav._triangles_xy))
            self._open_platform_region_cache = cache
        regions = cache[1]
        offsets = nav._build_circular_footprint_offsets_xy(
            radius, nav.footprint_n_samples
        )
        diagnostics = {"cell_size": regions.cell_size, "region_count": len(regions.cells),
                       "radius": radius, "proposals": []}
        self.task_info["platform_open_region_proposals"] = diagnostics
        order = []
        # The same outer budget of 64 platform poses. Invalid navmesh centers
        # count toward this budget too, so this cannot add unbounded retries.
        for attempt in range(64):
            if attempt % 8 == 0:
                if not order:
                    order = list(self._rng.permutation(len(regions.cells)))
                index = int(order.pop())
            xy, cell = regions.sample_in_cell(self._rng, index)
            valid = bool(nav._is_position_valid(xy, offsets))
            diagnostics["proposals"].append({"cell": list(cell), "xy": xy.tolist(),
                                              "navmesh_valid": valid})
            if not valid:
                continue
            yaw = float(self._rng.uniform(-np.pi, np.pi))
            yield np.r_[xy, self.config.platform_spawn_z, _yaw_to_quat_xyzw(yaw)]

    def _sample_active_platform_wall_pose(
        self,
        spec: MomanipPlatformSpec,
    ) -> list[float] | None:
        from long_horizon_vla.utils.momanip_single_clean_benchmark import platform_sampling_budget
        fixed_budget = platform_sampling_budget(self.config)
        dims = np.asarray(spec.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims[:2] <= 1e-6):
            return None
        access_axis = int(np.argmin(dims[:2]))
        yaw_offsets = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        max_attempts = max(1, int(self.config.platform_wall_spawn_max_attempts))
        center_radius = max(0.0, float(self.config.platform_wall_spawn_center_radius))
        timeout_s = self._platform_wall_pose_sampling_timeout_s()
        deadline = (
            None
            if timeout_s is None
            else time.monotonic() + max(0.0, float(timeout_s))
        )
        checked_pose_count = 0

        def finish(result, reason, centers):
            if fixed_budget:
                self.task_info.setdefault('platform_wall_spawn_work', []).append(dict(
                    platform_id=spec.platform_id, center_attempts=centers,
                    checked_poses=checked_pose_count, stop_reason=reason))
            return result

        for attempt_index in range(max_attempts):
            if deadline is not None and time.monotonic() >= deadline:
                self.task_info["platform_wall_spawn_timeout"] = {
                    "timeout_s": float(timeout_s),
                    "center_attempts": int(attempt_index),
                    "checked_poses": int(checked_pose_count),
                }
                if fixed_budget:
                    finish(None, 'time_limit_exceeded', attempt_index)
                    raise TimeoutError('Fixed platform search exceeded its safety time limit; no fallback draw')
                return None
            try:
                center_xy = self._navmesh_sampler.sample_position_xy(
                    self._rng,
                    footprint_radius=center_radius,
                )
            except RuntimeError:
                return finish(None, 'no_valid_center', attempt_index + 1)

            order = self._rng.permutation(len(yaw_offsets))
            for yaw_index in order:
                if deadline is not None and time.monotonic() >= deadline:
                    self.task_info["platform_wall_spawn_timeout"] = {
                        "timeout_s": float(timeout_s),
                        "center_attempts": int(attempt_index + 1),
                        "checked_poses": int(checked_pose_count),
                    }
                    if fixed_budget:
                        finish(None, 'time_limit_exceeded', attempt_index + 1)
                        raise TimeoutError('Fixed platform search exceeded its safety time limit; no fallback draw')
                    return None
                access_yaw = float(yaw_offsets[int(yaw_index)])
                access_dir = np.array(
                    [np.cos(access_yaw), np.sin(access_yaw)],
                    dtype=float,
                )
                platform_yaw = access_yaw
                if access_axis == 1:
                    platform_yaw = access_yaw - 0.5 * np.pi
                pose = np.array(
                    [
                        float(center_xy[0]),
                        float(center_xy[1]),
                        float(self.config.platform_spawn_z),
                        *_yaw_to_quat_xyzw(platform_yaw),
                    ],
                    dtype=float,
                )
                checked_pose_count += 1
                if not self._platform_wall_pose_valid(
                    spec,
                    pose,
                    access_dir=access_dir,
                    access_axis=access_axis,
                ):
                    continue
                self._active_platform_spawn_mode = "wall"
                self._active_platform_access_dir_xy = access_dir
                self._active_platform_access_axis = access_axis
                self._active_platform_access_sign = 1.0
                return finish(pose.tolist(), 'accepted', attempt_index + 1)
        return finish(None, 'candidate_limit', max_attempts)

    def _platform_wall_pose_sampling_timeout_s(self) -> float | None:
        """Optional task-specific wall-platform sampling budget."""

        return None

    def _platform_wall_pose_valid(
        self,
        spec: MomanipPlatformSpec,
        pose_7d: np.ndarray,
        *,
        access_dir: np.ndarray,
        access_axis: int,
    ) -> bool:
        if not self._platform_pose_scene_collision_free(spec, pose_7d):
            return False
        obb = self._platform_obb_from_pose(spec, pose_7d)
        if obb is None:
            return False
        center_xy, _axes, half_extents = obb
        front_half = float(half_extents[int(access_axis)])
        wall_probe = center_xy - access_dir * (
            front_half + float(self.config.platform_wall_spawn_wall_probe_distance)
        )
        wall_clearance, wall_reason = self._navmesh_sampler.disk_clearance_xy(
            wall_probe,
            float(self.config.platform_wall_spawn_wall_probe_radius),
        )
        if wall_reason is None and wall_clearance > float(
            self.config.platform_scene_obstacle_clearance
        ):
            return False

        approach_xy = center_xy + access_dir * (
            front_half + float(self.config.platform_wall_spawn_approach_distance)
        )
        approach_clearance, approach_reason = self._navmesh_sampler.disk_clearance_xy(
            approach_xy,
            float(self.config.platform_wall_spawn_robot_radius),
        )
        if approach_reason is not None:
            return False
        if approach_clearance < float(
            self.config.platform_wall_spawn_approach_clearance
        ):
            return False
        if not self._platform_wall_approach_region_valid(
            center_xy=center_xy,
            axes=obb[1],
            half_extents=half_extents,
            access_dir=access_dir,
            access_axis=access_axis,
        ):
            return False
        support_obb = self._platform_support_obb_from_pose(spec, pose_7d)
        target_center_xy, target_axes, target_half_extents = (
            support_obb if support_obb is not None else obb
        )
        if not self._platform_wall_target_region_valid(
            center_xy=target_center_xy,
            axes=target_axes,
            half_extents=target_half_extents,
            access_axis=access_axis,
        ):
            return False
        return True

    def _platform_wall_approach_region_valid(
        self,
        *,
        center_xy: np.ndarray,
        axes: np.ndarray,
        half_extents: np.ndarray,
        access_dir: np.ndarray,
        access_axis: int,
    ) -> bool:
        front_half = float(half_extents[int(access_axis)])
        side_axis = 1 - int(access_axis)
        side_dir = np.asarray(axes[:, side_axis], dtype=float)
        side_norm = float(np.linalg.norm(side_dir))
        if side_norm <= 1e-6:
            return False
        side_dir = side_dir / side_norm
        robot_yaw = float(np.arctan2(access_dir[1], access_dir[0]) + np.pi)
        c, s = float(np.cos(robot_yaw)), float(np.sin(robot_yaw))
        rot = np.asarray([[c, -s], [s, c]], dtype=float)
        envelope = self._rectangle_perimeter_points_xy(
            front=float(self.config.platform_wall_spawn_robot_envelope_front),
            back=float(self.config.platform_wall_spawn_robot_envelope_back),
            half_width=float(
                self.config.platform_wall_spawn_robot_envelope_half_width
            ),
            step=0.12,
        )
        min_valid_offsets = max(
            1,
            int(self.config.platform_wall_spawn_min_valid_stand_offsets),
        )
        for distance in self.config.platform_wall_spawn_stand_distances:
            valid_offsets = 0
            for lateral in self.config.platform_wall_spawn_lateral_offsets:
                stand_xy = (
                    np.asarray(center_xy, dtype=float)[:2]
                    + access_dir * (front_half + float(distance))
                    + side_dir * float(lateral)
                )
                world_points = envelope @ rot.T + stand_xy
                if self._all_wall_stand_points_valid(world_points):
                    valid_offsets += 1
            if valid_offsets >= min_valid_offsets:
                return True
        return False

    def _all_wall_stand_points_valid(self, points_xy: np.ndarray) -> bool:
        points = np.asarray(points_xy, dtype=float)
        # Most blocked stands fail at the first point. Keep that cheap exit,
        # then share navmesh/obstacle lookups across the remaining perimeter.
        batch = getattr(self._navmesh_sampler, "fast_disk_clearance_batch_xy", None)
        for index, point_xy in enumerate(points):
            clearance, _reason = self._navmesh_sampler.fast_disk_clearance_xy(
                point_xy,
                0.0,
                extra_clearance=0.0,
            )
            if float(clearance) < 0.0:
                return False
            if index == 0 and callable(batch) and len(points) > 1:
                clearances, _reasons = batch(points[1:], 0.0, extra_clearance=0.0)
                return not bool(np.any(np.asarray(clearances) < 0.0))
        return True

    def _active_platform_access_sign_or_one(self) -> float:
        return 1.0 if float(self._active_platform_access_sign) >= 0.0 else -1.0

    def _signed_wall_target_access_range(self, half: float) -> tuple[float, float]:
        lower, upper = self._wall_target_access_range(half)
        if self._active_platform_access_sign_or_one() < 0.0:
            return -float(upper), -float(lower)
        return float(lower), float(upper)

    def _signed_access_dir_from_axes(
        self,
        axes: np.ndarray,
        access_axis: int,
    ) -> np.ndarray | None:
        access_dir = (
            np.asarray(axes[:, int(access_axis)], dtype=float)
            * self._active_platform_access_sign_or_one()
        )
        access_norm = float(np.linalg.norm(access_dir))
        if access_norm <= 1e-6:
            return None
        return access_dir / access_norm

    def _platform_wall_target_region_valid(
        self,
        *,
        center_xy: np.ndarray,
        axes: np.ndarray,
        half_extents: np.ndarray,
        access_axis: int,
    ) -> bool:
        if not bool(self.config.platform_wall_spawn_target_reachability_validation):
            return True
        target_locals = self._wall_target_region_local_candidates(
            half_extents=half_extents,
            access_axis=access_axis,
        )
        min_valid = max(
            1,
            int(self.config.platform_wall_spawn_min_valid_target_region_samples),
        )
        valid = 0
        for local in target_locals:
            target_xy = np.asarray(center_xy, dtype=float) + axes @ local
            ok, _metrics = self._wall_target_xy_has_valid_stand(
                target_xy,
                axes=axes,
                access_axis=access_axis,
            )
            if ok:
                valid += 1
                if valid >= min_valid:
                    return True
        return False

    def _wall_target_region_local_candidates(
        self,
        *,
        half_extents: np.ndarray,
        access_axis: int,
    ) -> list[np.ndarray]:
        axis = int(access_axis)
        lateral_axis = 1 - axis
        margin = self._platform_surface_margin(self._active_platform_spec)
        half = float(half_extents[axis])
        lateral_half = float(half_extents[lateral_axis])
        lower, upper = self._signed_wall_target_access_range(half)
        access_count = max(
            1,
            int(self.config.platform_wall_spawn_target_region_access_samples),
        )
        if access_count == 1:
            access_values = [0.5 * (lower + upper)]
        else:
            access_values = [
                float(value) for value in np.linspace(lower, upper, access_count)
            ]
        lateral_ratio = float(
            np.clip(self.config.platform_wall_spawn_target_lateral_max_ratio, 0.0, 1.0)
        )
        lateral_limit = min(
            max(0.0, lateral_half - margin),
            max(0.0, lateral_half * lateral_ratio),
        )
        lateral_values = [
            float(np.clip(float(ratio), -1.0, 1.0) * lateral_limit)
            for ratio in self.config.platform_wall_spawn_target_region_lateral_ratios
        ]
        if not lateral_values:
            lateral_values = [0.0]
        candidates: list[np.ndarray] = []
        for access_value in access_values:
            for lateral_value in lateral_values:
                local = np.zeros(2, dtype=float)
                local[axis] = float(access_value)
                local[lateral_axis] = float(lateral_value)
                candidates.append(local)
        return candidates

    @staticmethod
    def _rectangle_perimeter_points_xy(
        *,
        front: float,
        back: float,
        half_width: float,
        step: float,
    ) -> np.ndarray:
        x_min = -max(float(back), 0.0)
        x_max = max(float(front), 0.0)
        y_min = -max(float(half_width), 0.0)
        y_max = max(float(half_width), 0.0)
        step = max(float(step), 1e-3)
        xs = np.linspace(x_min, x_max, max(2, int(np.ceil((x_max - x_min) / step)) + 1))
        ys = np.linspace(y_min, y_max, max(2, int(np.ceil((y_max - y_min) / step)) + 1))
        points = []
        for x in xs:
            points.append((float(x), y_min))
            points.append((float(x), y_max))
        for y in ys[1:-1]:
            points.append((x_min, float(y)))
            points.append((x_max, float(y)))
        return np.asarray(points, dtype=float)

    def _offstage_platform_pose(self, index: int) -> list[float]:
        x, y, z = self.config.platform_offstage_origin
        return [
            float(x) + 0.6 * float(index % 16),
            float(y) + 0.6 * float(index // 16),
            float(z),
            0.0,
            0.0,
            0.0,
            1.0,
        ]

    def _set_active_platform_obstacle(
        self,
        simulator: Any,
        spec: MomanipPlatformSpec,
    ) -> None:
        self._active_platform_obb = self._platform_obb_from_spec(simulator, spec)
        try:
            min_xyz, max_xyz = FurnitureSurfaceSampler._get_body_aabb(
                simulator,
                spec.prim_path,
            )
        except Exception:
            min_xyz = max_xyz = None
        if self._active_platform_obb is not None:
            center_xy, axes_xy, half_extents = self._active_platform_obb
            nav_padding = float(self.config.platform_nav_obstacle_padding)
            nav_half_extents = half_extents + nav_padding
            self._navmesh_sampler.set_obstacle_obbs(
                [(center_xy, axes_xy, nav_half_extents)]
            )
            self.task_info["active_platform_obb_center_xy"] = [
                float(value) for value in center_xy
            ]
            self.task_info["active_platform_obb_axes_xy"] = [
                [float(value) for value in row] for row in axes_xy
            ]
            self.task_info["active_platform_obb_half_extents_xy"] = [
                float(value) for value in half_extents
            ]
            self.task_info["active_platform_nav_obstacle_padding"] = nav_padding
            self.task_info["active_platform_nav_obb_half_extents_xy"] = [
                float(value) for value in nav_half_extents
            ]
            self.task_info["active_platform_spawn_mode"] = (
                self._active_platform_spawn_mode
            )
            if self._active_platform_access_dir_xy is not None:
                self.task_info["active_platform_access_dir_xy"] = [
                    float(value) for value in self._active_platform_access_dir_xy
                ]
                self.task_info["active_platform_access_axis"] = int(
                    self._active_platform_access_axis
                    if self._active_platform_access_axis is not None
                    else 0
                )
                self.task_info["active_platform_access_sign"] = float(
                    self._active_platform_access_sign_or_one()
                )
        elif min_xyz is not None and max_xyz is not None:
            nav_padding = float(self.config.platform_nav_obstacle_padding)
            nav_min = np.asarray(min_xyz, dtype=float).copy()
            nav_max = np.asarray(max_xyz, dtype=float).copy()
            nav_min[:2] -= nav_padding
            nav_max[:2] += nav_padding
            self._navmesh_sampler.set_obstacle_aabbs([(nav_min, nav_max)])
            self.task_info["active_platform_nav_obstacle_padding"] = nav_padding
            self.task_info["active_platform_nav_aabb_min"] = [
                float(value) for value in nav_min
            ]
            self.task_info["active_platform_nav_aabb_max"] = [
                float(value) for value in nav_max
            ]
        else:
            self._navmesh_sampler.clear_obstacle_aabbs()
            return
        if min_xyz is not None and max_xyz is not None:
            self.task_info["active_platform_aabb_min"] = [
                float(value) for value in np.asarray(min_xyz, dtype=float)
            ]
            self.task_info["active_platform_aabb_max"] = [
                float(value) for value in np.asarray(max_xyz, dtype=float)
            ]

    def _platform_obb_from_spec(
        self,
        simulator: Any,
        spec: MomanipPlatformSpec,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if spec.dimensions is None:
            return None
        dims = np.asarray(spec.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims[:2] <= 1e-6):
            return None
        center_local = np.zeros(3, dtype=float)
        if spec.geometry_center is not None:
            center_local = np.asarray(spec.geometry_center, dtype=float)
            if center_local.shape != (3,):
                center_local = np.zeros(3, dtype=float)
        try:
            pos, quat_xyzw = simulator.get_object(spec.prim_path).get_world_pose()
        except Exception:
            return None
        rot = quat_to_matrix(np.asarray(quat_xyzw, dtype=float))
        center_world = np.asarray(pos, dtype=float) + rot @ center_local
        axes = rot[:2, :2].astype(float)
        for idx in range(2):
            norm = float(np.linalg.norm(axes[:, idx]))
            if norm <= 1e-8:
                return None
            axes[:, idx] /= norm
        return center_world[:2].astype(float), axes, (0.5 * dims[:2]).astype(float)

    def _update_active_platform_pose_from_snapshot(self, snapshot: Any) -> None:
        spec = self._active_platform_spec
        if spec is None or spec.dimensions is None:
            return
        state = find_rigid_body_state(snapshot, spec.prim_path)
        if state is None:
            self.task_info["active_platform_snapshot_found"] = False
            return

        dims = np.asarray(spec.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims <= 1e-6):
            return
        center_local = np.zeros(3, dtype=float)
        if spec.geometry_center is not None:
            center_local = np.asarray(spec.geometry_center, dtype=float)
            if center_local.shape != (3,):
                center_local = np.zeros(3, dtype=float)
        pos = np.asarray(state.position, dtype=float)
        quat_xyzw = np.asarray(state.orientation, dtype=float)
        rot = quat_to_matrix(quat_xyzw)
        center_world = pos + rot @ center_local
        axes = rot[:2, :2].astype(float)
        for idx in range(2):
            norm = float(np.linalg.norm(axes[:, idx]))
            if norm <= 1e-8:
                return
            axes[:, idx] /= norm
        half_extents_xy = (0.5 * dims[:2]).astype(float)
        self._active_platform_obb = (
            center_world[:2].astype(float),
            axes,
            half_extents_xy,
        )

        half = 0.5 * dims
        signs = np.asarray(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=float,
        )
        corners_local = center_local[None, :] + signs * half[None, :]
        corners_world = pos[None, :] + corners_local @ rot.T
        min_xyz = np.min(corners_world, axis=0)
        max_xyz = np.max(corners_world, axis=0)
        self.task_info["active_platform_snapshot_found"] = True
        self.task_info["active_platform_current_pos"] = [float(v) for v in pos]
        self.task_info["active_platform_current_quat_xyzw"] = [
            float(v) for v in quat_xyzw
        ]
        self.task_info["active_platform_aabb_min"] = [float(v) for v in min_xyz]
        self.task_info["active_platform_aabb_max"] = [float(v) for v in max_xyz]
        self.task_info["active_platform_obb_center_xy"] = [
            float(v) for v in center_world[:2]
        ]
        self.task_info["active_platform_obb_axes_xy"] = [
            [float(v) for v in row] for row in axes
        ]
        self.task_info["active_platform_obb_half_extents_xy"] = [
            float(v) for v in half_extents_xy
        ]

        if self._active_platform_access_axis is not None:
            access_axis = int(self._active_platform_access_axis)
            access_dir = self._signed_access_dir_from_axes(axes, access_axis)
            if access_dir is not None:
                self._active_platform_access_dir_xy = access_dir
                self.task_info["active_platform_access_dir_xy"] = [
                    float(v) for v in access_dir
                ]
                self.task_info["active_platform_access_sign"] = float(
                    self._active_platform_access_sign_or_one()
                )

        placement_mode = str(
            self.task_info.get("target_placement_mode", _PLACEMENT_FLOOR)
        )
        if placement_mode != _PLACEMENT_FLOOR and not bool(
            self.task_info.get("target_ready", False)
        ):
            current_support_z = float(max_xyz[2])
            if (
                self._active_platform_spec is not None
                and self._active_platform_spec.surface_z is not None
            ):
                current_support_z = float(self._active_platform_spec.surface_z)
            if spec.surface_local_z is not None:
                current_support_z = local_surface_world_z(spec, pos, rot)
            previous = self.task_info.get("target_support_z")
            self.task_info["target_support_z"] = current_support_z
            self._last_target_support_z = current_support_z
            if previous is not None:
                self.task_info["target_support_z_snapshot_delta"] = float(
                    current_support_z - float(previous)
                )

    @staticmethod
    def _load_scene_obstacle_aabbs(
        path: str | Path | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        if path is None:
            return []
        obstacle_path = Path(path)
        try:
            payload = json.loads(obstacle_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        raw_items = payload.get("aabbs", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            return []
        obstacles: list[tuple[np.ndarray, np.ndarray]] = []
        for item in raw_items:
            if isinstance(item, dict):
                min_xyz = item.get("min") or item.get("min_xyz")
                max_xyz = item.get("max") or item.get("max_xyz")
            elif isinstance(item, list | tuple) and len(item) == 2:
                min_xyz, max_xyz = item
            else:
                continue
            try:
                min_arr = np.asarray(min_xyz, dtype=float)
                max_arr = np.asarray(max_xyz, dtype=float)
            except (TypeError, ValueError):
                continue
            if min_arr.shape != (3,) or max_arr.shape != (3,):
                continue
            obstacles.append((min_arr, max_arr))
        return obstacles

    def _platform_pose_scene_collision_free(
        self,
        spec: MomanipPlatformSpec,
        pose_7d: np.ndarray,
    ) -> bool:
        if spec.dimensions is None:
            return True
        obb = self._platform_obb_from_pose(spec, pose_7d)
        if obb is None:
            return True
        center_xy, axes, half_extents = obb
        if self._scene_obstacle_aabbs_xyz:
            clearance = float(self.config.platform_scene_obstacle_clearance)
            for min_xyz, max_xyz in self._scene_obstacle_aabbs_xyz:
                min_xy = np.asarray(min_xyz[:2], dtype=float) - clearance
                max_xy = np.asarray(max_xyz[:2], dtype=float) + clearance
                if self._obb_intersects_aabb_xy(
                    center_xy,
                    axes,
                    half_extents,
                    min_xy,
                    max_xy,
                ):
                    return False
        if not self._platform_pose_supported_on_navmesh(
            center_xy=center_xy,
            axes=axes,
            half_extents=half_extents,
        ):
            return False
        return True

    def _platform_pose_supported_on_navmesh(
        self,
        *,
        center_xy: np.ndarray,
        axes: np.ndarray,
        half_extents: np.ndarray,
    ) -> bool:
        if not bool(self.config.platform_spawn_support_check_enabled):
            return True
        sampler = getattr(self, "_navmesh_sampler", None)
        if sampler is None:
            return True

        inset = max(0.0, float(self.config.platform_spawn_support_inset))
        sample_step = max(0.05, float(self.config.platform_spawn_support_sample_step))
        margin = max(
            0.0,
            float(self.config.platform_spawn_support_clearance_margin),
        )
        support_half = np.maximum(np.asarray(half_extents, dtype=float) - inset, 0.05)
        x_values = self._platform_support_axis_samples(
            -float(support_half[0]),
            float(support_half[0]),
            sample_step,
        )
        y_values = self._platform_support_axis_samples(
            -float(support_half[1]),
            float(support_half[1]),
            sample_step,
        )
        local_points: list[tuple[float, float]] = [(0.0, 0.0)]
        local_points.extend((float(x), float(y)) for x in x_values for y in y_values)
        local_points.extend((float(x), 0.0) for x in x_values)
        local_points.extend((0.0, float(y)) for y in y_values)

        seen: set[tuple[int, int]] = set()
        min_clearance = float("inf")
        failure_payload: dict[str, Any] | None = None
        for local_xy in local_points:
            key = (
                int(round(float(local_xy[0]) * 1000.0)),
                int(round(float(local_xy[1]) * 1000.0)),
            )
            if key in seen:
                continue
            seen.add(key)
            point_xy = (
                np.asarray(center_xy, dtype=float)[:2]
                + axes @ np.asarray(local_xy, dtype=float)
            )
            clearance, reason = sampler.fast_disk_clearance_xy(
                point_xy,
                0.0,
                extra_clearance=margin,
            )
            clearance_f = float(clearance)
            if clearance_f < min_clearance:
                min_clearance = clearance_f
            if reason is not None or clearance_f < 0.0:
                failure_payload = {
                    "ok": False,
                    "reason": reason or "negative_clearance",
                    "min_clearance": clearance_f,
                    "point_xy": [float(point_xy[0]), float(point_xy[1])],
                    "local_xy": [float(local_xy[0]), float(local_xy[1])],
                    "support_half_extents": [
                        float(support_half[0]),
                        float(support_half[1]),
                    ],
                    "sample_count": int(len(seen)),
                    "inset": inset,
                    "sample_step": sample_step,
                    "clearance_margin": margin,
                }
                break

        if isinstance(getattr(self, "task_info", None), dict):
            if failure_payload is None:
                self.task_info["platform_spawn_support_last"] = {
                    "ok": True,
                    "min_clearance": (
                        float(min_clearance) if np.isfinite(min_clearance) else None
                    ),
                    "support_half_extents": [
                        float(support_half[0]),
                        float(support_half[1]),
                    ],
                    "sample_count": int(len(seen)),
                    "inset": inset,
                    "sample_step": sample_step,
                    "clearance_margin": margin,
                }
            else:
                self.task_info["platform_spawn_support_last"] = failure_payload
        return failure_payload is None

    def _platform_open_pose_has_operational_clearance(
        self,
        spec: MomanipPlatformSpec,
        pose_7d: np.ndarray,
    ) -> bool:
        if spec.dimensions is None:
            return True
        obb = self._platform_obb_from_pose(spec, pose_7d)
        if obb is None:
            return True

        center_xy, axes, half_extents = obb
        directions = max(4, int(self.config.platform_open_spawn_approach_directions))
        min_valid = max(
            0,
            int(self.config.platform_open_spawn_min_valid_approach_dirs),
        )
        if min_valid <= 0:
            return True

        envelope = self._rectangle_perimeter_points_xy(
            front=float(self.config.platform_wall_spawn_robot_envelope_front),
            back=float(self.config.platform_wall_spawn_robot_envelope_back),
            half_width=float(
                self.config.platform_wall_spawn_robot_envelope_half_width
            ),
            step=0.12,
        )
        valid = 0
        best_clearance = float("-inf")
        best_reason: str | None = None
        for angle in np.linspace(0.0, 2.0 * np.pi, directions, endpoint=False):
            direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=float)
            support_radius = float(
                abs(np.dot(direction, axes[:, 0])) * float(half_extents[0])
                + abs(np.dot(direction, axes[:, 1])) * float(half_extents[1])
            )
            yaw = float(angle + np.pi)
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            rot = np.asarray([[c, -s], [s, c]], dtype=float)
            direction_valid = False
            for distance in self.config.platform_open_spawn_approach_distances:
                stand_xy = center_xy + direction * (
                    support_radius + float(distance)
                )
                world_points = envelope @ rot.T + stand_xy
                min_clearance = float("inf")
                min_reason = None
                for point_xy in world_points:
                    clearance, reason = self._navmesh_sampler.fast_disk_clearance_xy(
                        point_xy,
                        0.0,
                        extra_clearance=0.0,
                    )
                    clearance_f = float(clearance)
                    if clearance_f < min_clearance:
                        min_clearance = clearance_f
                        min_reason = reason
                    if clearance_f < 0.0:
                        break
                if min_clearance > best_clearance:
                    best_clearance = float(min_clearance)
                    best_reason = min_reason
                if min_clearance >= 0.0:
                    direction_valid = True
                    break
            if direction_valid:
                valid += 1
                if valid >= min_valid:
                    if isinstance(getattr(self, "task_info", None), dict):
                        self.task_info["platform_open_operational_clearance_last"] = {
                            "ok": True,
                            "valid_directions": int(valid),
                            "min_valid_directions": int(min_valid),
                            "directions": int(directions),
                            "best_clearance": (
                                float(best_clearance)
                                if np.isfinite(best_clearance)
                                else None
                            ),
                            "best_reason": best_reason,
                        }
                    return True

        if isinstance(getattr(self, "task_info", None), dict):
            self.task_info["platform_open_operational_clearance_last"] = {
                "ok": False,
                "valid_directions": int(valid),
                "min_valid_directions": int(min_valid),
                "directions": int(directions),
                "best_clearance": (
                    float(best_clearance)
                    if np.isfinite(best_clearance)
                    else None
                ),
                "best_reason": best_reason,
            }
        return False

    @staticmethod
    def _platform_support_axis_samples(
        lo: float,
        hi: float,
        step: float,
    ) -> np.ndarray:
        if hi <= lo + 1e-9:
            return np.asarray([0.0], dtype=float)
        span = hi - lo
        count = max(2, int(np.ceil(span / max(step, 1e-6))) + 1)
        return np.linspace(lo, hi, count, dtype=float)

    def _platform_obb_from_pose(
        self,
        spec: MomanipPlatformSpec,
        pose_7d: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if spec.dimensions is None:
            return None
        dims = np.asarray(spec.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims[:2] <= 1e-6):
            return None
        center_local = np.zeros(3, dtype=float)
        if spec.geometry_center is not None:
            center_local = np.asarray(spec.geometry_center, dtype=float)
            if center_local.shape != (3,):
                center_local = np.zeros(3, dtype=float)
        pose = np.asarray(pose_7d, dtype=float)
        rot = quat_to_matrix(pose[3:7])
        center_world = pose[:3] + rot @ center_local
        axes = rot[:2, :2].astype(float)
        for idx in range(2):
            norm = float(np.linalg.norm(axes[:, idx]))
            if norm <= 1e-8:
                return None
            axes[:, idx] /= norm
        return center_world[:2].astype(float), axes, (0.5 * dims[:2]).astype(float)

    def _platform_support_obb_from_pose(
        self,
        spec: MomanipPlatformSpec,
        pose_7d: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        obb = self._platform_obb_from_pose(spec, pose_7d)
        if obb is None:
            return None
        center_xy, axes, full_half_extents = obb
        if (
            spec.surface_local_center_xy is None
            and spec.surface_local_half_extents_xy is None
        ):
            return obb

        pose = np.asarray(pose_7d, dtype=float)
        rot = quat_to_matrix(pose[3:7])
        support_center_xy = np.zeros(2, dtype=float)
        if spec.surface_local_center_xy is not None:
            local_center_xy = np.asarray(spec.surface_local_center_xy, dtype=float)
            if local_center_xy.shape == (2,):
                support_center_xy = local_center_xy
        center_xy = np.asarray(center_xy, dtype=float) + (
            rot[:2, :2] @ support_center_xy
        )

        half_extents = np.asarray(full_half_extents, dtype=float)
        if spec.surface_local_half_extents_xy is not None:
            support_half = np.asarray(
                spec.surface_local_half_extents_xy,
                dtype=float,
            )
            if support_half.shape == (2,) and np.all(support_half > 1e-6):
                half_extents = support_half
        return (
            center_xy.astype(float),
            np.asarray(axes, dtype=float),
            half_extents.astype(float),
        )

    @staticmethod
    def _obb_intersects_aabb_xy(
        obb_center: np.ndarray,
        obb_axes: np.ndarray,
        obb_half_extents: np.ndarray,
        aabb_min: np.ndarray,
        aabb_max: np.ndarray,
    ) -> bool:
        aabb_center = 0.5 * (np.asarray(aabb_min, dtype=float) + np.asarray(aabb_max, dtype=float))
        aabb_half = 0.5 * (np.asarray(aabb_max, dtype=float) - np.asarray(aabb_min, dtype=float))
        delta = aabb_center - np.asarray(obb_center, dtype=float)
        test_axes = [
            obb_axes[:, 0],
            obb_axes[:, 1],
            np.array([1.0, 0.0], dtype=float),
            np.array([0.0, 1.0], dtype=float),
        ]
        for axis in test_axes:
            norm = float(np.linalg.norm(axis))
            if norm <= 1e-8:
                continue
            unit = axis / norm
            obb_radius = float(
                abs(np.dot(unit, obb_axes[:, 0])) * obb_half_extents[0]
                + abs(np.dot(unit, obb_axes[:, 1])) * obb_half_extents[1]
            )
            aabb_radius = float(abs(unit[0]) * aabb_half[0] + abs(unit[1]) * aabb_half[1])
            if abs(float(np.dot(delta, unit))) > obb_radius + aabb_radius:
                return False
        return True

    def _do_randomize(
        self,
    ) -> tuple[
        np.ndarray,
        float,
        list[float],
        list[float],
        str,
        str,
        list[float],
        list[float],
    ]:
        target_idx = int(self._rng.integers(0, len(self._object_specs)))
        target_spec = self._object_specs[target_idx]
        distractor_spec: MomanipObjectSpec | None = None
        if self.config.distractor_enabled:
            distractor_choices = [
                idx for idx in range(len(self._object_specs)) if idx != target_idx
            ]
            distractor_idx = int(self._rng.choice(distractor_choices))
            distractor_spec = self._object_specs[distractor_idx]
        self._target_prim_path = target_spec.prim_path
        self._distractor_prim_path = (
            distractor_spec.prim_path if distractor_spec is not None else None
        )

        spawn_pose_7d, robot_yaw, target_support_pos, placement_mode = (
            self._sample_robot_and_target_with_nav_path()
        )
        robot_xy = spawn_pose_7d[:2]
        target_quat = self._sample_object_quat(
            target_spec,
            placement_mode=placement_mode,
            align_wall_access=True,
        )
        distractor_quat = (
                self._sample_object_quat(distractor_spec)
            if distractor_spec is not None
            else None
        )

        if placement_mode == _PLACEMENT_FLOOR:
            target_pos = [
                target_support_pos[0],
                target_support_pos[1],
                self.config.object_drop_z,
            ]
            self._last_target_support_z = 0.0
        else:
            target_support_pos = self._adjust_target_support_for_object_footprint(
                target_support_pos,
                target_spec,
                target_quat,
                placement_mode=str(placement_mode),
            )
            target_pos = self._object_spawn_position_on_surface(
                target_support_pos,
                target_spec,
                target_quat,
            )
            self._last_target_support_z = float(target_support_pos[2])

        distractor_pos = None
        if distractor_spec is not None and distractor_quat is not None:
            distractor_pos = self._sample_distractor_position(
                robot_xy=robot_xy,
                robot_yaw=robot_yaw,
                placement_mode=placement_mode,
                target_support_pos=target_support_pos,
                distractor_spec=distractor_spec,
                distractor_quat=distractor_quat,
            )
            self._distractor_initial_quat = list(distractor_quat)
        else:
            self._distractor_initial_quat = None

        return (
            spawn_pose_7d,
            robot_yaw,
            target_pos,
            target_quat,
            placement_mode,
            self._distractor_prim_path,
            distractor_pos,
            distractor_quat,
        )

    def _object_spawn_position_on_surface(
        self,
        support_pos: list[float],
        spec: MomanipObjectSpec,
        quat_xyzw: list[float],
        *,
        platform_spec: MomanipPlatformSpec | None = None,
    ) -> list[float]:
        surface_z = float(support_pos[2])
        spawn_surface_z = surface_z
        support_platform = platform_spec or self._active_platform_spec
        if (
            support_platform is not None
            and support_platform.object_spawn_surface_z is not None
        ):
            spawn_surface_z = float(support_platform.object_spawn_surface_z)
            override_payload = {
                "asset": Path(support_platform.source).name,
                "support_z": float(surface_z),
                "spawn_surface_z": float(spawn_surface_z),
                "source": "platform_spec",
            }
            if platform_spec is None or platform_spec is self._active_platform_spec:
                self.task_info["target_spawn_surface_z_override"] = override_payload
        spawn_clearance = self._object_furniture_spawn_clearance(spec)
        body_z = spawn_surface_z + spawn_clearance
        if spec.dimensions is not None and spec.geometry_center is not None:
            dims = np.asarray(spec.dimensions, dtype=float)
            center = np.asarray(spec.geometry_center, dtype=float)
            if dims.shape == (3,) and center.shape == (3,):
                half = 0.5 * dims
                signs = np.array(
                    [
                        [sx, sy, sz]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz in (-1.0, 1.0)
                    ],
                    dtype=float,
                )
                corners_local = center[None, :] + signs * half[None, :]
                rot = quat_to_matrix(np.asarray(quat_xyzw, dtype=float))
                min_rel_z = float(np.min((corners_local @ rot.T)[:, 2]))
                body_z = (
                    spawn_surface_z
                    + spawn_clearance
                    - min_rel_z
                )
        return [float(support_pos[0]), float(support_pos[1]), float(body_z)]

    def _object_furniture_spawn_clearance(self, spec: MomanipObjectSpec) -> float:
        default_clearance = max(0.0, float(self.config.furniture_drop_offset))
        if spec.dimensions is None:
            return default_clearance
        dims = np.asarray(spec.dimensions, dtype=float)
        if dims.shape != (3,) or np.any(dims <= 1e-6):
            return default_clearance
        min_xy = float(np.min(dims[:2]))
        max_xy = float(np.max(dims[:2]))
        height = float(dims[2])
        is_long_thin = max_xy > 2.5 * min_xy and height <= 0.075
        is_flat_thin = height < 0.55 * min_xy
        is_tall_slender = height > 2.8 * max_xy and max_xy <= 0.08
        label_values = [
            str(getattr(spec, "object_id", "")),
            str(getattr(spec, "name", "")),
            str(getattr(spec, "category", "")),
        ]
        for field_name in ("semantic_categories", "language_names"):
            value = getattr(spec, field_name, None)
            if isinstance(value, (list, tuple, set)):
                label_values.extend(str(item) for item in value)
            elif value:
                label_values.append(str(value))
        labels = " ".join(value.lower() for value in label_values)
        is_short_flat_sided_container = (
            height >= 1.8 * max_xy
            and height <= 0.22
            and max_xy <= 0.095
            and min_xy <= 0.055
            and any(
                key in labels
                for key in (
                    "bottle",
                    "hygiene",
                    "listerine",
                    "mouthwash",
                    "oral_care",
                    "personal_care",
                    "travel_size_bottle",
                )
            )
        )
        if (
            is_long_thin
            or is_flat_thin
            or is_tall_slender
            or is_short_flat_sided_container
        ):
            clearance = min(default_clearance, 0.004)
            self.task_info["target_furniture_spawn_clearance"] = float(clearance)
            self.task_info["target_furniture_spawn_clearance_reason"] = (
                "thin_or_tall_slender_or_short_flat_sided_object"
            )
            return float(clearance)
        return default_clearance

    def _adjust_target_support_for_object_footprint(
        self,
        support_pos: list[float],
        spec: MomanipObjectSpec,
        quat_xyzw: list[float],
        *,
        placement_mode: str,
    ) -> list[float]:
        if (
            placement_mode == _PLACEMENT_FLOOR
            or spec.dimensions is None
            or spec.geometry_center is None
        ):
            return support_pos
        obb = self._active_platform_support_obb_for_placement(str(placement_mode))
        if obb is None:
            self.task_info["target_support_footprint_adjustment_skipped"] = {
                "reason": "missing_active_platform_support_obb",
                "placement_mode": str(placement_mode),
            }
            return support_pos

        dims = np.asarray(spec.dimensions, dtype=float)
        center = np.asarray(spec.geometry_center, dtype=float)
        if dims.shape != (3,) or center.shape != (3,):
            return support_pos

        center_xy, axes, half_extents = obb
        half = 0.5 * dims
        signs = np.asarray(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=float,
        )
        corners_local = center[None, :] + signs * half[None, :]
        rot = quat_to_matrix(np.asarray(quat_xyzw, dtype=float))
        corner_offsets_world_xy = (corners_local @ rot.T)[:, :2]
        corner_offsets_platform = corner_offsets_world_xy @ axes
        min_offset = np.min(corner_offsets_platform, axis=0)
        max_offset = np.max(corner_offsets_platform, axis=0)

        margin = max(0.0, float(self.config.furniture_surface_margin))
        lower = -np.asarray(half_extents, dtype=float) + margin - min_offset
        upper = np.asarray(half_extents, dtype=float) - margin - max_offset
        for axis in range(2):
            if upper[axis] < lower[axis]:
                midpoint = 0.5 * (lower[axis] + upper[axis])
                lower[axis] = midpoint
                upper[axis] = midpoint

        support_xy = np.asarray(support_pos[:2], dtype=float)
        support_local = axes.T @ (support_xy - center_xy)
        adjusted_local = np.clip(support_local, lower, upper)
        if float(np.linalg.norm(adjusted_local - support_local)) <= 1e-8:
            return support_pos

        adjusted_xy = center_xy + axes @ adjusted_local
        self.task_info["target_support_footprint_adjustment"] = {
            "object_id": spec.object_id,
            "original_local_xy": [float(v) for v in support_local],
            "adjusted_local_xy": [float(v) for v in adjusted_local],
            "lower_local_xy": [float(v) for v in lower],
            "upper_local_xy": [float(v) for v in upper],
            "footprint_min_offset_xy": [float(v) for v in min_offset],
            "footprint_max_offset_xy": [float(v) for v in max_offset],
        }
        return [
            float(adjusted_xy[0]),
            float(adjusted_xy[1]),
            float(support_pos[2]),
        ]

    def _platform_surface_margin(
        self,
        platform_spec: MomanipPlatformSpec | None,
    ) -> float:
        """Return the established shared support-surface edge margin."""

        return max(0.0, float(self.config.furniture_surface_margin))

    def _sample_robot_and_target_with_nav_path(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        if bool(self.config.far_spawn_enabled):
            return self._sample_far_robot_and_target_with_nav_path()

        require_visibility = bool(
            self.config.no_far_spawn_require_platform_visibility
        )
        validate_nav_path = bool(self.config.validate_initial_nav_path)
        self.task_info["no_far_spawn_visibility_enabled"] = bool(
            require_visibility
        )

        if not validate_nav_path and not require_visibility:
            return self._sample_robot_and_target_for_active_platform()

        last_sample: tuple[np.ndarray, float, list[float], str] | None = None
        last_visible_sample: tuple[np.ndarray, float, list[float], str] | None = None
        visibility_failures = 0
        nav_failures = 0
        deadline = time.monotonic() + max(
            float(self.config.nav_path_validation_timeout_s),
            0.0,
        )
        retries = max(1, int(self.config.nav_path_validation_retries))
        if require_visibility:
            retries = max(retries, int(self.config.no_far_spawn_visibility_retries))
        for _ in range(retries):
            if validate_nav_path and time.monotonic() >= deadline:
                break
            sample = self._sample_robot_and_target_for_active_platform(
                deadline=deadline
            )
            last_sample = sample
            spawn_pose_7d, _robot_yaw, target_support_pos, placement_mode = sample
            if require_visibility:
                visible, visibility_metrics = (
                    self._no_far_spawn_platform_visibility_ok(
                        robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                        target_xy=np.asarray(target_support_pos[:2], dtype=float),
                        placement_mode=str(placement_mode),
                    )
                )
                self.task_info["no_far_spawn_visibility_last"] = visibility_metrics
                if not visible:
                    visibility_failures += 1
                    continue
                last_visible_sample = sample

            if not validate_nav_path:
                self._initial_nav_validation_failed = False
                self._initial_nav_validation_failure_reason = None
                self.task_info["no_far_spawn_visibility_failures"] = int(
                    visibility_failures
                )
                self.task_info["no_far_spawn_nav_failures"] = int(nav_failures)
                return sample

            platform_route_required = (
                bool(self.config.no_far_spawn_wall_route_validation)
                and str(placement_mode) != _PLACEMENT_FLOOR
                and self._active_platform_obb is not None
            )
            nav_ok = (
                self._no_far_spawn_access_route_ok(
                    robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                    target_xy=np.asarray(target_support_pos[:2], dtype=float),
                    placement_mode=str(placement_mode),
                    deadline=deadline,
                )
                if platform_route_required
                else self._has_initial_nav_path(
                    robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                    target_xy=np.asarray(target_support_pos[:2], dtype=float),
                    placement_mode=str(placement_mode),
                    deadline=deadline,
                )
            )
            if nav_ok:
                self._initial_nav_validation_failed = False
                self._initial_nav_validation_failure_reason = None
                self.task_info["no_far_spawn_visibility_failures"] = int(
                    visibility_failures
                )
                self.task_info["no_far_spawn_nav_failures"] = int(nav_failures)
                return sample
            if bool(self.config.no_far_spawn_wall_stand_fallback):
                fallback_sample = self._access_spawn_from_sample(sample)
                if fallback_sample is not None:
                    fallback_pose, _fallback_yaw, fallback_target, fallback_mode = (
                        fallback_sample
                    )
                    if self._no_far_spawn_access_route_ok(
                        robot_xy=np.asarray(fallback_pose[:2], dtype=float),
                        target_xy=np.asarray(fallback_target[:2], dtype=float),
                        placement_mode=str(fallback_mode),
                        deadline=deadline,
                    ):
                        self._initial_nav_validation_failed = False
                        self._initial_nav_validation_failure_reason = None
                        self.task_info["no_far_spawn_visibility_failures"] = int(
                            visibility_failures
                        )
                        self.task_info["no_far_spawn_nav_failures"] = int(
                            nav_failures
                        )
                        self.task_info["no_far_spawn_wall_stand_fallback_used"] = True
                        return fallback_sample
            nav_failures += 1

        self._initial_nav_validation_failed = True
        if require_visibility and last_visible_sample is None:
            self._initial_nav_validation_failure_reason = (
                "no_far_spawn_platform_not_visible_after_"
                f"{retries}_samples"
            )
        else:
            self._initial_nav_validation_failure_reason = (
                "initial_nav_path_validation_timeout"
                if validate_nav_path and time.monotonic() >= deadline
                else f"no_initial_nav_path_after_{retries}_samples"
            )
        self.task_info["no_far_spawn_visibility_failures"] = int(
            visibility_failures
        )
        self.task_info["no_far_spawn_nav_failures"] = int(nav_failures)
        if (
            validate_nav_path
            and bool(self.config.no_far_spawn_wall_stand_fallback)
            and last_visible_sample is not None
        ):
            fallback_sample = self._access_spawn_from_sample(last_visible_sample)
            if fallback_sample is not None:
                self.task_info["no_far_spawn_wall_stand_fallback_used"] = True
                return fallback_sample
        if last_visible_sample is not None and not validate_nav_path:
            return last_visible_sample
        if last_sample is None:
            return self._sample_robot_and_target_for_active_platform()
        return last_sample

    def _no_far_spawn_platform_visibility_ok(
        self,
        *,
        robot_xy: np.ndarray,
        target_xy: np.ndarray,
        placement_mode: str,
    ) -> tuple[bool, dict[str, Any]]:
        points = self._no_far_spawn_visibility_points(
            target_xy=target_xy,
            placement_mode=placement_mode,
        )
        failures: list[dict[str, Any]] = []
        for label, point_xy in points:
            ok, metrics = self._segment_visible_against_static_scene(
                robot_xy,
                point_xy,
            )
            item = {
                "label": str(label),
                "point_xy": [float(point_xy[0]), float(point_xy[1])],
                **metrics,
            }
            if ok:
                item["ok"] = True
                return True, item
            item["ok"] = False
            failures.append(item)
        return False, {
            "ok": False,
            "reason": "no_visible_platform_point",
            "checked_points": len(points),
            "failures": failures[:6],
        }

    def _no_far_spawn_visibility_points(
        self,
        *,
        target_xy: np.ndarray,
        placement_mode: str,
    ) -> list[tuple[str, np.ndarray]]:
        target = np.asarray(target_xy, dtype=float)[:2]
        points: list[tuple[str, np.ndarray]] = [("target", target)]
        if placement_mode == _PLACEMENT_FLOOR or self._active_platform_obb is None:
            return points

        center_xy, axes, half_extents = self._active_platform_obb
        center = np.asarray(center_xy, dtype=float)[:2]
        points.append(("platform_center", center))

        if self._active_platform_access_axis is not None:
            axis = int(self._active_platform_access_axis)
            access_dir = self._signed_access_dir_from_axes(axes, axis)
            if access_dir is not None:
                side_dir = np.asarray(axes[:, 1 - axis], dtype=float)
                side_norm = float(np.linalg.norm(side_dir))
                if side_norm > 1e-6:
                    side_dir = side_dir / side_norm
                    front = center + access_dir * float(half_extents[axis])
                    points.append(("platform_access_edge", front))
                    side_half = float(half_extents[1 - axis])
                    points.append(
                        (
                            "platform_access_corner_l",
                            front + side_dir * side_half,
                        )
                    )
                    points.append(
                        (
                            "platform_access_corner_r",
                            front - side_dir * side_half,
                        )
                    )
        return points

    def _segment_visible_against_static_scene(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
    ) -> tuple[bool, dict[str, Any]]:
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        delta = goal - start
        distance = float(np.linalg.norm(delta))
        step = max(float(self.config.no_far_spawn_visibility_sample_step), 1e-4)
        n_steps = max(1, int(np.ceil(distance / step)))
        clearance = max(
            0.0,
            float(self.config.no_far_spawn_visibility_obstacle_clearance),
        )
        # Pack once per segment, preserving input order and observing scene
        # updates immediately. The old loop repacked each AABB at every point.
        bounds = np.asarray([
            (np.asarray(lo, dtype=float)[:2], np.asarray(hi, dtype=float)[:2])
            for lo, hi in self._scene_obstacle_aabbs_xyz
        ], dtype=float).reshape(-1, 2, 2)
        min_obstacle_clearance = float("inf")
        closest: dict[str, Any] | None = None
        for idx, alpha in enumerate(np.linspace(0.0, 1.0, n_steps + 1)):
            point = (1.0 - float(alpha)) * start + float(alpha) * goal
            if not self._navmesh_sampler._is_point_in_navmesh_xy(point):
                return False, {
                    "reason": "navmesh",
                    "distance": distance,
                    "sample_index": int(idx),
                    "sample_alpha": float(alpha),
                    "sample_xy": [float(point[0]), float(point[1])],
                }
            if not len(bounds):
                continue
            distances = self._navmesh_sampler._points_aabb_signed_distances_xy(
                point, bounds[:, 0], bounds[:, 1]
            )
            rejected = np.flatnonzero(distances < clearance)
            if len(rejected):
                # Preserve the scalar loop's first rejection, not the deepest
                # overlap among all boxes at this sample.
                obstacle_idx = int(rejected[0])
                return False, {
                    "reason": "obstacle_aabb",
                    "distance": distance,
                    "clearance": float(distances[obstacle_idx]),
                    "required_clearance": float(clearance),
                    "obstacle_index": obstacle_idx,
                    "sample_index": int(idx),
                    "sample_alpha": float(alpha),
                    "sample_xy": [float(point[0]), float(point[1])],
                }
            finite_order = np.where(np.isnan(distances), np.inf, distances)
            obstacle_idx = int(np.argmin(finite_order))
            signed = float(finite_order[obstacle_idx])
            if signed < min_obstacle_clearance:
                min_obstacle_clearance = signed
                closest = {
                    "obstacle_index": obstacle_idx,
                    "sample_index": int(idx),
                    "sample_alpha": float(alpha),
                    "sample_xy": [float(point[0]), float(point[1])],
                }
        return True, {
            "reason": None,
            "distance": distance,
            "min_obstacle_clearance": float(min_obstacle_clearance),
            "closest": closest,
        }

    def _sample_far_robot_and_target_with_nav_path(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        last_sample: tuple[np.ndarray, float, list[float], str] | None = None
        deadline = time.monotonic() + max(
            float(self.config.nav_path_validation_timeout_s),
            0.0,
        )
        for _ in range(max(1, int(self.config.nav_path_validation_retries))):
            if (
                bool(self.config.validate_initial_nav_path)
                and time.monotonic() >= deadline
            ):
                break
            sample = self._sample_robot_and_target_for_active_platform(
                deadline=deadline
            )
            _near_spawn_pose_7d, _near_yaw, target_support_pos, placement_mode = sample
            far_pose = self._sample_far_robot_pose(
                target_xy=np.asarray(target_support_pos[:2], dtype=float),
                placement_mode=str(placement_mode),
            )
            if far_pose is None:
                continue

            far_yaw = float(
                np.arctan2(
                    float(target_support_pos[1]) - float(far_pose[1]),
                    float(target_support_pos[0]) - float(far_pose[0]),
                )
            )
            quat = _yaw_to_quat_xyzw(far_yaw)
            far_pose[2] = _CHASSIS_Z
            far_pose[3:7] = np.asarray(quat, dtype=float)
            far_sample = (
                far_pose,
                far_yaw,
                target_support_pos,
                str(placement_mode),
            )
            last_sample = far_sample

            robot_xy = np.asarray(far_pose[:2], dtype=float)
            target_xy = np.asarray(target_support_pos[:2], dtype=float)
            self.task_info["far_spawn_enabled"] = True
            self.task_info["far_spawn_distance"] = float(
                np.linalg.norm(robot_xy - target_xy)
            )
            self.task_info["far_spawn_distance_min"] = float(
                self.config.far_spawn_distance_min
            )
            self.task_info["far_spawn_distance_max"] = float(
                self.config.far_spawn_distance_max
            )
            if not bool(self.config.validate_initial_nav_path):
                self._initial_nav_validation_failed = False
                self._initial_nav_validation_failure_reason = None
                return far_sample

            if self._has_initial_nav_path(
                robot_xy=robot_xy,
                target_xy=target_xy,
                placement_mode=str(placement_mode),
                deadline=deadline,
            ):
                self._initial_nav_validation_failed = False
                self._initial_nav_validation_failure_reason = None
                return far_sample

        self._initial_nav_validation_failed = True
        self._initial_nav_validation_failure_reason = (
            "far_spawn_initial_nav_path_validation_timeout"
            if bool(self.config.validate_initial_nav_path)
            and time.monotonic() >= deadline
            else (
                "no_far_initial_nav_path_after_"
                f"{self.config.nav_path_validation_retries}_samples"
            )
        )
        if last_sample is not None:
            return last_sample
        self.task_info["far_spawn_enabled"] = False
        self.task_info["far_spawn_failure_reason"] = "no_far_spawn_candidate"
        return self._sample_robot_and_target_for_active_platform()

    def _sample_robot_and_target_for_active_platform(
        self,
        *,
        deadline: float | None = None,
    ) -> tuple[np.ndarray, float, list[float], str]:
        if getattr(self.config, "spatial_platform_sampling_enabled", False):
            from .spatial_platform_sampling import sample_start_witness
            proposal = sample_start_witness(self)
            if proposal is not None:
                return proposal
        self._activate_open_seat_front_access_if_available()
        if self._active_platform_access_dir_xy is None:
            if not bool(
                self.config.platform_open_spawn_target_reachability_validation
            ):
                sample = super()._sample_robot_and_target()
                return self._clamp_target_support_to_active_platform_rect(
                    sample,
                    context="open_random",
                )
            last_sample: tuple[np.ndarray, float, list[float], str] | None = None
            failures = 0
            retries = max(1, int(self.config.platform_open_spawn_surface_retries))
            for _ in range(retries):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                sample = super()._sample_robot_and_target()
                sample = self._clamp_target_support_to_active_platform_rect(
                    sample,
                    context="open_random",
                )
                last_sample = sample
                spawn_pose_7d, _robot_yaw, target_support_pos, placement_mode = sample
                if self._target_support_graspable_from_open_access(
                    target_support_pos,
                    robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                    placement_mode=str(placement_mode),
                    deadline=deadline,
                ):
                    self.task_info["active_platform_open_target_sample_failures"] = (
                        int(failures)
                    )
                    return sample
                failures += 1
            self.task_info["active_platform_open_target_sample_failures"] = int(
                failures
            )
            return (
                last_sample
                if last_sample is not None
                else self._clamp_target_support_to_active_platform_rect(
                    super()._sample_robot_and_target(),
                    context="open_random",
                )
            )
        last_sample: tuple[np.ndarray, float, list[float], str] | None = None
        retries = max(1, int(self.config.platform_wall_spawn_surface_retries))
        for _ in range(retries):
            if deadline is not None and time.monotonic() >= deadline:
                break
            sample = super()._sample_robot_and_target()
            sample = self._bias_wall_target_support_toward_access(sample)
            sample = self._clamp_target_support_to_active_platform_rect(
                sample,
                context="wall_access",
            )
            last_sample = sample
            _spawn_pose_7d, _robot_yaw, target_support_pos, placement_mode = sample
            if self._target_support_on_active_platform_access_side(
                target_support_pos,
                placement_mode=str(placement_mode),
            ) and self._target_support_graspable_from_wall_access(
                target_support_pos,
                placement_mode=str(placement_mode),
                deadline=deadline,
            ):
                return sample
        return (
            last_sample
            if last_sample is not None
            else super()._sample_robot_and_target()
        )

    def _activate_open_seat_front_access_if_available(self) -> None:
        if (
            self._active_platform_access_dir_xy is not None
            or self._active_platform_spec is None
            or not bool(self._active_platform_spec.seat_only)
            or self._active_platform_obb is None
        ):
            return
        front_dir = self._furniture_sampler.get_front_dir_xy(
            self._active_platform_spec.prim_path
        )
        if front_dir is None:
            return
        front_dir = np.asarray(front_dir, dtype=float)[:2]
        front_norm = float(np.linalg.norm(front_dir))
        if front_norm <= 1e-6:
            return
        front_dir = front_dir / front_norm

        _center_xy, axes, _half_extents = self._active_platform_obb
        dots = [
            float(np.dot(front_dir, np.asarray(axes[:, idx], dtype=float)))
            for idx in range(2)
        ]
        axis = int(np.argmax(np.abs(dots)))
        sign = 1.0 if dots[axis] >= 0.0 else -1.0
        access_dir = sign * np.asarray(axes[:, axis], dtype=float)
        access_norm = float(np.linalg.norm(access_dir))
        if access_norm <= 1e-6:
            return
        access_dir = access_dir / access_norm

        self._active_platform_access_dir_xy = access_dir
        self._active_platform_access_axis = axis
        self._active_platform_access_sign = sign
        self.task_info["active_platform_open_front_access_enabled"] = True
        self.task_info["active_platform_open_front_access"] = {
            "axis": int(axis),
            "sign": float(sign),
            "front_dir_xy": [float(front_dir[0]), float(front_dir[1])],
            "access_dir_xy": [float(access_dir[0]), float(access_dir[1])],
            "axis_alignment": float(abs(dots[axis])),
        }

    def _active_platform_obb_for_placement(
        self,
        placement_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self._active_platform_obb is not None:
            return self._active_platform_obb
        if self._active_platform_spec is None:
            return None
        if str(placement_mode) != str(self._active_platform_spec.prim_path):
            return None
        oriented_rects = getattr(self._furniture_sampler, "_oriented_rects", {})
        rect = oriented_rects.get(str(placement_mode)) if isinstance(oriented_rects, dict) else None
        if rect is None:
            return None
        center_xy, axes, half_extents = rect
        recovered = (
            np.asarray(center_xy, dtype=float)[:2],
            np.asarray(axes, dtype=float),
            np.asarray(half_extents, dtype=float)[:2],
        )
        if recovered[1].shape != (2, 2) or recovered[2].shape != (2,):
            return None
        self._active_platform_obb = recovered
        self.task_info["active_platform_obb_recovered_from_surface_sampler"] = True
        return recovered

    def _active_platform_support_obb_for_placement(
        self,
        placement_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if (
            self._active_platform_spec is None
            or str(placement_mode) != str(self._active_platform_spec.prim_path)
        ):
            return None

        base_obb = self._active_platform_obb_for_placement(str(placement_mode))
        if base_obb is None:
            return None
        center_xy, axes, half_extents = base_obb
        support_center_xy = np.asarray(center_xy, dtype=float).copy()
        support_half_extents = np.asarray(half_extents, dtype=float).copy()

        if self._active_platform_spec.surface_local_center_xy is not None:
            local_center_xy = np.asarray(
                self._active_platform_spec.surface_local_center_xy,
                dtype=float,
            )
            if local_center_xy.shape == (2,):
                support_center_xy = support_center_xy + np.asarray(axes) @ local_center_xy
        if self._active_platform_spec.surface_local_half_extents_xy is not None:
            local_half_extents = np.asarray(
                self._active_platform_spec.surface_local_half_extents_xy,
                dtype=float,
            )
            if local_half_extents.shape == (2,) and np.all(local_half_extents > 1e-6):
                support_half_extents = local_half_extents

        support_obb = (
            support_center_xy.astype(float),
            np.asarray(axes, dtype=float),
            support_half_extents.astype(float),
        )
        if support_obb[1].shape != (2, 2) or support_obb[2].shape != (2,):
            return None
        self.task_info["active_platform_support_obb_center_xy"] = [
            float(value) for value in support_obb[0]
        ]
        self.task_info["active_platform_support_obb_axes_xy"] = [
            [float(value) for value in row] for row in support_obb[1]
        ]
        self.task_info["active_platform_support_obb_half_extents_xy"] = [
            float(value) for value in support_obb[2]
        ]
        return support_obb

    def _clamp_target_support_to_active_platform_rect(
        self,
        sample: tuple[np.ndarray, float, list[float], str],
        *,
        context: str,
    ) -> tuple[np.ndarray, float, list[float], str]:
        spawn_pose_7d, robot_yaw, target_support_pos, placement_mode = sample
        if str(placement_mode) == _PLACEMENT_FLOOR:
            return sample
        obb = self._active_platform_support_obb_for_placement(str(placement_mode))
        if obb is None:
            self.task_info["target_support_platform_rect_clamp_skipped"] = {
                "context": str(context),
                "reason": "missing_active_platform_support_obb",
            }
            return sample
        center_xy, axes, half_extents = obb
        margin = max(0.0, float(self.config.furniture_surface_margin))
        lower = -np.asarray(half_extents, dtype=float) + margin
        upper = np.asarray(half_extents, dtype=float) - margin
        for axis in range(2):
            if upper[axis] < lower[axis]:
                midpoint = 0.5 * (lower[axis] + upper[axis])
                lower[axis] = midpoint
                upper[axis] = midpoint
        target_xy = np.asarray(target_support_pos[:2], dtype=float)
        local = axes.T @ (target_xy - np.asarray(center_xy, dtype=float)[:2])
        clipped = np.clip(local, lower, upper)
        self.task_info["target_support_platform_rect_clamp_check"] = {
            "context": str(context),
            "local_xy": [float(value) for value in local],
            "clipped_local_xy": [float(value) for value in clipped],
            "lower_local_xy": [float(value) for value in lower],
            "upper_local_xy": [float(value) for value in upper],
            "adjusted": bool(float(np.linalg.norm(clipped - local)) > 1e-8),
        }
        if float(np.linalg.norm(clipped - local)) <= 1e-8:
            return sample

        adjusted_xy = np.asarray(center_xy, dtype=float)[:2] + axes @ clipped
        adjusted_target = [
            float(adjusted_xy[0]),
            float(adjusted_xy[1]),
            float(target_support_pos[2]),
        ]
        adjusted_spawn = np.asarray(spawn_pose_7d, dtype=float).copy()
        delta = np.asarray(adjusted_target[:2], dtype=float) - adjusted_spawn[:2]
        if float(np.linalg.norm(delta)) > 1e-6:
            robot_yaw = float(np.arctan2(delta[1], delta[0]))
            adjusted_spawn[3:7] = np.asarray(
                _yaw_to_quat_xyzw(robot_yaw),
                dtype=float,
            )
        self.task_info["target_support_platform_rect_clamp"] = {
            "context": str(context),
            "original_local_xy": [float(value) for value in local],
            "clipped_local_xy": [float(value) for value in clipped],
            "lower_local_xy": [float(value) for value in lower],
            "upper_local_xy": [float(value) for value in upper],
        }
        return adjusted_spawn, robot_yaw, adjusted_target, str(placement_mode)

    def _bias_wall_target_support_toward_access(
        self,
        sample: tuple[np.ndarray, float, list[float], str],
    ) -> tuple[np.ndarray, float, list[float], str]:
        if (
            self._active_platform_obb is None
            or self._active_platform_access_axis is None
        ):
            return sample
        spawn_pose_7d, robot_yaw, target_support_pos, placement_mode = sample
        if str(placement_mode) == _PLACEMENT_FLOOR:
            return sample
        support_obb = self._active_platform_support_obb_for_placement(
            str(placement_mode)
        )
        if support_obb is None:
            return sample
        center_xy, axes, half_extents = support_obb
        axis = int(self._active_platform_access_axis)
        half = float(half_extents[axis])
        if half <= 1e-6:
            return sample

        lower, upper = self._signed_wall_target_access_range(half)

        local = axes.T @ (
            np.asarray(target_support_pos[:2], dtype=float) - center_xy
        )
        original_local = local.copy()
        local[axis] = float(self._rng.uniform(lower, upper))

        lateral_axis = 1 - axis
        lateral_half = float(half_extents[lateral_axis])
        margin = max(0.0, float(self.config.furniture_surface_margin))
        if lateral_half > 1e-6:
            lateral_ratio = float(
                np.clip(
                    self.config.platform_wall_spawn_target_lateral_max_ratio,
                    0.0,
                    1.0,
                )
            )
            lateral_limit = min(
                max(0.0, lateral_half - margin),
                max(0.0, lateral_half * lateral_ratio),
            )
            lateral_lower = -lateral_limit
            lateral_upper = lateral_limit
            if lateral_upper >= lateral_lower:
                local[lateral_axis] = float(
                    np.clip(local[lateral_axis], lateral_lower, lateral_upper)
                )
                self.task_info["active_platform_target_lateral_bias_range"] = [
                    float(lateral_lower),
                    float(lateral_upper),
                ]

        target_xy = center_xy + axes @ local
        adjusted_target = [
            float(target_xy[0]),
            float(target_xy[1]),
            float(target_support_pos[2]),
        ]

        adjusted_spawn = np.asarray(spawn_pose_7d, dtype=float).copy()
        delta = np.asarray(adjusted_target[:2], dtype=float) - adjusted_spawn[:2]
        if float(np.linalg.norm(delta)) > 1e-6:
            robot_yaw = float(np.arctan2(delta[1], delta[0]))
            adjusted_spawn[3:7] = np.asarray(
                _yaw_to_quat_xyzw(robot_yaw),
                dtype=float,
            )

        self.task_info["active_platform_target_access_original_local_xy"] = [
            float(value) for value in original_local
        ]
        self.task_info["active_platform_target_access_biased_local_xy"] = [
            float(value) for value in local
        ]
        self.task_info["active_platform_target_access_bias_range"] = [
            float(lower),
            float(upper),
        ]
        return adjusted_spawn, robot_yaw, adjusted_target, str(placement_mode)

    def _wall_target_access_range(self, half: float) -> tuple[float, float]:
        half = max(0.0, float(half))
        margin = max(0.0, float(self.config.furniture_surface_margin))
        min_ratio = float(
            np.clip(
                self.config.platform_wall_spawn_target_access_min_ratio,
                -1.0,
                1.0,
            )
        )
        max_ratio = float(
            np.clip(
                self.config.platform_wall_spawn_target_access_max_ratio,
                min_ratio,
                1.0,
            )
        )
        lower = max(-half + margin, half * min_ratio)
        upper = min(half - margin, half * max_ratio)
        if upper < lower:
            available_lower = -half + margin
            available_upper = half - margin
            if available_upper >= available_lower:
                fallback = float(np.clip(0.0, available_lower, available_upper))
            else:
                fallback = 0.0
            lower = upper = fallback
        return float(lower), float(upper)

    def _target_support_graspable_from_wall_access(
        self,
        target_support_pos: list[float],
        *,
        placement_mode: str,
        deadline: float | None = None,
    ) -> bool:
        if (
            not bool(self.config.platform_wall_spawn_target_reachability_validation)
            or placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_obb is None
            or self._active_platform_access_axis is None
        ):
            return True
        _center_xy, axes, _half_extents = self._active_platform_obb
        ok, metrics = self._wall_target_xy_has_valid_stand(
            np.asarray(target_support_pos[:2], dtype=float),
            axes=axes,
            access_axis=int(self._active_platform_access_axis),
            deadline=deadline,
        )
        self.task_info["active_platform_target_graspable_from_access"] = bool(ok)
        self.task_info["active_platform_target_valid_stand_count"] = int(
            metrics.get("valid_stands", 0)
        )
        self.task_info["active_platform_target_stand_validation"] = metrics
        return ok

    def _target_support_graspable_from_open_access(
        self,
        target_support_pos: list[float],
        *,
        robot_xy: np.ndarray | None,
        placement_mode: str,
        deadline: float | None = None,
    ) -> bool:
        if (
            not bool(self.config.platform_open_spawn_target_reachability_validation)
            or placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_obb is None
        ):
            return True
        min_valid = max(
            1,
            int(self.config.platform_open_spawn_min_valid_target_stands),
        )
        candidates = self._target_access_stand_candidates(
            np.asarray(target_support_pos[:2], dtype=float),
            robot_xy=robot_xy,
            placement_mode=str(placement_mode),
            deadline=deadline,
            max_valid_candidates=min_valid,
        )
        valid = 0
        best: dict[str, Any] | None = None
        for checked, item in enumerate(candidates, start=1):
            workspace_ok = bool(item.get("workspace_ok", False))
            collision_free = bool(item.get("collision_free", False))
            if best is None or (workspace_ok and collision_free):
                best = item
            if workspace_ok and collision_free:
                valid += 1
                if valid >= min_valid:
                    self.task_info["active_platform_open_target_graspable"] = True
                    self.task_info["active_platform_open_target_stand_validation"] = {
                        "valid_stands": int(valid),
                        "checked_stands": int(checked),
                        "min_valid_stands": int(min_valid),
                        "best": item,
                    }
                    return True
        self.task_info["active_platform_open_target_graspable"] = False
        self.task_info["active_platform_open_target_stand_validation"] = {
            "valid_stands": int(valid),
            "checked_stands": int(len(candidates)),
            "min_valid_stands": int(min_valid),
            "best": best,
            "reason": "no_collision_free_reachable_stand",
        }
        return False

    def _wall_target_stand_candidates(
        self,
        target_xy: np.ndarray,
        *,
        axes: np.ndarray,
        access_axis: int,
        deadline: float | None = None,
        max_valid_candidates: int | None = None,
        check_navmesh_collision: bool = True,
        stand_distances: tuple[float, ...] | None = None,
    ) -> list[dict[str, Any]]:
        access_dir = self._signed_access_dir_from_axes(axes, access_axis)
        if access_dir is None:
            return []
        side_dir = np.asarray(axes[:, 1 - int(access_axis)], dtype=float)
        side_norm = float(np.linalg.norm(side_dir))
        if side_norm <= 1e-6:
            return []
        side_dir = side_dir / side_norm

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
        valid_candidates = 0
        for distance in (stand_distances if stand_distances is not None else self.config.platform_wall_spawn_target_stand_distances):
            for lateral in self.config.platform_wall_spawn_target_stand_lateral_offsets:
                if deadline is not None and time.monotonic() >= deadline:
                    return candidates
                stand_xy = (
                    np.asarray(target_xy, dtype=float)[:2]
                    + access_dir * float(distance)
                    + side_dir * float(lateral)
                )
                delta = np.asarray(target_xy, dtype=float)[:2] - stand_xy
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
                collision_free = (
                    bool(self._all_wall_stand_points_valid(world_points))
                    if check_navmesh_collision else None
                )
                candidates.append(
                    {
                        "distance": float(distance),
                        "lateral": float(lateral),
                        "stand_xy": [float(stand_xy[0]), float(stand_xy[1])],
                        "robot_yaw": float(robot_yaw),
                        "access_axis": int(access_axis),
                        "access_sign": float(
                            self._active_platform_access_sign_or_one()
                        ),
                        "target_base_xy": [
                            float(target_in_base[0]),
                            float(target_in_base[1]),
                        ],
                        "workspace_ok": bool(workspace_ok),
                        "collision_free": collision_free,
                    }
                )
                if workspace_ok and collision_free:
                    valid_candidates += 1
                    if (
                        max_valid_candidates is not None
                        and valid_candidates >= max_valid_candidates
                    ):
                        return candidates
        return candidates

    def _target_access_uses_wall_edge(self) -> bool:
        """Whether the support's access hint denotes a rectangular wall edge."""
        return self._active_platform_access_axis is not None

    def _target_access_stand_collision_free(self, stand_xy, robot_yaw, world_points):
        return self._all_wall_stand_points_valid(world_points)

    def _target_access_stand_candidates(self, target_xy, *, robot_xy=None,
                                      placement_mode, deadline=None,
                                      max_valid_candidates=None,
                                      check_navmesh_collision=True, respect_access_axis=True,
                                      stand_distances=None):
        candidates, valid = [], 0
        stand_options = {}
        if not check_navmesh_collision:
            stand_options['check_navmesh_collision'] = False
        if not respect_access_axis:
            stand_options['respect_access_axis'] = False
        if stand_distances is not None:
            stand_options['stand_distances'] = stand_distances
        iterator = self._iter_target_access_stand_candidates(
            target_xy, robot_xy=robot_xy, placement_mode=placement_mode,
            deadline=deadline, max_valid_candidates=max_valid_candidates,
            **stand_options)
        try:
            for item in iterator:
                candidates.append(item)
                if item['workspace_ok'] and item['collision_free']:
                    valid += 1
                    if max_valid_candidates is not None and valid >= max_valid_candidates:
                        break
        finally:
            iterator.close()
        return candidates

    def _iter_target_access_stand_candidates(
        self,
        target_xy: np.ndarray,
        *,
        robot_xy: np.ndarray | None = None,
        placement_mode: str,
        deadline: float | None = None,
        max_valid_candidates: int | None = None,
        check_navmesh_collision: bool = True,
        respect_access_axis: bool = True,
        stand_distances: tuple[float, ...] | None = None,
    ) -> Iterator[dict[str, Any]]:
        if (
            placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_obb is None
        ):
            return
        _center_xy, axes, _half_extents = self._active_platform_obb
        if respect_access_axis and self._target_access_uses_wall_edge():
            yield from self._wall_target_stand_candidates(
                target_xy,
                axes=axes,
                access_axis=int(self._active_platform_access_axis),
                deadline=deadline,
                max_valid_candidates=max_valid_candidates,
                check_navmesh_collision=check_navmesh_collision,
                stand_distances=stand_distances,
            )
            return

        target = np.asarray(target_xy, dtype=float)[:2]
        center_xy = np.asarray(self._active_platform_obb[0], dtype=float)[:2]
        directions: list[np.ndarray] = []
        outward = target - center_xy
        if float(np.linalg.norm(outward)) > 1e-6:
            directions.append(outward / float(np.linalg.norm(outward)))
        if robot_xy is not None:
            start_side = np.asarray(robot_xy, dtype=float)[:2] - target
            if float(np.linalg.norm(start_side)) > 1e-6:
                start_side = start_side / float(np.linalg.norm(start_side))
                if not any(
                    float(np.dot(start_side, d)) > 1.0 - 1e-12 for d in directions
                ):
                    directions.append(start_side)

        for angle in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=float)
            # A nearby direction can collide while this fixed sample fits.
            # Changing the approach anchor must not remove angular coverage.
            if any(float(np.dot(direction, d)) > 1.0 - 1e-12 for d in directions):
                continue
            directions.append(direction)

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
        for direction_index, direction in enumerate(directions):
            tangent = np.asarray([-direction[1], direction[0]], dtype=float)
            for distance in (stand_distances if stand_distances is not None else self.config.platform_wall_spawn_target_stand_distances):
                for lateral in self.config.platform_wall_spawn_target_stand_lateral_offsets:
                    if deadline is not None and time.monotonic() >= deadline:
                        return
                    stand_xy = target + direction * float(distance) + tangent * float(
                        lateral
                    )
                    delta = target - stand_xy
                    robot_yaw = float(np.arctan2(delta[1], delta[0]))
                    c, s = float(np.cos(robot_yaw)), float(np.sin(robot_yaw))
                    rot = np.asarray([[c, -s], [s, c]], dtype=float)
                    target_in_base = np.asarray(
                        [
                            c * delta[0] + s * delta[1],
                            -s * delta[0] + c * delta[1],
                        ],
                        dtype=float,
                    )
                    workspace_ok = bool(
                        float(x_min) <= float(target_in_base[0]) <= float(x_max)
                        and float(y_min) <= float(target_in_base[1]) <= float(y_max)
                    )
                    world_points = envelope @ rot.T + stand_xy
                    collision_free = (
                        self._target_access_stand_collision_free(stand_xy, robot_yaw, world_points)
                        if check_navmesh_collision else None
                    )
                    yield {
                            "direction_index": int(direction_index),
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
                            "collision_free": collision_free,
                        }

    def _wall_target_xy_has_valid_stand(
        self,
        target_xy: np.ndarray,
        *,
        axes: np.ndarray,
        access_axis: int,
        deadline: float | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        x_min, x_max = self.config.platform_wall_spawn_target_base_x_range
        y_min, y_max = self.config.platform_wall_spawn_target_base_y_range
        min_valid = max(
            1,
            int(self.config.platform_wall_spawn_min_valid_target_stands),
        )
        valid = 0
        best: dict[str, Any] | None = None
        candidates = self._wall_target_stand_candidates(
            target_xy,
            axes=axes,
            access_axis=access_axis,
            deadline=deadline,
            max_valid_candidates=min_valid,
        )
        if not candidates:
            return False, {"reason": "invalid_access_dir", "valid_stands": 0}
        for checked, item in enumerate(candidates, start=1):
            workspace_ok = bool(item.get("workspace_ok", False))
            collision_free = bool(item.get("collision_free", False))
            if best is None or (workspace_ok and collision_free):
                best = item
            if workspace_ok and collision_free:
                valid += 1
                if valid >= min_valid:
                    return True, {
                        "valid_stands": int(valid),
                        "checked_stands": int(checked),
                        "best": item,
                        "base_x_range": [float(x_min), float(x_max)],
                        "base_y_range": [float(y_min), float(y_max)],
                    }
        return False, {
            "valid_stands": int(valid),
            "checked_stands": int(len(candidates)),
            "best": best,
            "base_x_range": [float(x_min), float(x_max)],
            "base_y_range": [float(y_min), float(y_max)],
            "reason": "no_collision_free_reachable_stand",
        }

    def _no_far_spawn_access_route_ok(
        self,
        *,
        robot_xy: np.ndarray,
        target_xy: np.ndarray,
        placement_mode: str,
        deadline: float,
    ) -> bool:
        if not bool(self.config.no_far_spawn_wall_route_validation):
            return True
        if (
            placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_obb is None
        ):
            return True
        start_target_dist = float(
            np.linalg.norm(
                np.asarray(robot_xy, dtype=float)[:2]
                - np.asarray(target_xy, dtype=float)[:2]
            )
        )
        min_initial_dist = max(
            0.0,
            float(self.config.no_far_spawn_platform_initial_target_dist_min),
        )
        if start_target_dist < min_initial_dist:
            self.task_info["no_far_spawn_wall_route_last"] = {
                "ok": False,
                "reason": "initial_too_close_to_platform_target",
                "distance": float(start_target_dist),
                "min_distance": float(min_initial_dist),
            }
            return False
        if time.monotonic() >= deadline:
            self.task_info["no_far_spawn_wall_route_last"] = {
                "ok": False,
                "reason": "timeout",
            }
            return False

        stands = [
            item
            for item in self._target_access_stand_candidates(
                target_xy,
                robot_xy=robot_xy,
                placement_mode=placement_mode,
                deadline=deadline,
            )
            if bool(item.get("workspace_ok", False))
            and bool(item.get("collision_free", False))
        ]
        if not stands:
            self.task_info["no_far_spawn_wall_route_last"] = {
                "ok": False,
                "reason": "no_valid_wall_stand",
            }
            return False

        robot = np.asarray(robot_xy, dtype=float)[:2]
        stands.sort(
            key=lambda item: (
                float(np.linalg.norm(np.asarray(item["stand_xy"], dtype=float) - robot)),
                abs(float(item.get("lateral", 0.0))),
                float(item.get("distance", 0.0)),
            )
        )
        failures: list[dict[str, Any]] = []
        # XY path search is independent of terminal yaw. Reviewed native
        # witnesses often share XY with several headings; those headings must
        # not spend the entire route-search allowance on the same endpoint.
        paths_by_xy = {}
        checked_stands = 0
        for item in stands:
            if time.monotonic() >= deadline:
                break
            stand_xy = np.asarray(item["stand_xy"], dtype=float)
            key = tuple(float(value) for value in stand_xy)
            if key not in paths_by_xy:
                if len(paths_by_xy) >= 12:
                    continue
                path = self._navmesh_sampler.plan_path_xy(
                    robot,
                    stand_xy,
                    footprint_radius=float(
                        self.config.no_far_spawn_wall_route_footprint_radius
                    ),
                    grid_resolution=float(self.config.no_far_spawn_wall_route_grid_res),
                    padding=float(self.config.nav_path_validation_padding),
                    max_expansions=int(
                        self.config.no_far_spawn_wall_route_max_expansions
                    ),
                    edge_step=float(self.config.no_far_spawn_wall_route_sample_step),
                    shortcut=True,
                    deadline=deadline,
                )
                path_metrics = getattr(self._navmesh_sampler, "last_path_metrics", {})
                paths_by_xy[key] = path, dict(path_metrics)
            path, path_metrics = paths_by_xy[key]
            checked_stands += 1
            if path is None:
                failures.append(
                    {
                        "stand": item,
                        "reason": "path",
                        "path_metrics": dict(path_metrics),
                    }
                )
                continue
            projection_ok, projection = self._rectangle_path_projection_valid(
                path,
                final_yaw=float(item["robot_yaw"]),
            )
            if not projection_ok:
                failures.append(
                    {
                        "stand": item,
                        "reason": "projection",
                        "path_metrics": dict(path_metrics),
                        "projection": projection,
                    }
                )
                continue
            self._validated_nav_goal_xy = [
                float(stand_xy[0]),
                float(stand_xy[1]),
            ]
            self._validated_nav_path_xy = [
                [float(point[0]), float(point[1])]
                for point in (path if path is not None else [])
            ]
            self.task_info["no_far_spawn_wall_route_last"] = {
                "ok": True,
                "stand": item,
                "path_metrics": dict(path_metrics),
                "projection": projection,
                "unique_path_queries": len(paths_by_xy),
                "checked_stands": checked_stands,
            }
            return True

        self.task_info["no_far_spawn_wall_route_last"] = {
            "ok": False,
            "reason": "no_route_to_valid_wall_stand",
            "candidate_stands": len(stands),
            "checked_stands": checked_stands,
            "unique_path_queries": len(paths_by_xy),
            "failures": failures[:4],
        }
        return False

    def _rectangle_path_projection_valid(
        self,
        path: list[np.ndarray],
        *,
        final_yaw: float,
    ) -> tuple[bool, dict[str, Any]]:
        envelope = self._rectangle_perimeter_points_xy(
            front=float(self.config.no_far_spawn_wall_route_envelope_front),
            back=float(self.config.no_far_spawn_wall_route_envelope_back),
            half_width=float(self.config.no_far_spawn_wall_route_envelope_half_width),
            step=float(self.config.no_far_spawn_wall_route_envelope_step),
        )
        if len(path) <= 0 or envelope.size <= 0:
            return False, {"reason": "empty_path_or_envelope"}
        sample_step = max(float(self.config.no_far_spawn_wall_route_sample_step), 1e-4)
        margin = max(float(self.config.no_far_spawn_wall_route_clearance_margin), 0.0)
        min_clearance = float("inf")
        closest: dict[str, Any] | None = None
        checked_frames = 0
        path_points = [np.asarray(point, dtype=float)[:2] for point in path]
        previous_yaw = float(final_yaw)
        if len(path_points) >= 2:
            first_delta = path_points[1] - path_points[0]
            if float(np.linalg.norm(first_delta)) > 1e-6:
                previous_yaw = float(np.arctan2(first_delta[1], first_delta[0]))

        for segment_index in range(max(1, len(path_points) - 1)):
            start = path_points[segment_index]
            if segment_index + 1 < len(path_points):
                goal = path_points[segment_index + 1]
            else:
                goal = start
            delta = goal - start
            distance = float(np.linalg.norm(delta))
            if distance > 1e-6:
                previous_yaw = float(np.arctan2(delta[1], delta[0]))
            yaw = previous_yaw if segment_index + 1 < len(path_points) else final_yaw
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            rot = np.asarray([[c, -s], [s, c]], dtype=float)
            n_steps = max(1, int(np.ceil(distance / sample_step)))
            for alpha in np.linspace(0.0, 1.0, n_steps + 1):
                center_xy = (1.0 - float(alpha)) * start + float(alpha) * goal
                checked_frames += 1
                world_points = envelope @ rot.T + center_xy
                for point_index, point_xy in enumerate(world_points):
                    clearance, reason = self._navmesh_sampler.fast_disk_clearance_xy(
                        point_xy,
                        0.0,
                        extra_clearance=margin,
                    )
                    clearance = float(clearance)
                    if clearance < min_clearance:
                        min_clearance = clearance
                        closest = {
                            "segment_index": int(segment_index),
                            "alpha": float(alpha),
                            "point_index": int(point_index),
                            "point_xy": [
                                float(point_xy[0]),
                                float(point_xy[1]),
                            ],
                            "reason": reason,
                        }
                    if clearance < 0.0:
                        return False, {
                            "ok": False,
                            "reason": reason or "collision",
                            "min_clearance": float(clearance),
                            "required_margin": float(margin),
                            "checked_frames": int(checked_frames),
                            "closest": closest,
                        }
        return True, {
            "ok": True,
            "min_clearance": (
                float(min_clearance) if np.isfinite(min_clearance) else None
            ),
            "required_margin": float(margin),
            "checked_frames": int(checked_frames),
            "closest": closest,
        }

    def _access_spawn_from_sample(
        self,
        sample: tuple[np.ndarray, float, list[float], str],
    ) -> tuple[np.ndarray, float, list[float], str] | None:
        if self._active_platform_obb is None:
            return None
        spawn_pose_7d, _robot_yaw, target_support_pos, placement_mode = sample
        if str(placement_mode) == _PLACEMENT_FLOOR:
            return None
        stands = [
            item
            for item in self._target_access_stand_candidates(
                np.asarray(target_support_pos[:2], dtype=float),
                robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                placement_mode=str(placement_mode),
            )
            if bool(item.get("workspace_ok", False))
            and bool(item.get("collision_free", False))
        ]
        if not stands:
            return None
        stands.sort(
            key=lambda item: (
                abs(float(item.get("lateral", 0.0))),
                abs(
                    float(item.get("distance", 0.0))
                    - float(self.config.no_far_spawn_platform_fallback_target_dist)
                ),
            )
        )
        target_xy = np.asarray(target_support_pos[:2], dtype=float)
        fallback_dist = max(
            float(self.config.no_far_spawn_platform_fallback_target_dist),
            float(self.config.no_far_spawn_platform_initial_target_dist_min),
        )
        failures: list[dict[str, Any]] = []
        for selected in stands[:12]:
            stand_xy = np.asarray(selected["stand_xy"], dtype=float)
            direction = stand_xy - target_xy
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-6:
                continue
            direction = direction / norm
            spawn_xy = target_xy + direction * fallback_dist
            robot_yaw = float(np.arctan2(target_xy[1] - spawn_xy[1], target_xy[0] - spawn_xy[0]))
            if not self._navmesh_sampler.is_position_valid(
                spawn_xy,
                footprint_radius=float(
                    self.config.no_far_spawn_wall_route_footprint_radius
                ),
            ):
                failures.append(
                    {
                        "candidate": selected,
                        "reason": "spawn_position_invalid",
                    }
                )
                continue
            projection_ok, projection = self._rectangle_path_projection_valid(
                [spawn_xy],
                final_yaw=robot_yaw,
            )
            if not projection_ok:
                failures.append(
                    {
                        "candidate": selected,
                        "reason": "spawn_projection",
                        "projection": projection,
                    }
                )
                continue
            adjusted_spawn = np.asarray(spawn_pose_7d, dtype=float).copy()
            adjusted_spawn[0] = float(spawn_xy[0])
            adjusted_spawn[1] = float(spawn_xy[1])
            adjusted_spawn[2] = _CHASSIS_Z
            adjusted_spawn[3:7] = np.asarray(
                _yaw_to_quat_xyzw(robot_yaw),
                dtype=float,
            )
            payload = dict(selected)
            payload["fallback_spawn_xy"] = [float(spawn_xy[0]), float(spawn_xy[1])]
            payload["fallback_target_distance"] = float(fallback_dist)
            payload["projection"] = projection
            self.task_info["no_far_spawn_wall_stand_fallback_candidate"] = payload
            return adjusted_spawn, robot_yaw, target_support_pos, str(placement_mode)
        self.task_info["no_far_spawn_wall_stand_fallback_failures"] = failures[:4]
        return None

    def _target_support_on_active_platform_access_side(
        self,
        target_support_pos: list[float],
        *,
        placement_mode: str,
    ) -> bool:
        if (
            placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_access_axis is None
        ):
            return True
        obb = self._active_platform_support_obb_for_placement(str(placement_mode))
        if obb is None:
            return True
        center_xy, axes, half_extents = obb
        local = axes.T @ (
            np.asarray(target_support_pos[:2], dtype=float) - center_xy
        )
        axis = int(self._active_platform_access_axis)
        half = float(half_extents[axis])
        if half <= 1e-6:
            return True
        front_ratio = float(
            np.clip(self.config.platform_wall_spawn_front_band_ratio, 0.0, 1.0)
        )
        lower = half * (1.0 - 2.0 * front_ratio)
        signed_access = self._active_platform_access_sign_or_one() * float(local[axis])
        ok = signed_access >= lower
        self.task_info["active_platform_target_access_local_xy"] = [
            float(value) for value in local
        ]
        self.task_info["active_platform_target_signed_access"] = float(signed_access)
        self.task_info["active_platform_target_access_sign"] = float(
            self._active_platform_access_sign_or_one()
        )
        self.task_info["active_platform_target_access_side_ok"] = bool(ok)
        return ok

    def _sample_far_robot_pose(
        self,
        *,
        target_xy: np.ndarray,
        placement_mode: str,
    ) -> np.ndarray | None:
        radius = self._mode_footprint_radius.get(
            placement_mode,
            self.config.furniture_footprint_radius,
        )
        target_xy = np.asarray(target_xy, dtype=float)[:2]
        dist_min = max(0.0, float(self.config.far_spawn_distance_min))
        dist_max = max(dist_min, float(self.config.far_spawn_distance_max))
        max_attempts = max(1, int(self.config.far_spawn_max_attempts))
        for _ in range(max_attempts):
            try:
                xy = self._navmesh_sampler.sample_position_xy(
                    self._rng,
                    footprint_radius=radius,
                )
            except RuntimeError:
                return None
            dist = float(np.linalg.norm(np.asarray(xy, dtype=float)[:2] - target_xy))
            if dist < dist_min:
                continue
            if dist_max > dist_min and dist > dist_max:
                continue
            return np.array(
                [
                    float(xy[0]),
                    float(xy[1]),
                    _CHASSIS_Z,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                dtype=float,
            )
        return None

    def _has_initial_nav_path(
        self,
        *,
        robot_xy: np.ndarray,
        target_xy: np.ndarray,
        placement_mode: str,
        deadline: float,
    ) -> bool:
        radius = self._mode_footprint_radius.get(
            placement_mode,
            self.config.furniture_footprint_radius,
        )
        from_target_to_start = robot_xy[:2] - target_xy[:2]
        platform_sector = self._platform_outward_goal_sector(
            target_xy,
            placement_mode=placement_mode,
        )
        if platform_sector is not None:
            angle_center, angle_half = platform_sector
        elif float(np.linalg.norm(from_target_to_start)) < 1e-6:
            angle_center = None
            angle_half = None
        else:
            angle_center = float(
                np.arctan2(from_target_to_start[1], from_target_to_start[0])
            )
            angle_half = self.config.nav_path_validation_goal_angle_half

        for _ in range(max(1, int(self.config.nav_path_validation_goal_attempts))):
            if time.monotonic() >= deadline:
                return False
            dist_min = float(self.config.nav_path_validation_goal_dist_min)
            dist_max = float(self.config.nav_path_validation_goal_dist_max)
            if placement_mode != _PLACEMENT_FLOOR:
                dist_min = float(
                    self.config.nav_path_validation_platform_goal_dist_min
                )
                dist_max = float(
                    self.config.nav_path_validation_platform_goal_dist_max
                )
            goal_xy = self._navmesh_sampler.sample_position_near(
                target_xy,
                dist_min=dist_min,
                dist_max=dist_max,
                rng=self._rng,
                footprint_radius=radius,
                max_attempts=128,
                angle_center=angle_center,
                angle_half=angle_half,
            )
            if goal_xy is None:
                continue
            path = self._navmesh_sampler.plan_path_xy(
                robot_xy,
                goal_xy,
                footprint_radius=radius,
                grid_resolution=self.config.nav_path_validation_grid_res,
                padding=self.config.nav_path_validation_padding,
                max_expansions=self.config.nav_path_validation_max_expansions,
                deadline=deadline,
            )
            if path is not None:
                self._validated_nav_goal_xy = [
                    float(goal_xy[0]),
                    float(goal_xy[1]),
                ]
                self._validated_nav_path_xy = [
                    [float(point[0]), float(point[1])] for point in path
                ]
                return True
        return False

    def _platform_outward_goal_sector(
        self,
        target_xy: np.ndarray,
        *,
        placement_mode: str,
    ) -> tuple[float, float] | None:
        if placement_mode == _PLACEMENT_FLOOR or self._active_platform_obb is None:
            return None
        if self._active_platform_access_dir_xy is not None:
            access_dir = np.asarray(self._active_platform_access_dir_xy, dtype=float)
            if float(np.linalg.norm(access_dir)) > 1e-6:
                return (
                    float(np.arctan2(access_dir[1], access_dir[0])),
                    float(self.config.nav_path_validation_platform_goal_angle_half),
                )
        center_xy, _axes, _half_extents = self._active_platform_obb
        outward = np.asarray(target_xy, dtype=float)[:2] - center_xy
        if float(np.linalg.norm(outward)) < 1e-6:
            return None
        return (
            float(np.arctan2(outward[1], outward[0])),
            float(self.config.nav_path_validation_platform_goal_angle_half),
        )

    def _target_pose_in_right_tcp(
        self, snapshot: Any
    ) -> tuple[np.ndarray, np.ndarray] | None:
        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        tcp_state = find_rigid_body_state(
            snapshot, str(self.config.right_eef_prim_path)
        )
        if target_state is None or tcp_state is None:
            return None
        target_pos = np.asarray(target_state.position, dtype=float)
        tcp_pos = np.asarray(tcp_state.position, dtype=float)
        target_quat = np.asarray(target_state.orientation, dtype=float)
        tcp_quat = np.asarray(tcp_state.orientation, dtype=float)
        if (
            target_pos.shape != (3,)
            or tcp_pos.shape != (3,)
            or target_quat.shape != (4,)
            or tcp_quat.shape != (4,)
            or not np.all(np.isfinite(target_pos))
            or not np.all(np.isfinite(tcp_pos))
            or not np.all(np.isfinite(target_quat))
            or not np.all(np.isfinite(tcp_quat))
        ):
            return None
        target_norm = float(np.linalg.norm(target_quat))
        tcp_norm = float(np.linalg.norm(tcp_quat))
        if target_norm <= 1e-9 or tcp_norm <= 1e-9:
            return None
        target_rotation = quat_to_matrix(target_quat / target_norm)
        tcp_rotation = quat_to_matrix(tcp_quat / tcp_norm)
        return (
            tcp_rotation.T @ (target_pos - tcp_pos),
            tcp_rotation.T @ target_rotation,
        )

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
        if self.task_info.get("self_collision_failed", False):
            self.task_info["success"] = False
            return -1.0, False, True
        phase = "settle"
        if action is not None and getattr(action, "metadata", None):
            phase = str(action.metadata.get("phase", phase))
        self.task_info["phase"] = phase
        pre_manipulation_phases = {"settle", "base_nav", "base_nav_settle"}
        if phase not in pre_manipulation_phases:
            self._manipulation_started = True
        self.task_info["manipulation_started"] = bool(self._manipulation_started)

        reward_value, terminated_value, truncated_value = super().on_step(
            obs,
            info,
            action=action,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )

        # A planner failure is terminal for this episode. In particular, an
        # online VLN-to-pick route failure returns ``action=None`` after setting
        # base_nav_failed. Previously this state was excluded from the generic
        # plan-exhausted watchdog and therefore emitted no-op commands until
        # max_steps. End on this very env step and preserve the detailed
        # base_nav_failure_reason for the collector.
        if (
            not terminated_value
            and not truncated_value
            and bool(self.task_info.get("base_nav_failed", False))
        ):
            self.task_info["success"] = False
            self.task_info["failure_reason"] = "base_nav_failed"
            self.task_info["base_nav_failed_immediate_termination"] = True
            return min(float(reward_value), -1.0), False, True

        snapshot = obs.get("snapshot") if isinstance(obs, dict) else None
        if snapshot is not None:
            self._update_active_platform_pose_from_snapshot(snapshot)
        obj_center = (
            self._target_center_world(snapshot) if snapshot is not None else None
        )
        if obj_center is not None and self._active_platform_obb is not None:
            center_xy, axes, half_extents = self._active_platform_obb
            local_xy = axes.T @ (np.asarray(obj_center[:2], dtype=float) - center_xy)
            self.task_info["target_platform_local_xy"] = [
                float(value) for value in local_xy
            ]
            self.task_info["target_platform_local_abs_over_half_extents_xy"] = [
                float(abs(local_xy[idx]) - float(half_extents[idx]))
                for idx in range(2)
            ]
            placement_mode = str(
                self.task_info.get("target_placement_mode", _PLACEMENT_FLOOR)
            )
            support_obb = self._active_platform_support_obb_for_placement(
                placement_mode
            )
            if support_obb is not None:
                support_center_xy, support_axes, support_half_extents = support_obb
                support_local_xy = support_axes.T @ (
                    np.asarray(obj_center[:2], dtype=float) - support_center_xy
                )
                self.task_info["target_platform_support_local_xy"] = [
                    float(value) for value in support_local_xy
                ]
                self.task_info[
                    "target_platform_support_local_abs_over_half_extents_xy"
                ] = [
                    float(abs(support_local_xy[idx]) - float(support_half_extents[idx]))
                    for idx in range(2)
                ]
        support_z = self.task_info.get("target_support_z")
        lift_height = None
        center_lift_height = None
        bottom_lift_height = None
        lifted = False
        if obj_center is not None and support_z is not None:
            center_lift_height = float(obj_center[2] - float(support_z))
            lift_height = center_lift_height
        target_spec = self._spec_by_prim.get(self._target_prim_path)
        target_state = (
            find_rigid_body_state(snapshot, self._target_prim_path)
            if snapshot is not None
            else None
        )
        if target_spec is not None and target_state is not None:
            bottom_z = self._object_bottom_z(
                target_spec,
                np.asarray(target_state.position, dtype=float),
                np.asarray(target_state.orientation, dtype=float),
            )
            if bottom_z is not None:
                self.task_info["target_bottom_z"] = float(bottom_z)
                if support_z is not None:
                    bottom_lift_height = float(bottom_z - float(support_z))
                    lift_height = bottom_lift_height
        # Initial free fall is environment settling, not a robot lift.  Only
        # accumulate lift height once a manipulation command has actually run.
        lift_tracking_active = bool(self._manipulation_started)
        if lift_height is not None and lift_tracking_active:
            self._max_target_lift_height = max(
                float(self._max_target_lift_height),
                float(lift_height),
            )
            lifted = lift_height >= self.config.lift_success_height
        lifted_once = (
            np.isfinite(self._max_target_lift_height)
            and self._max_target_lift_height >= self.config.lift_success_height
        )
        success_mode = self._closed_loop_success_mode
        right_arm_at_reset = bool(self.task_info.get("right_arm_at_reset", False))
        eef_at_rest = bool(self.task_info.get("eef_at_rest", False))
        just_acquired = False
        acquisition_eef_tail_steps = 0
        if success_mode == _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE:
            # MomanipBasePickTask still computes its legacy success diagnostics.
            # Suppress only that inherited termination for this explicit formal
            # closed-loop mode; truncations and every other task flow are kept.
            terminated_value = False
            raw_proximity_grasped = bool(self.task_info.get("grasped", False))
            raw_obj_to_tcp = self.task_info.get("obj_to_tcp")
            try:
                obj_to_tcp = (
                    float(raw_obj_to_tcp) if raw_obj_to_tcp is not None else None
                )
            except (TypeError, ValueError):
                obj_to_tcp = None
            relative_pose = (
                self._target_pose_in_right_tcp(snapshot)
                if snapshot is not None
                else None
            )
            gripper_command_width = self._right_gripper_command_width(action)
            stable_grasped, just_acquired, acquisition_eef_tail_steps = (
                self._update_closed_loop_stable_grasp(
                    relative_pose=relative_pose,
                    obj_to_tcp=obj_to_tcp,
                    gripper_command_width=gripper_command_width,
                    lifted_once=bool(lifted_once),
                    eef_at_rest=eef_at_rest,
                )
            )
            self.task_info["proximity_grasped"] = raw_proximity_grasped
            # Downstream failure checks and the existing evaluator output keep
            # using the established key, but now see the formal stable-hold
            # definition only in this explicitly selected mode.
            self.task_info["grasped"] = bool(stable_grasped)
            window_stable = self.task_info["final_grasp_stable"]
            phase_allows_lift_success = phase == "policy_rollout"
            lift_success = bool(
                self.task_info["grasp_within_reference"] and eef_at_rest and phase_allows_lift_success
            )
        else:
            # Preserve the original datagen and non-formal evaluator contract.
            window_stable = True
            phase_allows_lift_success = phase in {
                "rest_settle",
                "settle",
                "policy_rollout",
            }
            stable_grasped = bool(self.task_info.get("grasped", False))
            lift_success = bool(
                stable_grasped
                and bool(self.task_info.get("upper_body_at_reset", False))
                and phase_allows_lift_success
            )
        if self._update_lift_success_hold(
            lift_success=lift_success,
            window_stable=window_stable,
            just_acquired=just_acquired,
            acquisition_eef_tail_steps=acquisition_eef_tail_steps,
        ):
            terminated_value = True
            truncated_value = False
            reward_value = max(float(reward_value), 2.0)

        if (
            not terminated_value
            and not truncated_value
            and bool(self.task_info.get("base_nav_debug_done_on_settle", False))
            and phase == "base_nav_settle"
        ):
            terminated_value = True
            truncated_value = False
            reward_value = max(float(reward_value), 1.0)
            self.task_info["base_nav_debug_completed"] = True

        self.task_info["lifted"] = bool(lifted)
        self.task_info["lifted_once"] = bool(lifted_once)
        self.task_info["lift_tracking_active"] = bool(lift_tracking_active)
        self.task_info["lift_height"] = lift_height
        self.task_info["center_lift_height"] = center_lift_height
        self.task_info["bottom_lift_height"] = bottom_lift_height
        self.task_info["max_lift_height"] = (
            float(self._max_target_lift_height)
            if np.isfinite(self._max_target_lift_height)
            else None
        )
        if success_mode == _CLOSED_LOOP_SUCCESS_MODE_EEF_STABLE:
            self.task_info["closed_loop_success_mode"] = success_mode
            self.task_info["closed_loop_eef_target_base"] = [
                float(value) for value in self.config.right_eef_base_pos_target
            ]
            self.task_info["lift_success_eef_at_rest"] = bool(eef_at_rest)
        self.task_info["lift_success_right_arm_at_reset"] = bool(right_arm_at_reset)
        self.task_info["phase_allows_lift_success"] = bool(phase_allows_lift_success)
        self.task_info["lift_success_steps"] = self._lift_success_steps
        placement_mode = str(
            self.task_info.get("target_placement_mode", _PLACEMENT_FLOOR)
        )
        pre_ready_fell_below_platform = (
            placement_mode != _PLACEMENT_FLOOR
            and not bool(self.task_info.get("target_ready", False))
            and bottom_lift_height is not None
            and bottom_lift_height
            < -max(
                float(self.config.platform_support_pre_ready_fall_tolerance),
                float(self.config.platform_support_z_tolerance),
            )
        )
        if pre_ready_fell_below_platform:
            self.task_info["platform_support_check"] = "below_surface_pre_ready"

        post_lift_fell_below_platform = (
            bool(lifted_once)
            and bottom_lift_height is not None
            and bottom_lift_height < -float(self.config.platform_support_z_tolerance)
        )
        if bool(lifted_once) and not post_lift_fell_below_platform:
            self.task_info["platform_support_check"] = "ignored_after_lift"
        target_unsupported = False
        if pre_ready_fell_below_platform:
            target_unsupported = True
        elif bool(self.task_info.get("target_ready", False)):
            if bool(lifted_once):
                # Returning from a high platform can put a held object below
                # the original surface. A transient quality miss must not
                # bypass the execution monitor's loss grace period. Success
                # still requires current qualification; persistent loss is
                # terminated by the monitor in the base task above.
                if monitors_post_lift_loss(self):
                    self.task_info["platform_support_check"] = "execution_monitor_after_lift"
                else:
                    target_unsupported = post_lift_fell_below_platform
            else:
                target_unsupported = not self._target_supported_on_platform(snapshot)

        if (
            not terminated_value
            and not truncated_value
            and not bool(self.task_info.get("grasped", False))
            and target_unsupported
        ):
            if bool(lifted_once):
                self.task_info["object_dropped_after_lift"] = True
            else:
                self.task_info["object_fell_off_platform"] = True
            reward_value = min(float(reward_value), -1.0)
            truncated_value = True
        plan_exhausted = (
            action is None
            and bool(self._manipulation_started)
            and bool(self.task_info.get("target_ready", False))
            and not bool(self.task_info.get("base_nav_failed", False))
            and not bool(self.task_info.get("collision_failed", False))
        )
        if plan_exhausted and not terminated_value and not truncated_value:
            self._plan_exhausted_steps += 1
        else:
            self._plan_exhausted_steps = 0
        self.task_info["plan_exhausted"] = bool(plan_exhausted)
        self.task_info["plan_exhausted_steps"] = int(self._plan_exhausted_steps)
        if (
            bool(self.config.plan_exhausted_failure_enabled)
            and not terminated_value
            and not truncated_value
            and self._plan_exhausted_steps
            >= int(self.config.plan_exhausted_failure_hold_steps)
        ):
            self.task_info["plan_exhausted_failed"] = True
            if bool(self.task_info.get("grasped", False)):
                self.task_info["plan_exhausted_failure_reason"] = (
                    "not_at_reset_after_plan"
                )
            else:
                self.task_info["plan_exhausted_failure_reason"] = "no_grasp_after_plan"
            reward_value = min(float(reward_value), -1.0)
            truncated_value = True
        self.task_info["success"] = bool(terminated_value)
        if terminated_value:
            self.task_info["failure_reason"] = None
        elif truncated_value:
            if self.task_info.get("quality_control_failed", False):
                reason = str(
                    self.task_info.get(
                        "quality_control_failure_reason",
                        "unknown",
                    )
                )
                self.task_info["failure_reason"] = f"quality_control:{reason}"
            elif self.task_info.get("base_nav_failed", False):
                self.task_info["failure_reason"] = "base_nav_failed"
            elif self.task_info.get("planning_failed", False):
                reason = str(
                    self.task_info.get("planning_failure_reason", "empty_plan")
                )
                self.task_info["failure_reason"] = f"planning_failed:{reason}"
            elif self.task_info.get("object_fell_off_platform", False):
                self.task_info["failure_reason"] = "object_fell_off_platform"
            elif self.task_info.get("object_dropped_after_lift", False):
                self.task_info["failure_reason"] = "object_dropped_after_lift"
            elif self.task_info.get("collision_failed", False):
                phase = self.task_info.get("collision_failure_phase")
                self.task_info["failure_reason"] = (
                    f"collision:{phase}" if phase else "collision:unknown"
                )
            elif self.task_info.get("plan_exhausted_failed", False):
                reason = str(
                    self.task_info.get(
                        "plan_exhausted_failure_reason",
                        "unknown",
                    )
                )
                self.task_info["failure_reason"] = f"plan_exhausted:{reason}"
            else:
                self.task_info["failure_reason"] = "max_steps"
        return reward_value, terminated_value, truncated_value

    def _target_supported_on_platform(self, snapshot: Any | None) -> bool:
        if snapshot is None:
            return True
        placement_mode = str(self.task_info.get("target_placement_mode", _PLACEMENT_FLOOR))
        if placement_mode == _PLACEMENT_FLOOR:
            return True
        target_spec = self._spec_by_prim.get(self._target_prim_path)
        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        if target_spec is None or target_state is None:
            return True

        obj_center = self._target_center_world(snapshot)
        if self._active_platform_obb is not None:
            if obj_center is not None:
                center_xy, axes, half_extents = self._active_platform_obb
                local_xy = axes.T @ (np.asarray(obj_center[:2], dtype=float) - center_xy)
                self.task_info["target_platform_local_xy"] = [
                    float(value) for value in local_xy
                ]
                support_obb = self._active_platform_support_obb_for_placement(
                    placement_mode
                )
                check_center_xy, check_axes, check_half_extents = (
                    support_obb if support_obb is not None else self._active_platform_obb
                )
                check_local_xy = check_axes.T @ (
                    np.asarray(obj_center[:2], dtype=float) - check_center_xy
                )
                self.task_info["target_platform_support_local_xy"] = [
                    float(value) for value in check_local_xy
                ]
                self.task_info[
                    "target_platform_support_local_abs_over_half_extents_xy"
                ] = [
                    float(abs(check_local_xy[idx]) - float(check_half_extents[idx]))
                    for idx in range(2)
                ]
                if not self._platform_support_contains_xy(
                    self._active_platform_spec, check_local_xy, check_half_extents,
                    float(self.config.platform_support_xy_tolerance),
                ):
                    self.task_info["platform_support_check"] = (
                        "outside_platform_support_xy"
                    )
                    return False

        bottom_z = self._object_bottom_z(
            target_spec,
            np.asarray(target_state.position, dtype=float),
            np.asarray(target_state.orientation, dtype=float),
        )
        support_z = self.task_info.get("target_support_z")
        if bottom_z is not None and support_z is not None:
            self.task_info["target_bottom_z"] = float(bottom_z)
            if bottom_z < float(support_z) - float(
                self.config.platform_support_z_tolerance
            ):
                platform_min = self.task_info.get("active_platform_aabb_min")
                platform_max = self.task_info.get("active_platform_aabb_max")
                if platform_min is not None and platform_max is not None:
                    max_z = float(platform_max[2])
                    z_tol = float(self.config.platform_support_z_tolerance)
                    support_correction_tol = max(3.0 * z_tol, 0.12)
                    support_delta = abs(float(max_z) - float(support_z))
                    if (
                        float(bottom_z) >= max_z - support_correction_tol
                        and float(bottom_z) <= max_z + z_tol
                        and support_delta <= support_correction_tol
                    ):
                        self.task_info["target_support_z"] = float(bottom_z)
                        self._last_target_support_z = float(bottom_z)
                        self.task_info["platform_support_check"] = (
                            "settled_on_platform_collision"
                        )
                        return True
                self.task_info["platform_support_check"] = "below_surface"
                return False

        self.task_info["platform_support_check"] = "ok"
        return True

    def _platform_support_contains_xy(self, platform_spec, local_xy, half_extents, tolerance):
        """Check the support region in its calibrated local frame."""
        return bool(np.all(np.abs(local_xy) <= np.asarray(half_extents) + tolerance))

    def _object_bottom_z(
        self,
        spec: MomanipObjectSpec,
        body_pos: np.ndarray,
        body_quat_xyzw: np.ndarray,
    ) -> float | None:
        if spec.dimensions is None or spec.geometry_center is None:
            return None
        dims = np.asarray(spec.dimensions, dtype=float)
        center = np.asarray(spec.geometry_center, dtype=float)
        if dims.shape != (3,) or center.shape != (3,):
            return None
        half = 0.5 * dims
        signs = np.array(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=float,
        )
        corners_local = center[None, :] + signs * half[None, :]
        rot = quat_to_matrix(np.asarray(body_quat_xyzw, dtype=float))
        corners_world = np.asarray(body_pos, dtype=float)[None, :] + corners_local @ rot.T
        return float(np.min(corners_world[:, 2]))

    def _wall_access_aligned_object_quat(
        self,
        spec: MomanipObjectSpec,
        *,
        placement_mode: str | None,
    ) -> list[float] | None:
        if (
            not bool(self.config.platform_wall_spawn_align_object_yaw_for_grasp)
            or not bool(self.config.use_grasp_library)
            or placement_mode == _PLACEMENT_FLOOR
            or self._active_platform_access_dir_xy is None
            or self._active_platform_spawn_mode != "wall"
        ):
            return None

        access_dir = np.asarray(self._active_platform_access_dir_xy, dtype=float)[:2]
        access_norm = float(np.linalg.norm(access_dir))
        if access_norm <= 1e-6:
            return None
        access_dir = access_dir / access_norm

        library = self._load_target_grasp_library()
        if library is None:
            return None
        from .grasp_library import is_mesh_verified_round
        if self.config.grasp_round_yaw_coverage_enabled and is_mesh_verified_round(library):
            self.task_info["wall_spawn_object_yaw_aligned_for_grasp"] = False
            self.task_info["wall_spawn_object_yaw_alignment"] = {
                "reason": "mesh_verified_round_independent_object_yaw"
            }
            return None

        profile = str(library.get("grasp_profile", ""))
        if profile in {"long_packaging", "flat_packaging"}:
            if (
                self._active_platform_obb is None
                or self._active_platform_access_axis is None
                or spec.dimensions is None
            ):
                return None
            _center_xy, axes, _half_extents = self._active_platform_obb
            lateral_axis = 1 - int(self._active_platform_access_axis)
            lateral_dir = np.asarray(axes[:, lateral_axis], dtype=float)
            lateral_norm = float(np.linalg.norm(lateral_dir))
            if lateral_norm <= 1e-6:
                return None
            lateral_dir = lateral_dir / lateral_norm
            dims = np.asarray(spec.dimensions, dtype=float)
            local_axis_index = int(np.argmax(np.abs(dims[:2])))
            local_axis_angle = 0.0 if local_axis_index == 0 else 0.5 * np.pi
            yaw = float(np.arctan2(lateral_dir[1], lateral_dir[0]) - local_axis_angle)
            quat = _yaw_to_quat_xyzw(yaw)
            self.task_info["wall_spawn_object_yaw_aligned_for_grasp"] = True
            self.task_info["wall_spawn_object_yaw_alignment"] = {
                "object_id": spec.object_id,
                "grasp_profile": profile,
                "reason": "long_axis_parallel_to_wall_edge",
                "local_axis_index": int(local_axis_index),
                "access_dir_xy": [float(access_dir[0]), float(access_dir[1])],
                "lateral_dir_xy": [float(lateral_dir[0]), float(lateral_dir[1])],
                "yaw": float(yaw),
            }
            return quat

        if profile not in {"tall_box", "tall_container"}:
            return None

        safe_width = float(self.config.grasp_max_gripper_width) - max(
            0.0,
            float(self.config.grasp_width_safety_margin),
        )
        best: tuple[tuple[float, float, str], str, float, float] | None = None
        for candidate in library.get("grasps", []):
            if candidate.get("family") != "side":
                continue
            try:
                required_width = float(candidate.get("required_width", 1e9))
            except (TypeError, ValueError):
                continue
            if required_width > safe_width:
                continue
            try:
                rot_local = quat_to_matrix(
                    np.asarray(candidate["target_quat_xyzw_local"], dtype=float)
                )
            except Exception:
                continue
            approach_back_local_xy = -np.asarray(rot_local[:2, 0], dtype=float)
            back_norm = float(np.linalg.norm(approach_back_local_xy))
            if back_norm <= 1e-6:
                continue
            approach_back_local_xy = approach_back_local_xy / back_norm
            local_angle = float(
                np.arctan2(approach_back_local_xy[1], approach_back_local_xy[0])
            )
            access_angle = float(np.arctan2(access_dir[1], access_dir[0]))
            yaw = access_angle - local_angle
            jitter_deg = max(
                0.0,
                float(self.config.platform_wall_spawn_object_yaw_jitter_deg),
            )
            if jitter_deg > 0.0:
                yaw += float(
                    self._rng.uniform(-np.radians(jitter_deg), np.radians(jitter_deg))
                )
            candidate_id = str(candidate.get("id", ""))
            score = float(candidate.get("score", 0.0)) - 0.2 * required_width
            key = (score, -required_width, candidate_id)
            if best is None or key > best[0]:
                best = (key, candidate_id, required_width, yaw)

        if best is None:
            return None

        _key, candidate_id, required_width, yaw = best
        quat = _yaw_to_quat_xyzw(float(yaw))
        self.task_info["wall_spawn_object_yaw_aligned_for_grasp"] = True
        self.task_info["wall_spawn_object_yaw_alignment"] = {
            "object_id": spec.object_id,
            "grasp_profile": profile,
            "candidate_id": candidate_id,
            "required_width": float(required_width),
            "access_dir_xy": [float(access_dir[0]), float(access_dir[1])],
            "yaw": float(yaw),
        }
        return quat

    def _sample_object_quat(
        self,
        spec: MomanipObjectSpec,
        *,
        placement_mode: str | None = None,
        align_wall_access: bool = False,
    ) -> list[float]:
        if align_wall_access:
            aligned_quat = self._wall_access_aligned_object_quat(
                spec,
                placement_mode=placement_mode,
            )
            if aligned_quat is not None:
                return list(aligned_quat)

        quat = _yaw_to_quat_xyzw(float(self._rng.uniform(-np.pi, np.pi)))
        if (
            spec.allow_flip
            and float(self._rng.random()) < self.config.object_flip_prob
        ):
            r_yaw = quat_to_matrix(np.asarray(quat, dtype=float))
            r_flip = np.diag([1.0, -1.0, -1.0])
            quat = list(matrix_to_quat(r_yaw @ r_flip))
        return list(quat)

    def _sample_distractor_position(
        self,
        *,
        robot_xy: np.ndarray,
        robot_yaw: float,
        placement_mode: str,
        target_support_pos: list[float],
        distractor_spec: MomanipObjectSpec,
        distractor_quat: list[float],
    ) -> list[float]:
        if (
            placement_mode != _PLACEMENT_FLOOR
            and self.config.distractor_on_same_platform
        ):
            for _ in range(self.config.distractor_platform_retries):
                pos = self._furniture_sampler.sample_surface_position(
                    self._rng,
                    placement_mode,
                    margin=self.config.furniture_surface_margin,
                )
                dist = float(
                    np.linalg.norm(
                        np.asarray(pos[:2], dtype=float)
                        - np.asarray(target_support_pos[:2], dtype=float)
                    )
                )
                if dist >= self.config.distractor_min_separation:
                    return self._object_spawn_position_on_surface(
                        pos,
                        distractor_spec,
                        distractor_quat,
                    )

        return _sample_position_in_sector(
            self._rng,
            robot_xy,
            robot_yaw,
            self.config.distractor_radius_min,
            self.config.distractor_radius_max,
            self.config.distractor_yaw_half_angle,
            self.config.object_drop_z,
        )

    def _refresh_episode_annotations(self) -> None:
        target_spec = self._spec_by_prim[self._target_prim_path]
        distractor_spec = (
            self._spec_by_prim.get(self._distractor_prim_path)
            if self._distractor_prim_path is not None
            else None
        )
        placement_mode = str(self.task_info.get("target_placement_mode", _PLACEMENT_FLOOR))
        platform_name, platform_name_zh = self._platform_names(placement_mode)
        instruction = self._format_instruction(
            target_spec,
            platform_name=platform_name,
            platform_name_zh=platform_name_zh,
            zh=False,
        )
        instruction_zh = self._format_instruction(
            target_spec,
            platform_name=platform_name,
            platform_name_zh=platform_name_zh,
            zh=True,
        )

        robot_xy = np.asarray(self.task_info.get("robot_spawn_xy", [0.0, 0.0]), dtype=float)
        target_pos = np.asarray(self.task_info.get("target_pos", [0.0, 0.0, 0.0]), dtype=float)
        initial_distance = float(np.linalg.norm(target_pos[:2] - robot_xy[:2]))

        self.metadata["description"] = instruction
        self.task_info.update(
            {
                "scene_id": self.config.scene_id,
                "platform_id": placement_mode,
                "platform_name": platform_name,
                "platform_name_zh": platform_name_zh,
                "active_platform": self._platform_payload(self._active_platform_spec),
                "target_object_id": target_spec.object_id,
                "target_category": target_spec.category,
                "target_name": target_spec.name,
                "target_language_description": target_spec.object_name,
                "target_color": target_spec.color,
                "distractor_object_id": (
                    distractor_spec.object_id if distractor_spec is not None else None
                ),
                "language_instruction": instruction,
                "language_instruction_zh": instruction_zh,
                "used_arm": self.config.arm,
                "robot_initial_distance_to_target": initial_distance,
                "initial_nav_goal_xy": self._validated_nav_goal_xy,
                "initial_nav_path_xy": self._validated_nav_path_xy,
                "initial_nav_path_num_waypoints": (
                    len(self._validated_nav_path_xy)
                    if self._validated_nav_path_xy is not None
                    else None
                ),
                "initial_nav_path_valid": self._validated_nav_path_xy is not None,
                "initial_nav_path_validation_failed": (
                    self._initial_nav_validation_failed
                ),
                "initial_nav_path_validation_failure_reason": (
                    self._initial_nav_validation_failure_reason
                ),
                "success": False,
                "failure_reason": None,
                "phase": "reset",
                "objects": [
                    self._object_payload(target_spec, is_target=True),
                    *(
                        [self._object_payload(distractor_spec, is_target=False)]
                        if distractor_spec is not None
                        else []
                    ),
                ],
            }
        )

    def _format_instruction(
        self,
        spec: MomanipObjectSpec,
        *,
        platform_name: str,
        platform_name_zh: str,
        zh: bool,
    ) -> str:
        if zh:
            template = str(self._rng.choice(self.config.language_templates_zh))
            return " ".join(
                template.format(
                    object_name_zh=spec.object_name_zh,
                    color_zh=spec.color_zh or spec.color,
                    category_zh=spec.category_zh or spec.category,
                    platform_zh=platform_name_zh,
                ).split()
            )
        template = str(self._rng.choice(self.config.language_templates))
        return " ".join(
            template.format(
                object_name=spec.object_name,
                color=spec.color,
                category=spec.category,
                platform=platform_name.replace("_", " "),
            ).split()
        )

    def _object_payload(
        self, spec: MomanipObjectSpec, *, is_target: bool
    ) -> dict[str, Any]:
        return {
            "object_id": spec.object_id,
            "prim_path": spec.prim_path,
            "category": spec.category,
            "category_zh": spec.category_zh,
            "name": spec.name,
            "name_zh": spec.name_zh,
            "color": spec.color,
            "color_zh": spec.color_zh,
            "language_description": spec.object_name,
            "language_description_zh": spec.object_name_zh,
            "shape_description": spec.shape_description,
            "source": spec.source,
            "asset_config_path": spec.asset_config_path,
            "thumbnail_path": spec.thumbnail_path,
            "dimensions": spec.dimensions,
            "geometry_center": spec.geometry_center,
            "semantic_categories": list(spec.semantic_categories),
            "is_target": bool(is_target),
        }

    def _platform_names(self, placement_mode: str) -> tuple[str, str]:
        if placement_mode == _PLACEMENT_FLOOR:
            return "floor", _PLATFORM_ZH["floor"]
        if (
            self._active_platform_spec is not None
            and self._active_platform_spec.prim_path == placement_mode
        ):
            name = self._active_platform_spec.name or placement_mode.rsplit("/", 1)[-1]
            return name, _PLATFORM_ZH.get(name, name)
        for surface in self.config.furniture_surfaces:
            if surface.prim_path == placement_mode:
                name = surface.name or placement_mode.rsplit("/", 1)[-1]
                return name, _PLATFORM_ZH.get(name, name)
        name = placement_mode.rsplit("/", 1)[-1]
        return name, _PLATFORM_ZH.get(name, name)

    def _append_episode_init_metric(self) -> None:
        self.append_metric_line(
            {
                "event": "episode_init",
                "scene_id": self.task_info.get("scene_id"),
                "platform_id": self.task_info.get("platform_id"),
                "platform_name": self.task_info.get("platform_name"),
                "active_platform": self.task_info.get("active_platform"),
                "target_object_id": self.task_info.get("target_object_id"),
                "target_category": self.task_info.get("target_category"),
                "target_name": self.task_info.get("target_name"),
                "target_color": self.task_info.get("target_color"),
                "language_instruction": self.task_info.get("language_instruction"),
                "language_instruction_zh": self.task_info.get("language_instruction_zh"),
                "used_arm": self.task_info.get("used_arm"),
                "robot_initial_distance_to_target": self.task_info.get(
                    "robot_initial_distance_to_target"
                ),
                "objects": self.task_info.get("objects", []),
            }
        )

    @staticmethod
    def _platform_payload(spec: MomanipPlatformSpec | None) -> dict[str, Any] | None:
        if spec is None:
            return None
        return {
            "platform_id": spec.platform_id,
            "prim_path": spec.prim_path,
            "name": spec.name,
            "source": spec.source,
            "scene_existing": spec.scene_existing,
            "asset_config_path": spec.asset_config_path,
            "thumbnail_path": spec.thumbnail_path,
            "dimensions": spec.dimensions,
            "geometry_center": spec.geometry_center,
            "semantic_categories": list(spec.semantic_categories),
        }


__all__ = ["MomanipPickV0Task", "MomanipPickV0TaskConfig"]
