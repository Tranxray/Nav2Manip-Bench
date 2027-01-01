from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.momanip.momanip_pick_v0_task import (
    MomanipPickV0Task,
    MomanipPickV0TaskConfig,
)
from long_horizon_vla.task.momanip.momanip_pick_v0_5_recovery import (
    MomanipRecoveryRequest,
)
from long_horizon_vla.task.momanip.scene_config import (
    MomanipPlatformSpec,
    default_platform_specs,
)
from long_horizon_vla.utils.momanip_production_contract import (
    PICK_V0_5_CORE_PLATFORM_PRIM_PATHS,
)
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state


from .pick_release import shared_pick_release

PICK_V0_5_BEHAVIOR_VERSION = "pick_v0.5.7.1"


def _recovery_context_info(task_info: dict[str, Any]) -> dict[str, Any]:
    """Keep scene/planner inputs, never a previous episode's plan diagnostics."""
    diagnostic_prefixes = (
        "base_nav_", "continuous_approach", "return_", "torso_reset_path_quality",
        "smooth_post_retreat_reset_", "post_grasp_base_retreat_",
        "recovery_grasp_", "recovery_perturbation_", "recovery_endpoint_", "planned_right_arm_",
        "rest_settle_", "planner_timing", "planning_failed",
    )
    excluded = {
        "grasp_library_rejected", "grasp_library_rejected_examples",
        "grasp_library_accepted_examples", "grasp_library_ranked_candidates",
        "recovery_eef_perturbation_sampling_failed",
        "recovery_base_perturbation_sampling_failed",
        "grasp_execution",
    }
    return {
        key: deepcopy(value) for key, value in task_info.items()
        if not key.startswith(diagnostic_prefixes) and key not in excluded
    }



def pick_v0_5_core_platform_specs() -> list[MomanipPlatformSpec]:
    """Resolve the frozen v0.5.5.1 production platform pool in stable order."""

    specs_by_prim = {spec.prim_path: spec for spec in default_platform_specs()}
    missing = [
        prim_path
        for prim_path in PICK_V0_5_CORE_PLATFORM_PRIM_PATHS
        if prim_path not in specs_by_prim
    ]
    if missing:
        raise RuntimeError(
            "The pick_v0.5 production platform pool is missing registered "
            f"assets: {missing}"
        )
    return [specs_by_prim[prim_path] for prim_path in PICK_V0_5_CORE_PLATFORM_PRIM_PATHS]


@dataclass
class MomanipPickV0_5TaskConfig(MomanipPickV0TaskConfig):
    """Task config for paired clean/recovery pick demonstrations."""

    shared_pick_baseline_version: str | None = None

    # The validated v0.5.5.1 production dataset is the no-radial variant.  Make
    # that behavior part of the shared versioned baseline instead of relying on
    # individual launchers to remember an out-of-band collection override.
    grasp_access_aligned_cylinder_side_enabled: bool = False
    # v0.5.7.1 starts every clean episode with both grippers compact before the
    # first physics snapshot or recorded frame. The right gripper opens later
    # at the inherited approach phase.
    init_gripper_width: float = 0.0
    platform_specs: list[MomanipPlatformSpec] = field(
        default_factory=pick_v0_5_core_platform_specs
    )
    recovery_enabled: bool = False


class MomanipPickV0_5Task(MomanipPickV0Task):
    """Pick v0.5: keep v0 intact and add snapshot-started recovery episodes."""

    name = "momanip_pick_v0_5"
    paired_recovery_enabled = True

    _RECOVERY_CONTEXT_ATTRS = (
        "_target_prim_path",
        "_distractor_prim_path",
        "_distractor_initial_quat",
        "_target_center_offset_local",
        "_target_place_z",
        "_active_platform_spec",
        "_active_platform_obb",
        "_active_platform_spawn_mode",
        "_active_platform_access_dir_xy",
        "_active_platform_access_axis",
        "_active_platform_access_sign",
        "_last_target_support_z",
        "_validated_nav_goal_xy",
        "_validated_nav_path_xy",
        "_placement_modes",
        "_mode_footprint_radius",
    )
    _RECOVERY_GRASP_RUNTIME_KEYS = (
        "target_grasp_quat_xyzw",
        "target_grasp_pitch",
        "target_gripper_width",
        "target_grasp_tcp_depth",
        "grasp_forward_refinement",
        "grasp_region",
        "grasp_resolution",
        "grasp_execution",
        "grasp_depth_observation",
        "overhead_grasp_angle",
        "target_grasp_nominal_obj_to_tcp",
        "target_grasp_point_local_offset",
        "target_grasp_nominal_tcp_local_offset",
        "target_grasp_dist_threshold",
        "target_grasp_dist_threshold_profile_min",
        "target_pregrasp_offset",
        "selected_grasp_candidate",
    )

    def __init__(
        self,
        config: MomanipPickV0_5TaskConfig | None = None,
        *,
        agent: Any = None,
    ) -> None:
        super().__init__(config or MomanipPickV0_5TaskConfig(), agent=agent)
        self.config: MomanipPickV0_5TaskConfig
        self.metadata["description"] = "momanip_pick_v0_5 paired recovery task"
        self._episode_variant = "clean"
        self._recovery_group_id: str | None = None
        self._recovery_metadata: dict[str, Any] = {}
        self._pending_recovery_request: MomanipRecoveryRequest | None = None

    def capture_recovery_context(self) -> dict[str, Any]:
        attrs = {
            name: deepcopy(getattr(self, name))
            for name in self._RECOVERY_CONTEXT_ATTRS
            if hasattr(self, name)
        }
        task_info = _recovery_context_info(self.task_info)
        sampler = getattr(self, "_navmesh_sampler", None)
        nav_obstacles = None
        if sampler is not None:
            nav_obstacles = {
                "aabbs": deepcopy(getattr(sampler, "_obstacle_aabbs_xy", [])),
                "obbs": deepcopy(getattr(sampler, "_obstacle_obbs_xy", [])),
            }
        return {
            "task_info": task_info,
            "attrs": attrs,
            "nav_obstacles": nav_obstacles,
            "source_episode_id": getattr(self, "_episode_id", None),
            "recovery_group_id": self._recovery_group_id
            or getattr(self, "_episode_id", None),
        }

    def prepare_recovery_episode(self, request: MomanipRecoveryRequest) -> None:
        self._pending_recovery_request = request

    def _restore_recovery_scene_context(self, context: dict[str, Any], env: Any) -> None:
        for name, value in context.get("attrs", {}).items():
            setattr(self, name, deepcopy(value))

        # A deferred recovery may run after another clean episode selected a
        # different platform. Restore the source platform's navigation and
        # surface samplers before reselecting the grasp from its snapshot.
        nav_obstacles = context.get("nav_obstacles")
        sampler = getattr(self, "_navmesh_sampler", None)
        if sampler is not None and nav_obstacles is not None:
            if nav_obstacles["obbs"]:
                sampler.set_obstacle_obbs(nav_obstacles["obbs"])
            else:
                sampler.set_obstacle_aabbs(nav_obstacles["aabbs"])
        active_platform = getattr(self, "_active_platform_spec", None)
        if active_platform is not None and "_placement_modes" in context.get("attrs", {}):
            self._furniture_sampler = FurnitureSurfaceSampler(
                [active_platform.to_surface()]
            )
            self._furniture_sampler.bind_simulator(env._require_simulator())

    def reset(
        self,
        env: Any,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: Any | None = None,
    ) -> None:
        request = self._pending_recovery_request if snapshot is not None else None
        if request is None:
            self._episode_variant = "clean"
            self._recovery_group_id = episode_id
            self._recovery_metadata = {}
            super().reset(
                env, episode_id=episode_id, seed=seed, snapshot=snapshot
            )
            self.task_info["base_nav_grippers_closed_at_reset"] = True
            return

        # The v0 snapshot-reset path intentionally skips randomization and all
        # annotations. Restore the exact clean-episode context after it has
        # installed the supplied physics state.
        super().reset(env, episode_id=episode_id, seed=seed, snapshot=snapshot)
        context = request.task_context
        self._restore_recovery_scene_context(context, env)

        fresh_status = dict(self.task_info)
        self.task_info.clear()
        self.task_info.update(_recovery_context_info(context.get("task_info", {})))
        for key in (
            "success",
            "failure_reason",
            "base_nav_failed",
            "base_nav_failure_reason",
            "collision_failed",
            "collision_failure_phase",
            "collision_failure_pair",
            "collision_failure_robot_prim",
            "collision_failure_scene_prim",
            "object_fell_off_platform",
            "episode_exception",
            "quality_control_failed",
            "quality_control_failure_reason",
            "quality_control_failure_phase",
            "quality_control_failure_pair",
            "quality_control_object_lifted",
        ):
            if key in fresh_status:
                self.task_info[key] = fresh_status[key]
        self.task_info["phase"] = "recovery_reset"
        for key in (
            "planner_timing",
            "planner_timing_counts",
            "base_nav_candidate_search",
            "base_nav_path_metrics",
            "base_nav_robot_projection_validation",
        ):
            self.task_info.pop(key, None)

        if request.metadata.get("intervention_type") == "target_object_switch":
            switch_target = getattr(self, "_switch_recovery_target", None)
            if not callable(switch_target):
                raise RuntimeError("Target recovery requires a multi-object task")
            switch_target(request, snapshot, env)

        # Grasp selection happens before the final recovery annotation is
        # published. Its mode-specific search policies need this context now.
        self.task_info.update(
            episode_variant="recovery",
            intervention_type=request.metadata.get("intervention_type"),
            intervention_mode=request.metadata.get("intervention_mode"),
        )
        robot_state = find_rigid_body_state(snapshot, env.robot_prim_path)
        if robot_state is not None:
            robot_xy = np.asarray(robot_state.position, dtype=float)[:2]
            self.task_info["robot_spawn_xy"] = [float(v) for v in robot_xy]
            previous_candidate = deepcopy(
                self.task_info.get("selected_grasp_candidate")
            )
            source_grasp_keys = (
                "target_pos",
                "target_grasp_quat_xyzw",
                "target_grasp_pitch",
                "target_gripper_width",
                "target_grasp_tcp_depth",
                "grasp_region",
                "target_grasp_nominal_obj_to_tcp",
                "target_grasp_point_local_offset",
                "target_grasp_nominal_tcp_local_offset",
                "target_grasp_dist_threshold",
                "target_grasp_dist_threshold_profile_min",
                "target_pregrasp_offset",
                "selected_grasp_accessible_side_alignment",
                "selected_grasp_candidate",
            )
            source_grasp_info = {
                key: deepcopy(self.task_info[key])
                for key in source_grasp_keys
                if key in self.task_info
            }
            for key in list(self.task_info):
                if (
                    key in self._RECOVERY_GRASP_RUNTIME_KEYS
                    or key.startswith("grasp_library_")
                    or key.startswith("grasp_accessible_")
                    or key.startswith("grasp_top_down_")
                    or key.startswith("selected_grasp_")
                ):
                    self.task_info.pop(key, None)
            self.task_info["target_ready"] = False
            self._update_grasp_target(
                snapshot,
                {
                    "robot_world_pose": (
                        np.asarray(robot_state.position, dtype=float),
                        np.asarray(robot_state.orientation, dtype=float),
                    )
                },
                force_reselect=True,
            )
            if not bool(self.task_info.get("target_ready", False)):
                raise RuntimeError(
                    "Recovery reset could not select a grasp pose from the "
                    "current robot/object state."
                )
            current_candidate = deepcopy(
                self.task_info.get("selected_grasp_candidate")
            )
            self.task_info["recovery_grasp_reselected"] = True
            self.task_info["recovery_grasp_previous_candidate"] = previous_candidate
            self.task_info["recovery_grasp_source_clean_info"] = source_grasp_info
            self.task_info["recovery_grasp_geometric_candidate"] = current_candidate
            target = np.asarray(
                self.task_info.get("target_pos", [0, 0, 0]), dtype=float
            )
            self.task_info["robot_initial_distance_to_target"] = float(
                np.linalg.norm(target[:2] - robot_xy)
            )
        else:
            raise RuntimeError(
                "Recovery reset snapshot is missing the robot rigid-body pose."
            )

        self._episode_variant = "recovery"
        self._recovery_group_id = str(
            request.metadata.get("recovery_group_id")
            or context.get("recovery_group_id")
            or context.get("source_episode_id")
        )
        self._recovery_metadata = deepcopy(request.metadata)
        self._pending_recovery_request = None
        # A recovery episode resumes an interrupted snapshot, so do not claim
        # that it satisfies the clean reset's closed-gripper invariant.  EEF
        # recovery does not navigate; base-perturbation recovery explicitly
        # preserves this snapshot gripper state instead of compacting it.
        self.task_info["base_nav_grippers_closed_at_reset"] = False
        self._append_episode_init_metric()

    def _recovery_annotation(self) -> dict[str, Any]:
        from long_horizon_vla.utils.momanip_mixture_metadata import mixture_metadata

        annotation = {
            "task_version": "pick_v0.5",
            "task_behavior_version": PICK_V0_5_BEHAVIOR_VERSION,
            "episode_variant": self._episode_variant,
            "grasp_depth_strategy": getattr(getattr(self, "config", None), "grasp_depth_strategy", "legacy"),
            "grasp_depth_execution_enabled": getattr(getattr(self, "config", None), "grasp_depth_execution_enabled", True),
            "recovery_group_id": self._recovery_group_id,
            **self._recovery_metadata,
        }
        if shared_pick_release(getattr(self, "config", None)):
            annotation.update(dataset_version="v0.5.7", task_version="pick_v0.5.7",
                              task_behavior_version="pick_v0.5.7", pick_behavior_version="pick_v0.5.7")
        annotation.update(mixture_metadata())
        return annotation

    def _append_episode_init_metric(self) -> None:
        annotation = self._recovery_annotation()
        self.task_info.update(annotation)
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
                "language_instruction_zh": self.task_info.get(
                    "language_instruction_zh"
                ),
                "used_arm": self.task_info.get("used_arm"),
                "robot_initial_distance_to_target": self.task_info.get(
                    "robot_initial_distance_to_target"
                ),
                "objects": self.task_info.get("objects", []),
                **annotation,
            }
        )


__all__ = ["MomanipPickV0_5Task", "MomanipPickV0_5TaskConfig"]
