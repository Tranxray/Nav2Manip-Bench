from __future__ import annotations

from long_horizon_vla.runtime.pick_success import DISTRACTOR_LIFT_M
from long_horizon_vla.utils.momanip_object_sampling import (
    POLICIES as OBJECT_SAMPLING_POLICIES, choose_asset, coarse_class_order,
)

from long_horizon_vla.task.momanip.reset_pose import COMPACT_ARM_JOINT_TARGETS
from long_horizon_vla.task.momanip.pick_release import shared_pick_release
from long_horizon_vla.task.momanip.recovery_clean_hint import HINT_KEY, matching_clean_hint
from long_horizon_vla.task.momanip.round_grasp import COVERAGE_KEY

import hashlib
import json
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from long_horizon_vla.utils.momanip_pair_retention import (
    ACCEPTED_SINGLE_POLICY, COMPLETE_PAIR_EVAL_POLICY, MIN_TWO_TARGETS_POLICY,
)

from long_horizon_vla.utils.momanip_instruction_grounding import (
    class_unique_grounding,
    platform_instruction_name,
)
from long_horizon_vla.utils.momanip_instruction_taxonomy import (
    INSTRUCTION_TAXONOMY_VERSION, V0_6_INSTRUCTION_ANNOTATION_VERSION,
    reviewed_instruction_classes,
)

from long_horizon_vla.solver import quat_to_matrix
from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.momanip.base_pick_task import (
    _PLACEMENT_FLOOR,
    _contact_name_pair,
)
from long_horizon_vla.task.momanip.momanip_clutter_layout import (
    ClutterObjectPlacement,
    ClutterPlatformPlacement,
    circle_separated,
    obbs_separated,
    object_footprint_offsets,
    sample_support_position_in_obb,
)
from long_horizon_vla.task.momanip.momanip_pick_v0_5_task import (
    PICK_V0_5_BEHAVIOR_VERSION,
    MomanipPickV0_5Task,
    MomanipPickV0_5TaskConfig,
)
from long_horizon_vla.task.momanip.scene_config import (
    MomanipObjectSpec,
    MomanipPlatformSpec,
)
from long_horizon_vla.utils.snapshot_accessors import (
    find_joint_state,
    find_rigid_body_state,
    joint_position_map,
)

_ROLE_TARGET = "target"
_ROLE_TARGET_DISTRACTOR = "target_platform_distractor"
_ROLE_CONTEXT_DISTRACTOR = "context_platform_distractor"


@dataclass(slots=True)
class MomanipTargetAssignmentRequest:
    """Replay one settled layout with a different instruction target."""

    snapshot: Any
    task_context: dict[str, Any]
    target_prim_path: str
    assignment_index: int
    attempt_index: int = 0
    first_assignment_accepted: bool | None = None


@dataclass
class MomanipPickV0_6TaskConfig(MomanipPickV0_5TaskConfig):
    """v0.5.7.1 behavior plus declarative clutter-scene composition.

    Inherited fields intentionally keep their v0.5 defaults.  v0.6 owns only
    the number, placement, support and quality rules of additional scene
    entities; it must not redefine target physics, target placement, robot
    spawn, grasp selection or planner behavior.
    """
    spatial_platform_sampling_enabled: bool = False
    spatial_platform_cell_size: float = 2.0
    spatial_platform_sampling_timeout_s: float = 10.0
    target_platform_distractors_min: int = 1
    target_platform_distractors_max: int = 3
    # Keep v0.6's primary sampler bounded: the inherited reset A* is only a
    # coarse certificate and changes the sampled layout without proving the
    # final arm-safe goal.  The rollout planner remains authoritative for A.
    clutter_reset_full_nav_path_validation: bool = False
    # B reuses A's frozen start but occupies another support point.  Its route
    # check is also a useful platform-level topology filter for the pair.
    # Disabling it admits fast-to-sample layouts which repeatedly fail both A
    # and B later in formal base navigation.
    clutter_reset_target_pair_route_validation: bool = True
    # Clutter adds a stricter two-target wall-lane gate.  If a sampled asset
    # cannot find such a wall pose promptly, use the inherited open-platform
    # fallback instead of spending minutes exhausting every center/yaw pair.
    clutter_reset_wall_pose_timeout_s: float = 5.0
    # Failed B-target stand checks should reject a layout promptly rather than
    # multiplying asset trials by every stand and placement retry.
    clutter_reset_target_pair_timeout_s: float = 8.0
    # A randomly placed open platform can expose only one lateral half of its
    # otherwise valid manipulation edge to the scene.  Retrying object poses
    # on that same platform cannot create a reachable A/B pair.  Permit one
    # complete platform/layout resample for this specific bounded exhaustion;
    # unrelated reset errors still surface immediately.
    clutter_reset_layout_attempts: int = 2
    context_platforms_min: int = 0
    context_platforms_max: int = 1
    context_objects_per_platform_min: int = 1
    context_objects_per_platform_max: int = 3
    # Distractors should be visually meaningful without turning every sampled
    # layout into a narrow-passage manipulation problem.  The target clearance
    # additionally reserves room for the fingers, wrist and approach sweep.
    clutter_object_clearance: float = 0.04
    clutter_target_clearance: float = 0.22
    # Pair separation is footprint-aware: placement takes the larger of this
    # modest center-distance floor and radius(A) + radius(B) + target clearance.
    # A fixed 0.52 m floor was unnecessarily stricter than the actual v0.5
    # gripper/wrist collision checks and removed otherwise valid platforms.
    clutter_target_pair_min_separation: float = 0.30
    # Keep paired targets within one practical local manipulation zone.  An
    # object near the opposite end of a long platform can pass coarse support
    # checks while having no collision-safe arm solution from any v0.5 goal.
    clutter_target_pair_max_separation: float = 0.65
    clutter_platform_clearance: float = 0.35
    # Context platforms are visual/navigation distractors, not a license to
    # initialize the robot with its reset arm already beside furniture.  The
    # chassis-only nav footprint does not cover the reset/stow right arm, so
    # reserve an explicit point-to-OBB radius while sampling the shared A/B
    # robot start.  This is a scene-composition gate; rollout navigation and
    # its inherited v0.5.7.1 collision margins remain unchanged.
    clutter_robot_context_platform_clearance: float = 0.80
    clutter_robot_context_platform_clearance_retries: int = 8
    # On tall wall-access tables, the inherited 45% lower access ratio can put
    # a side-grasp target about 0.50 m inboard.  Keep ordinary/v0.5 sampling,
    # but place paired high-table targets in the actual accessible edge lane.
    clutter_high_platform_height: float = 0.58
    clutter_high_platform_wall_access_min_ratio: float = 0.76
    # A seat/bed AABB includes arms, backrests and gaps.  It is not a valid
    # rectangular support map unless the asset has an explicitly calibrated
    # local support rectangle.  Keep these assets available for legacy
    # single-object tasks and allow an explicit opt-in for future calibration.
    clutter_allow_implicit_seat_support: bool = False
    clutter_object_placement_retries: int = 96
    target_candidate_placement_retries: int = 16
    # A full pool can contain hundreds of assets.  Trying every asset after a
    # particular v0.5 target pose leaves no legal B point turns a cheap layout
    # rejection into a multi-minute reset.  Probe a bounded, class-balanced
    # set (one random asset plus the smallest-footprint fallback per class),
    # then resample the primary v0.5 placement instead.
    target_candidate_assets_per_class: int = 2
    object_sampling_group_policy: str = "instruction_class"
    target_pair_layout_retries: int = 8
    # Empty preserves the legacy capacity sampler. A nonempty schedule selects
    # the count before the platform; failed resets must not skip dense slots.
    multi_target_count_schedule: tuple[int, ...] = ()
    multi_target_count_room_retries: int = 3
    multi_target_capacity_grid_prefilter_enabled: bool = False
    # Opt in only for v0.6.8. Other versions retain their existing side policy.
    multi_target_open_multiside_probability: float = 0.0
    multi_target_support_contour_enabled: bool = False
    clutter_platform_placement_retries: int = 96
    clutter_object_offstage_origin: tuple[float, float, float] = (150.0, 150.0, 0.5)
    clutter_object_offstage_spacing: float = 0.35
    clutter_support_xy_tolerance: float = 0.035
    clutter_support_z_tolerance: float = 0.05
    clutter_displacement_tolerance: float = 0.08
    clutter_lift_tolerance: float = DISTRACTOR_LIFT_M
    # Every accepted layout is demonstrated twice: once for the originally
    # sampled target and once for one same-platform object, with the physics
    # snapshot and robot spawn held exactly fixed. Qualified single members
    # are retained; complete pairs are marked separately in published data.
    scene_cleanup_enabled: bool = False
    scene_cleanup_reclaim_space_enabled: bool = False
    scene_cleanup_cache_root: str = ""
    scene_cleanup_shared_project_parts: tuple[str, ...] = ()
    scene_cleanup_source_project_parts: tuple[str, ...] = ()
    optional_target_access_enabled: bool = True
    initial_robot_contact_validation: bool = False
    fail_on_distractor_contact: bool = True
    fail_on_distractor_displacement: bool = True
    # Enable in paired validation before changing established collection defaults.
    initial_navigation_clearance_validation: bool = False

    target_assignment_pairing_enabled: bool = True
    target_assignment_retention_policy: str = ACCEPTED_SINGLE_POLICY
    # The planner is deterministic for a frozen snapshot.  Replaying the same
    # failed B assignment only duplicates one failure and crowds out new
    # placements, so production advances to a new layout by default.
    target_assignment_retry_limit: int = 0


class MomanipPickV0_6Task(MomanipPickV0_5Task):
    """Pick v0.6: one target amid same-platform and contextual clutter."""

    name = "momanip_pick_v0_6"
    counterfactual_target_assignment_enabled = True

    @property
    def multi_target_assignment_enabled(self) -> bool:
        return getattr(getattr(self, "config", None), "target_assignment_retention_policy", None) == MIN_TWO_TARGETS_POLICY

    @property
    def retain_unpaired_successes(self) -> bool:
        return self.config.target_assignment_retention_policy == ACCEPTED_SINGLE_POLICY

    # Match the symmetric compact arm reset used by the v1.3 collection.
    # Override only clean initialization; snapshot resets keep their recorded
    # joints, and the inherited planner still owns stow/return targets.
    _INIT_JOINT_POSITIONS = {
        **MomanipPickV0_5Task._INIT_JOINT_POSITIONS,
        **COMPACT_ARM_JOINT_TARGETS,
    }

    _RECOVERY_CONTEXT_ATTRS = MomanipPickV0_5Task._RECOVERY_CONTEXT_ATTRS + (
        "_episode_active_candidate_prims",
        "_clutter_object_placements",
        "_context_platform_placements",
        "_context_platform_specs",
        "_context_surface_samplers",
        "_target_platform_pose_7d",
        "_episode_layout",
        "_clutter_settled_reference",
    )

    def __init__(
        self,
        config: MomanipPickV0_6TaskConfig | None = None,
        *,
        agent: Any = None,
    ) -> None:
        config = config or MomanipPickV0_6TaskConfig()
        self._validate_clutter_config(config)
        super().__init__(config, agent=agent)
        self.config: MomanipPickV0_6TaskConfig
        self.metadata["description"] = "momanip_pick_v0_6 cluttered pick task"
        self._clutter_object_placements: list[ClutterObjectPlacement] = []
        self._context_platform_placements: list[ClutterPlatformPlacement] = []
        self._context_platform_specs: list[MomanipPlatformSpec] = []
        self._context_surface_samplers: dict[str, FurnitureSurfaceSampler] = {}
        self._target_platform_pose_7d: list[float] | None = None
        self._episode_layout: dict[str, Any] = {}
        self._clutter_settled_reference: dict[str, list[float]] = {}
        self._pending_target_assignment_request: (
            MomanipTargetAssignmentRequest | None
        ) = None
        self._current_target_assignment_request: (
            MomanipTargetAssignmentRequest | None
        ) = None
        self._counterfactual_target_request: (
            MomanipTargetAssignmentRequest | None
        ) = None
        self._multi_target_requests: list[MomanipTargetAssignmentRequest] = []
        self._multi_target_accepted: set[str] = set()
        self._last_target_candidate_nav_route: dict[str, Any] | None = None

    def _platform_surface_margin(
        self,
        platform_spec: MomanipPlatformSpec | None,
    ) -> float:
        """Allow each inherited platform asset to own its calibrated edge margin."""

        margin = (
            self.config.furniture_surface_margin
            if platform_spec is None or platform_spec.margin is None
            else platform_spec.margin
        )
        return max(0.0, float(margin))

    def _object_payload(
        self,
        spec: MomanipObjectSpec,
        *,
        is_target: bool,
    ) -> dict[str, Any]:
        payload = super()._object_payload(spec, is_target=is_target)
        taxonomy = spec.instruction_taxonomy
        payload.update(
            {
                "instruction_class": taxonomy.class_id,
                "instruction_class_name": taxonomy.name_en,
                "instruction_class_zh": taxonomy.name_zh,
                "visual_confusion_group": taxonomy.confusion_group,
                "instruction_taxonomy_version": INSTRUCTION_TAXONOMY_VERSION,
            }
        )
        return payload

    @staticmethod
    def _validate_clutter_config(config: MomanipPickV0_6TaskConfig, *, require_platform_pool: bool = True) -> None:
        if not 0.0 <= config.multi_target_open_multiside_probability <= 1.0:
            raise ValueError("multi_target_open_multiside_probability must be in [0, 1]")
        if config.multi_target_count_schedule and (
            config.target_assignment_retention_policy != "min_two_targets_v1"
            or config.multi_target_count_room_retries < 1
            or any(not isinstance(n, int) or not 2 <= n <= min(6, 1 + config.target_platform_distractors_max)
                   for n in config.multi_target_count_schedule)
        ):
            raise ValueError("multi_target_count_schedule requires multi-target mode and counts within configured capacity")
        unreviewed = [
            spec.object_id for spec in config.object_specs
            if spec.object_id.startswith("pickandplace_")
            and spec.object_id not in reviewed_instruction_classes()
        ]
        if unreviewed:
            raise ValueError(f"pick_v0.6 production assets need reviewed instruction classes: {unreviewed}")
        ranges = (
            (
                "target_platform_distractors",
                config.target_platform_distractors_min,
                config.target_platform_distractors_max,
            ),
            (
                "context_platforms",
                config.context_platforms_min,
                config.context_platforms_max,
            ),
            (
                "context_objects_per_platform",
                config.context_objects_per_platform_min,
                config.context_objects_per_platform_max,
            ),
        )
        for name, minimum, maximum in ranges:
            if int(minimum) < 0 or int(maximum) < int(minimum):
                raise ValueError(
                    f"Invalid {name} range: minimum={minimum}, maximum={maximum}"
                )
        minimum_context_object_count = int(
            config.context_platforms_min
        ) * int(config.context_objects_per_platform_min)
        minimum_object_count = (
            1
            + int(config.target_platform_distractors_min)
            + minimum_context_object_count
        )
        if len(config.object_specs) < minimum_object_count:
            raise ValueError(
                "pick_v0.6 object pool is too small for the configured minimum "
                "layout: requires at least "
                f"{minimum_object_count} objects (one target, "
                f"{int(config.target_platform_distractors_min)} target-platform "
                "distractors, and "
                f"{minimum_context_object_count} "
                "context objects), but received "
                f"{len(config.object_specs)}"
            )
        taxonomies = [spec.instruction_taxonomy for spec in config.object_specs]
        unclassified = [
            spec.object_id
            for spec, taxonomy in zip(
                config.object_specs,
                taxonomies,
                strict=True,
            )
            if taxonomy.class_id == "object"
            or taxonomy.confusion_group == "unclassified"
        ]
        if unclassified:
            raise ValueError(
                "pick_v0.6 object pool contains unclassified instruction "
                f"assets: {unclassified}"
            )
        distinct_groups = {taxonomy.confusion_group for taxonomy in taxonomies}
        minimum_distinct_on_one_platform = max(
            1 + int(config.target_platform_distractors_min),
            int(config.context_objects_per_platform_min),
        )
        if len(distinct_groups) < minimum_distinct_on_one_platform:
            raise ValueError(
                "pick_v0.6 object pool has insufficient visual class "
                "diversity for per-platform-unique instructions: requires "
                f"at least {minimum_distinct_on_one_platform} confusion "
                f"groups, received {sorted(distinct_groups)}"
            )
        minimum_platform_count = 1 + int(config.context_platforms_min)
        if require_platform_pool and len(config.platform_specs) < minimum_platform_count:
            raise ValueError(
                "pick_v0.6 platform pool is too small for the configured minimum "
                f"layout: requires at least {minimum_platform_count} platforms "
                "(one target platform plus "
                f"{int(config.context_platforms_min)} context platforms), but "
                f"received {len(config.platform_specs)}"
            )
        if config.clutter_object_clearance < 0.0:
            raise ValueError("clutter_object_clearance must be non-negative")
        if config.clutter_target_clearance < config.clutter_object_clearance:
            raise ValueError(
                "clutter_target_clearance must be >= clutter_object_clearance"
            )
        if config.clutter_target_pair_max_separation < 0.0:
            raise ValueError(
                "clutter_target_pair_max_separation must be non-negative"
            )
        if config.clutter_target_pair_min_separation < 0.0:
            raise ValueError(
                "clutter_target_pair_min_separation must be non-negative"
            )
        if (
            config.clutter_target_pair_max_separation > 0.0
            and config.clutter_target_pair_min_separation
            > config.clutter_target_pair_max_separation
        ):
            raise ValueError(
                "clutter_target_pair_min_separation must be <= "
                "clutter_target_pair_max_separation"
            )
        if config.clutter_platform_clearance < 0.0:
            raise ValueError("clutter_platform_clearance must be non-negative")
        if config.clutter_robot_context_platform_clearance < 0.0:
            raise ValueError(
                "clutter_robot_context_platform_clearance must be non-negative"
            )
        if config.clutter_robot_context_platform_clearance_retries <= 0:
            raise ValueError(
                "clutter_robot_context_platform_clearance_retries must be positive"
            )
        if float(config.clutter_reset_wall_pose_timeout_s) < 0.0:
            raise ValueError(
                "clutter_reset_wall_pose_timeout_s must be non-negative"
            )
        if float(config.clutter_reset_target_pair_timeout_s) < 0.0:
            raise ValueError(
                "clutter_reset_target_pair_timeout_s must be non-negative"
            )
        if int(config.clutter_reset_layout_attempts) <= 0:
            raise ValueError("clutter_reset_layout_attempts must be positive")
        if not 0.0 <= float(config.clutter_high_platform_wall_access_min_ratio) <= 1.0:
            raise ValueError(
                "clutter_high_platform_wall_access_min_ratio must be in [0, 1]"
            )
        if config.object_sampling_group_policy not in OBJECT_SAMPLING_POLICIES:
            raise ValueError("Unknown object_sampling_group_policy")
        if int(config.target_candidate_assets_per_class) <= 0:
            raise ValueError(
                "target_candidate_assets_per_class must be positive"
            )
        if int(config.target_pair_layout_retries) <= 0:
            raise ValueError("target_pair_layout_retries must be positive")
        if int(config.target_assignment_retry_limit) < 0:
            raise ValueError("target_assignment_retry_limit must be non-negative")
        if config.target_assignment_retention_policy not in {
            ACCEPTED_SINGLE_POLICY, COMPLETE_PAIR_EVAL_POLICY, MIN_TWO_TARGETS_POLICY,
        }:
            raise ValueError("unknown target assignment retention policy")
        if config.target_assignment_retention_policy == MIN_TWO_TARGETS_POLICY and (
            not shared_pick_release(config)
            or not config.target_assignment_pairing_enabled
            or int(config.target_platform_distractors_min) != 1
            or not 1 <= int(config.target_platform_distractors_max) <= 5
            or int(config.target_assignment_retry_limit) != 0
        ):
            raise ValueError("multi-target collection requires shared baseline, 2..6 objects, pairing and no retries")
        if config.target_assignment_retention_policy == COMPLETE_PAIR_EVAL_POLICY and (
            not config.target_assignment_pairing_enabled
            or int(config.target_platform_distractors_min) < 1
            or config.recovery_enabled
        ):
            raise ValueError("complete-pair evaluation requires pairing, a distractor, and recovery disabled")

    @property
    def target_assignment_pairing_enabled(self) -> bool:
        return bool(
            self.config.target_assignment_pairing_enabled
            and int(self.config.target_platform_distractors_min) >= 1
        )

    def prepare_target_assignment_episode(
        self,
        request: MomanipTargetAssignmentRequest,
    ) -> None:
        self._pending_target_assignment_request = request

    def capture_target_assignment_group(self, snapshot: Any) -> None:
        """Capture the clean reset before rollout so its target can be swapped."""

        if not self.target_assignment_pairing_enabled:
            return
        if int(self.task_info.get("target_assignment_index", -1)) != 0:
            return
        candidate_prims = list(
            self.task_info.get("target_candidate_prim_paths") or []
        )
        if self.multi_target_assignment_enabled:
            if not 2 <= len(candidate_prims) <= 6 or len(set(candidate_prims)) != len(candidate_prims):
                raise RuntimeError("multi-target group requires 2..6 distinct candidates")
            group_id = self.task_info.get("target_assignment_group_id")
            advance_schedule = bool(self.config.multi_target_count_schedule) and group_id != getattr(self, "_count_schedule_last_group", None)
            if advance_schedule and len(candidate_prims) != self._requested_layout_target_count:
                raise RuntimeError("Captured group does not match scheduled target count")
            # Keep the full physical candidate list and its stable indices.
            # Bounded access-check failures on optional objects are distractors,
            # not reasons to discard the already viable layout.
            skipped = {
                str(row["prim_path"])
                for row in self.task_info.get("target_candidate_placement_validation", [])
                if row.get("stand_reachable") is False
            }
            self.task_info["target_assignment_skipped_prim_paths"] = [
                str(prim) for prim in candidate_prims if str(prim) in skipped
            ]
            self.task_info["target_assignment_skip_reason"] = (
                "bounded_reset_access_check_failed" if skipped else None
            )
            self._multi_target_accepted = set()
            context = self.capture_recovery_context()
            self._multi_target_requests = [
                MomanipTargetAssignmentRequest(
                    snapshot=deepcopy(snapshot), task_context=deepcopy(context),
                    target_prim_path=str(prim), assignment_index=index,
                )
                for index, prim in enumerate(candidate_prims[1:], start=1)
                if str(prim) not in skipped
            ]
            if advance_schedule:
                self._count_schedule_index += 1
                self._requested_layout_target_count = None
                self._count_schedule_last_group = group_id
            return
        if len(candidate_prims) != 2:
            raise RuntimeError(
                "pick_v0.6 target pairing requires exactly two selected "
                f"candidate prims, received {candidate_prims}"
            )
        context = self.capture_recovery_context()
        self._counterfactual_target_request = MomanipTargetAssignmentRequest(
            # Some simulator snapshot implementations retain numpy buffers
            # that continue to alias live mjData. Freeze the reset state now;
            # otherwise the successful A rollout can silently turn the stored
            # "initial" state into A's terminal grasp pose before B resets.
            snapshot=deepcopy(snapshot),
            task_context=context,
            target_prim_path=str(candidate_prims[1]),
            assignment_index=1,
        )

    def record_target_assignment_outcome(
        self,
        *,
        accepted: bool,
    ) -> list[MomanipTargetAssignmentRequest]:
        """Advance or retry the counterfactual member of a target pair."""

        if not self.target_assignment_pairing_enabled:
            return []
        assignment_index = int(
            self.task_info.get("target_assignment_index", -1)
        )
        group_id = self.task_info.get("target_assignment_group_id")
        self.append_metric_line(
            {
                "event": "target_assignment_outcome",
                "target_assignment_group_id": group_id,
                "target_assignment_index": assignment_index,
                "target_object_id": self.task_info.get("target_object_id"),
                "accepted": bool(accepted),
            }
        )
        if self.multi_target_assignment_enabled:
            if accepted:
                self._multi_target_accepted.add(str(self.task_info["target_object_id"]))
            self.task_info["target_assignment_group_complete"] = len(self._multi_target_accepted) >= 2
            self.task_info["target_assignment_successful_target_count"] = len(self._multi_target_accepted)
            self._current_target_assignment_request = None
            if assignment_index == 0:
                requests = self._multi_target_requests
                self._multi_target_requests = []
                return requests
            return []
        if assignment_index == 0:
            request = self._counterfactual_target_request
            self._counterfactual_target_request = None
            # Always evaluate B for a captured placement.  Conditioning the
            # counterfactual rollout on A succeeding silently biases retained
            # diagnostics and target exposure toward whichever object happens
            # to be easiest. Qualified members are retained independently;
            # an A failure still prevents this pair from being marked complete.
            self.task_info["target_assignment_first_accepted"] = bool(accepted)
            return (
                [replace(request, first_assignment_accepted=bool(accepted))]
                if request is not None
                else []
            )
        request = self._current_target_assignment_request
        self._current_target_assignment_request = None
        first_accepted = bool(
            request is not None and request.first_assignment_accepted
        )
        self.task_info["target_assignment_first_accepted"] = first_accepted
        self.task_info["target_assignment_group_complete"] = bool(
            first_accepted and accepted
        )
        if accepted or request is None:
            return []
        if int(request.attempt_index) >= int(
            self.config.target_assignment_retry_limit
        ):
            return []
        retry = replace(
            request,
            attempt_index=int(request.attempt_index) + 1,
        )
        return [retry]

    def record_target_assignment_reset_failure(
        self,
        request: MomanipTargetAssignmentRequest,
    ) -> list[MomanipTargetAssignmentRequest]:
        """Retry a replay whose snapshot reset failed before rollout."""

        context_info = request.task_context.get("task_info", {})
        self.append_metric_line(
            {
                "event": "target_assignment_outcome",
                "target_assignment_group_id": context_info.get(
                    "target_assignment_group_id"
                ),
                "target_assignment_index": int(request.assignment_index),
                "target_object_id": self._spec_by_prim[
                    request.target_prim_path
                ].object_id,
                "accepted": False,
                "failure_reason": "reset_exception",
            }
        )
        self._pending_target_assignment_request = None
        self._current_target_assignment_request = None
        if int(request.attempt_index) >= int(
            self.config.target_assignment_retry_limit
        ):
            return []
        return [
            replace(
                request,
                attempt_index=int(request.attempt_index) + 1,
            )
        ]

    def reset(self, env: Any, episode_id: str | None = None, *,
              seed: int | None = None, snapshot: Any | None = None) -> None:
        if not self.config.scene_cleanup_enabled:
            return self._reset_layout(env, episode_id, seed=seed, snapshot=snapshot)
        if not self.multi_target_assignment_enabled or not (self.config.scene_cleanup_cache_root or self.config.scene_cleanup_shared_project_parts):
            raise ValueError("Scene cleanup requires multi-target mode and a persistent cache root")
        from .scene_cleanup_runtime import SceneCleanupRuntime, spatial_reset_failure
        if not hasattr(self, "_scene_cleanup_runtime"):
            self._scene_cleanup_runtime = SceneCleanupRuntime(self, env)
        cleanup = self._scene_cleanup_runtime
        started = time.monotonic()
        attempts = []
        layout_checks = []
        choices = []

        def record_layout(error=None, selection=None):
            # Preserve each attempt before the next reset clears task_info.
            layout_checks.append({
                "removed_roots": list(selection["roots"]) if selection else [],
                "layout_validated": error is None,
                "error": str(error) if error is not None else None,
                "platform": getattr(getattr(self, "_active_platform_spec", None), "platform_id", None),
                "platform_dimensions": getattr(getattr(self, "_active_platform_spec", None), "dimensions", None),
                "platform_pose": deepcopy(getattr(self, "_target_platform_pose_7d", None)),
                "route_precheck": deepcopy(self.task_info.get("vln_platform_route_precheck")),
                "route_precheck_budget": deepcopy(self.task_info.get("vln_platform_route_precheck_budget")),
                "spawn_mode": getattr(self, "_active_platform_spawn_mode", None),
                "open_operational_clearance": deepcopy(self.task_info.get("platform_open_operational_clearance_last")),
                "platform_access": deepcopy(self.task_info.get("vln_platform_sample_recovery")),
                "target_layout": deepcopy(self.task_info.get("target_pair_layout_sampling")),
                "layout_resampling": deepcopy(self.task_info.get("clutter_reset_layout_resampling")),
                "reset_attempt_timing": deepcopy(self.task_info.get("clutter_reset_attempt_timing")),
            })

        def publish(exhausted):
            self.task_info["scene_cleanup"] = {
                **cleanup.metadata(), "failed_attempts": attempts,
                "candidate_count": len(choices), "layout_checks": layout_checks,
                "unmapped_roots": list(getattr(cleanup, "unmapped_roots", [])),
                "candidate_search": deepcopy(getattr(cleanup, "choice_diagnostics", {})),
                "elapsed_s": time.monotonic() - started, "exhausted": exhausted,
            }

        if snapshot is None:
            cleanup.switch(None)
        else:
            request = (self._pending_target_assignment_request
                       or getattr(self, "_pending_recovery_request", None))
            if request is not None:
                cleanup.restore_metadata(request.task_context.get("task_info", {}).get("scene_cleanup"))
                cleanup.restore_candidate_physics(request.task_context)
        try:
            self._reset_layout(env, episode_id, seed=seed, snapshot=snapshot)
        except RuntimeError as error:
            if snapshot is not None or not spatial_reset_failure(error):
                raise
            attempts.append(str(error))
            record_layout(error)
            choices = cleanup.choices(seed)
            for selection in choices:
                cleanup.switch(selection)
                try:
                    self._reset_layout(env, episode_id, seed=seed, snapshot=None)
                    record_layout(selection=selection)
                    break
                except RuntimeError as retry_error:
                    attempts.append(str(retry_error))
                    record_layout(retry_error, selection)
                    if not spatial_reset_failure(retry_error):
                        publish(True)
                        raise
            else:
                publish(True)
                raise error
        else:
            record_layout()
        publish(False)

    def _reset_layout(
        self,
        env: Any,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: Any | None = None,
    ) -> None:
        request = (
            self._pending_target_assignment_request
            if snapshot is not None
            else None
        )
        if request is not None:
            # BasePickTask computes the geometry-center offset before returning
            # from a snapshot reset, so the new target must be installed first.
            self._target_prim_path = str(request.target_prim_path)
        reset_attempt_limit = (
            1
            if snapshot is not None
            else max(1, int(self.config.clutter_reset_layout_attempts))
        )
        layout_failures: list[str] = []
        reset_timings: list[dict[str, Any]] = []

        def layout_diagnostics():
            # The next internal reset clears task_info. Keep the rejected
            # proposal and its budgets so a later cleanup cannot hide the
            # first divergence of a seeded run.
            keys = (
                "target_object_id", "clutter_platform_prefilter",
                "platform_wall_spawn_timeout", "platform_wall_spawn_work", "vln_platform_route_precheck",
                "vln_platform_route_precheck_budget", "target_pair_layout_sampling",
                "target_candidate_sampling_diagnostics",
            )
            return dict(platform_id=getattr(getattr(self, "_active_platform_spec", None), "platform_id", None),
                        **{key: deepcopy(self.task_info[key]) for key in keys if key in self.task_info})

        for reset_attempt in range(reset_attempt_limit):
            self._clutter_object_placements = []
            self._context_platform_placements = []
            self._context_platform_specs = []
            self._context_surface_samplers = {}
            self._target_platform_pose_7d = None
            self._episode_layout = {}
            self._clutter_settled_reference = {}
            self._last_target_candidate_nav_route = None
            reset_started = time.monotonic()
            try:
                # Passing no seed on an internal retry keeps the deterministic
                # RNG stream moving instead of recreating the failed layout.
                super().reset(
                    env,
                    episode_id=episode_id,
                    seed=seed if reset_attempt == 0 else None,
                    snapshot=snapshot,
                )
            except RuntimeError as exc:
                reset_timings.append({
                    "attempt": reset_attempt + 1,
                    "elapsed_s": time.monotonic() - reset_started,
                    "error": str(exc),
                    "stages_s": deepcopy(self.task_info.get("clutter_reset_stage_timing_s", {})),
                    "layout_diagnostics": layout_diagnostics(),
                })
                self.task_info["clutter_reset_attempt_timing"] = deepcopy(reset_timings)
                layout_exhausted = self._is_layout_sampling_failure(exc)
                from .scene_cleanup_runtime import spatial_reset_failure
                if not (layout_exhausted or spatial_reset_failure(exc)):
                    raise
                self._on_layout_sampling_failure(exc)
                layout_failures.append(str(exc))
                if (reset_attempt + 1 >= reset_attempt_limit
                        or self._layout_sampling_retry_exhausted(exc)):
                    self.task_info["clutter_reset_layout_resampling"] = {
                        "attempts": int(reset_attempt + 1),
                        "retry_limit": int(reset_attempt_limit),
                        "failures": list(layout_failures),
                        "exhausted": True,
                    }
                    raise
                continue
            reset_timings.append({
                "attempt": reset_attempt + 1,
                "elapsed_s": time.monotonic() - reset_started,
                "error": None,
                "stages_s": deepcopy(self.task_info.get("clutter_reset_stage_timing_s", {})),
                "layout_diagnostics": layout_diagnostics(),
            })
            self.task_info["clutter_reset_attempt_timing"] = deepcopy(reset_timings)
            if layout_failures:
                self.task_info["clutter_reset_layout_resampling"] = {
                    "attempts": int(reset_attempt + 1),
                    "retry_limit": int(reset_attempt_limit),
                    "failures": list(layout_failures),
                    "exhausted": False,
                }
            if request is not None:
                self._restore_target_assignment_context(request)
            return

    def _on_layout_sampling_failure(self, exc: RuntimeError) -> None:
        """Allow a task to retain its support while reducing a failed layout."""

    def _layout_sampling_retry_exhausted(self, exc: RuntimeError) -> bool:
        """Whether this reset's persistent proposal state has no next draw."""
        return False

    def _is_layout_sampling_failure(self, exc: RuntimeError) -> bool:
        return str(exc).startswith(
            "Unable to sample a v0.5 target placement with feasible "
            "same-platform instruction targets"
        ) or str(exc).startswith("initial_robot_scene_collision:")

    def _validate_initial_robot_contacts(self, env: Any) -> None:
        """Reject invalid shared starts before planning any target assignment."""
        sim = env._require_simulator()
        sim.forward()
        info = {**self.task_info, "robot_prim_path": env.robot_prim_path}
        if self.agent._is_robot_colliding(sim, info):
            pair = self.agent._last_collision_pair
            self.task_info["initial_robot_contact_validation"] = {
                "ok": False, "pair": list(pair) if pair else None,
            }
            raise RuntimeError(f"initial_robot_scene_collision:{pair}")
        self.task_info["initial_robot_contact_validation"] = {"ok": True}

    def recovery_target_candidates(self, snapshot: Any) -> list[str]:
        """Other present objects on the current target's support only."""
        support = str(self.task_info.get("target_placement_mode", ""))
        return sorted(
            {
                item.spec.prim_path
                for item in self._clutter_object_placements
                if item.support_platform_prim_path == support
                and item.spec.prim_path != self._target_prim_path
                and find_rigid_body_state(snapshot, item.spec.prim_path) is not None
            }
        )

    def _switch_recovery_target(self, request, snapshot: Any, env: Any) -> None:
        """Change logical roles without moving any body in the trigger snapshot."""
        old_prim = self._target_prim_path
        new_prim = str(request.metadata["recovery_target_prim_path"])
        if new_prim not in self.recovery_target_candidates(snapshot):
            raise RuntimeError(
                f"Recovery target is absent from the same-platform layout: {new_prim}"
            )
        old_state = find_rigid_body_state(snapshot, old_prim)
        new_state = find_rigid_body_state(snapshot, new_prim)
        if old_state is None:
            raise RuntimeError(
                f"Recovery source target is absent from snapshot: {old_prim}"
            )
        support = str(self.task_info["target_placement_mode"])
        old_spec = self._spec_by_prim[old_prim]
        if self._active_platform_obb is None:
            raise RuntimeError("Target recovery requires the captured platform OBB")
        radius = object_footprint_offsets(
            old_spec, old_state.orientation, self._active_platform_obb[1]
        )[2]
        old_as_distractor = ClutterObjectPlacement(
            spec=old_spec,
            support_platform_prim_path=support,
            role=_ROLE_TARGET_DISTRACTOR,
            position=tuple(old_state.position),
            quaternion_xyzw=tuple(old_state.orientation),
            footprint_radius=float(radius),
        )
        placements = []
        for item in self._clutter_object_placements:
            state = find_rigid_body_state(snapshot, item.spec.prim_path)
            if state is None:
                raise RuntimeError(
                    f"Recovery snapshot is missing clutter: {item.spec.prim_path}"
                )
            placements.append(
                old_as_distractor
                if item.spec.prim_path == new_prim
                else replace(
                    item,
                    position=tuple(state.position),
                    quaternion_xyzw=tuple(state.orientation),
                )
            )
        self._clutter_object_placements = placements
        initial = getattr(self, "_v14_initial_annotation", None) or {}
        source_language = initial.get("language_instruction") or self.task_info.get(
            "language_instruction"
        )
        source_layout_id = self.task_info.get("layout_id")
        self._target_prim_path = new_prim
        self._target_center_offset_local = self._compute_target_center_offset_local(
            env._require_simulator()
        )
        self._distractor_prim_path = None
        self._distractor_initial_quat = None
        self._clutter_settled_reference = {}
        self._episode_layout = {}
        self._validated_nav_goal_xy = None
        self._validated_nav_path_xy = None
        # Clean target assignments use a designated side for layout diversity.
        # That is not a physical obstacle on an open platform. Reusing B's
        # assigned side here can forbid the nearby side and force a detour.
        self._restore_target_access_side(new_prim)
        wall_constrained = "wall" in {
            getattr(self, "_active_platform_spawn_mode", None),
            self.task_info.get("active_platform_spawn_mode"),
        }
        if not wall_constrained and not self.task_info.get("active_platform", {}).get(
            "scene_existing", False
        ):
            self._active_platform_access_axis = None
            self._active_platform_access_sign = None
            self._active_platform_access_dir_xy = None
            for key in (
                "active_platform_access_dir_xy",
                "active_platform_access_axis",
                "active_platform_access_sign",
            ):
                self.task_info.pop(key, None)
            self.task_info["recovery_target_access_policy"] = "replan_open_platform"
        else:
            self.task_info["recovery_target_access_policy"] = (
                "preserve_constrained_platform"
            )
        for name in (
            "_vln_route_xy",
            "_vln_pick_route_xy",
            "_vln_prevalidated_pick_approach_candidates",
            "_vln_prevalidated_pick_approach_alternatives",
            "_vln_pick_goal_route_alternatives",
        ):
            if hasattr(self, name):
                setattr(self, name, [])
        # Never restore A's frozen instruction/object labels after regenerating B.
        if hasattr(self, "_v14_initial_annotation"):
            self._v14_initial_annotation = None
        for key in list(self.task_info):
            if (
                key in self._RECOVERY_GRASP_RUNTIME_KEYS
                or key == "target_is_easiest_object"
                or key.startswith(
                    (
                        "target_ease_",
                        "target_grasp_",
                        "planner_grasp_",
                        "grasp_library_",
                        "grasp_accessible_",
                        "grasp_top_down_",
                        "selected_grasp_",
                        "vln_",
                        "online_pick_approach_",
                    )
                )
            ):
                self.task_info.pop(key, None)
        self.task_info.pop(HINT_KEY, None)
        self.task_info.pop(COVERAGE_KEY, None)
        hint = matching_clean_hint(
            request.metadata, self.task_info, new_state, new_prim,
            self._spec_by_prim[new_prim].object_id,
        )
        if hint is not None:
            self.task_info[HINT_KEY] = hint
            # Keep the clean angle available to the feasibility sweep without
            # replacing the normal initial grasp. Forcing it can hide a nearby
            # feasible grasp and manufacture a nontrivial target switch.
        self.task_info.update(
            target_prim_path=new_prim,
            target_pos=list(new_state.position),
            target_quat_xyzw=list(new_state.orientation),
            target_ready=False,
            counterfactual_target_object_id=old_spec.object_id,
            counterfactual_target_object_ids=[
                item.spec.object_id
                for item in self._clutter_object_placements
                if item.support_platform_prim_path == support
            ],
        )
        self._refresh_episode_annotations()
        self.task_info["recovery_snapshot_layout_id"] = self.task_info.get("layout_id")
        request.metadata["recovery_snapshot_layout_id"] = self.task_info[
            "recovery_snapshot_layout_id"
        ]
        self.task_info["layout_id"] = source_layout_id
        self._episode_layout["layout_id"] = source_layout_id
        self.task_info["source_language_instruction"] = source_language
        # VLN's ordinary recovery initializer publishes the pick suffix and
        # retains the parent's instruction solely as source provenance.
        if "pick_instruction" in self.task_info:
            self.task_info["language_instruction"] = source_language
        self.task_info["phase"] = "recovery_reset"

    def _restore_target_assignment_context(
        self,
        request: MomanipTargetAssignmentRequest,
    ) -> None:
        """Restore logical task state and swap target/distractor roles only."""

        context = request.task_context
        computed_center_offset = deepcopy(self._target_center_offset_local)
        for name, value in context.get("attrs", {}).items():
            if name in {
                "_target_prim_path",
                "_target_center_offset_local",
                "_clutter_object_placements",
                "_clutter_settled_reference",
                "_episode_layout",
            }:
                continue
            if name == "_active_platform_spec" and value is not None:
                setattr(
                    self,
                    name,
                    self._platform_spec_by_prim.get(
                        str(value.prim_path), value
                    ),
                )
                continue
            elif name == "_context_platform_specs":
                setattr(
                    self,
                    name,
                    [
                        self._platform_spec_by_prim.get(
                            str(item.prim_path), item
                        )
                        for item in value
                    ],
                )
                continue
            setattr(self, name, deepcopy(value))

        fresh_status = dict(self.task_info)
        self.task_info.clear()
        self.task_info.update(deepcopy(context.get("task_info", {})))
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

        original_target_prim = str(
            context.get("attrs", {}).get(
                "_target_prim_path",
                self.task_info.get("target_prim_path", ""),
            )
        )
        new_target_prim = str(request.target_prim_path)
        original_placements = deepcopy(
            context.get("attrs", {}).get("_clutter_object_placements", [])
        )
        new_target_placement = next(
            (
                item
                for item in original_placements
                if item.spec.prim_path == new_target_prim
            ),
            None,
        )
        if new_target_placement is None:
            raise RuntimeError(
                "Counterfactual target is absent from the captured clutter "
                f"layout: {new_target_prim}"
            )

        original_target_spec = self._spec_by_prim[original_target_prim]
        original_target_position = tuple(
            float(value) for value in self.task_info.get("target_pos", [])
        )
        original_target_quaternion = tuple(
            float(value)
            for value in self.task_info.get("target_quat_xyzw", [])
        )
        if len(original_target_position) != 3 or len(
            original_target_quaternion
        ) != 4:
            raise RuntimeError("Captured target pose is incomplete")
        if self._active_platform_obb is None:
            raise RuntimeError("Captured active platform OBB is unavailable")
        original_radius = object_footprint_offsets(
            original_target_spec,
            original_target_quaternion,
            self._active_platform_obb[1],
        )[2]
        old_target_as_distractor = ClutterObjectPlacement(
            spec=original_target_spec,
            support_platform_prim_path=(
                new_target_placement.support_platform_prim_path
            ),
            role=_ROLE_TARGET_DISTRACTOR,
            position=original_target_position,
            quaternion_xyzw=original_target_quaternion,
            footprint_radius=float(original_radius),
        )
        self._clutter_object_placements = [
            old_target_as_distractor
            if item.spec.prim_path == new_target_prim
            else item
            for item in original_placements
        ]
        self._clutter_settled_reference = {}
        self._episode_layout = {}
        self._target_prim_path = new_target_prim
        self._target_center_offset_local = computed_center_offset
        self._distractor_prim_path = None
        self._distractor_initial_quat = None
        self._restore_target_access_side(new_target_prim)
        candidate_nav_routes = self.task_info.get("target_candidate_nav_routes")
        candidate_nav_route = (
            candidate_nav_routes.get(new_target_prim)
            if isinstance(candidate_nav_routes, dict)
            else None
        )
        validated_goal_xy = (
            deepcopy(candidate_nav_route.get("goal_xy"))
            if isinstance(candidate_nav_route, dict)
            else None
        )
        validated_path_xy = (
            deepcopy(candidate_nav_route.get("path_xy"))
            if isinstance(candidate_nav_route, dict)
            else None
        )
        self._validated_nav_goal_xy = validated_goal_xy
        self._validated_nav_path_xy = validated_path_xy
        self.task_info.update(
            {
                "target_prim_path": new_target_prim,
                "target_pos": list(new_target_placement.position),
                "target_quat_xyzw": list(
                    new_target_placement.quaternion_xyzw
                ),
                "target_grasp_quat_xyzw": None,
                "target_ready": False,
                "phase": "target_assignment_reset",
                "initial_nav_goal_xy": validated_goal_xy,
                "initial_nav_path_xy": validated_path_xy,
                "initial_nav_path_num_waypoints": (
                    len(validated_path_xy)
                    if validated_path_xy is not None
                    else None
                ),
                "initial_nav_path_valid": validated_path_xy is not None,
                "initial_nav_path_validation_failed": False,
                "initial_nav_path_validation_failure_reason": None,
                "target_assignment_nav_route_reused": (
                    validated_path_xy is not None
                ),
                "target_assignment_first_accepted": bool(
                    request.first_assignment_accepted
                ),
            }
        )
        for key in list(self.task_info):
            if (
                key in self._RECOVERY_GRASP_RUNTIME_KEYS
                or key.startswith("grasp_library_")
                or key.startswith("grasp_accessible_")
                or key.startswith("grasp_top_down_")
                or key.startswith("selected_grasp_")
                or key.startswith("base_nav_")
            ):
                self.task_info.pop(key, None)
        robot_xy = np.asarray(
            self.task_info.get("robot_spawn_xy", [0.0, 0.0]), dtype=float
        )
        self.task_info["robot_initial_distance_to_target"] = float(
            np.linalg.norm(
                np.asarray(new_target_placement.position, dtype=float)[:2]
                - robot_xy[:2]
            )
        )
        self._refresh_episode_annotations()
        self._install_target_assignment_metadata(
            assignment_index=int(request.assignment_index),
            candidate_prim_paths=list(
                context.get("task_info", {}).get(
                    "target_candidate_prim_paths", []
                )
            ),
            group_id=str(
                context.get("task_info", {}).get(
                    "target_assignment_group_id", ""
                )
            ),
            paired_target_episode_id=context.get("source_episode_id"),
        )
        self._current_target_assignment_request = request
        self._pending_target_assignment_request = None
        self.task_info["base_nav_grippers_closed_at_reset"] = True
        self._append_episode_init_metric()

    def _before_bind_surfaces(self, env: Any, simulator: Any) -> None:
        """Enable every selected platform before binding its support surface."""

        stage_start = time.monotonic()
        self._episode_active_candidate_prims.clear()
        self._configure_candidate_pool(env)
        first_pool_s = time.monotonic() - stage_start
        activate_start = time.monotonic()
        self._activate_episode_platform(simulator)
        activate_s = time.monotonic() - activate_start
        episode_platforms = [
            *(
                [self._active_platform_spec]
                if self._active_platform_spec is not None
                else []
            ),
            *self._context_platform_specs,
        ]
        self._episode_active_candidate_prims.update(
            str(spec.prim_path)
            for spec in episode_platforms
            if not bool(spec.scene_existing)
        )
        second_pool_start = time.monotonic()
        self._configure_candidate_pool(env)
        self.task_info["clutter_reset_stage_timing_s"] = {
            "candidate_pool_initial": float(first_pool_s),
            "activate_platforms": float(activate_s),
            "candidate_pool_platforms": float(
                time.monotonic() - second_pool_start
            ),
        }

    def _before_apply_randomized_poses(
        self,
        env: Any,
        simulator: Any,
        *,
        distractor_prim_path: str | None,
    ) -> None:
        """Restore MuJoCo physics for the target and all v0.6 clutter."""

        del distractor_prim_path
        self._episode_active_candidate_prims.add(str(self._target_prim_path))
        self._episode_active_candidate_prims.update(
            str(placement.spec.prim_path)
            for placement in self._clutter_object_placements
        )
        stage_start = time.monotonic()
        self._configure_candidate_pool(env)
        self.task_info.setdefault("clutter_reset_stage_timing_s", {})[
            "candidate_pool_objects"
        ] = float(time.monotonic() - stage_start)

    def _activate_episode_platform(self, simulator: Any) -> None:
        if self.multi_target_assignment_enabled and self.config.multi_target_count_schedule:
            schedule = self.config.multi_target_count_schedule
            if any(not isinstance(n, int) or not 2 <= n <= 6 for n in schedule):
                raise ValueError("multi_target_count_schedule requires counts in 2..6")
            if getattr(self, "_requested_layout_target_count", None) is None:
                if not hasattr(self, "_count_schedule_index"):
                    self._count_schedule_index = int(self._rng.integers(len(schedule)))
                self._requested_layout_target_count = int(schedule[self._count_schedule_index % len(schedule)])
                self._scheduled_layout_target_count = self._requested_layout_target_count
                self._count_slot_reset_attempts = 0
                self._layout_count_adjustment_reason = None
            elif (getattr(self, "_count_slot_reset_attempts", 0) >= self.config.multi_target_count_room_retries
                  and self._requested_layout_target_count > 4):
                self._requested_layout_target_count -= 1
                self._count_slot_reset_attempts = 0
                self._layout_count_adjustment_reason = "bounded_room_layout_search"
            self._count_slot_reset_attempts = getattr(self, "_count_slot_reset_attempts", 0) + 1
        super()._activate_episode_platform(simulator)
        active = self._active_platform_spec
        if active is None:
            return
        try:
            active_pose = simulator.get_object(active.prim_path).get_world_pose()
            self._target_platform_pose_7d = [
                *[float(value) for value in active_pose[0]],
                *[float(value) for value in active_pose[1]],
            ]
        except Exception:
            self._target_platform_pose_7d = None

        candidates = [
            spec
            for spec in self._platform_specs
            if spec.prim_path != active.prim_path
            and self._platform_clutter_rejection_reason(
                spec,
                required_object_count=int(
                    self.config.context_objects_per_platform_min
                ),
            )
            is None
            and self._platform_can_host_object_count(
                spec,
                count=int(self.config.context_objects_per_platform_min),
                clearance=float(self.config.clutter_object_clearance),
            )
        ]
        minimum = int(self.config.context_platforms_min)
        object_capacity = self._context_platform_object_capacity()
        maximum = min(
            int(self.config.context_platforms_max),
            len(candidates),
            object_capacity,
        )
        self.task_info["context_platform_sampling_limits"] = {
            "configured_min": minimum,
            "configured_max": int(self.config.context_platforms_max),
            "eligible_platform_count": len(candidates),
            "object_pool_capacity": object_capacity,
            "effective_max": maximum,
        }
        if maximum < minimum:
            raise RuntimeError(
                "pick_v0.6 cannot satisfy context_platforms_min="
                f"{minimum}: eligible_platforms={len(candidates)}, "
                f"object_pool_capacity={object_capacity}"
            )
        count = self._sample_count(minimum, maximum)
        if count <= 0:
            self._refresh_episode_platform_obstacles(simulator)
            return

        selected_indices = self._rng.choice(len(candidates), size=count, replace=False)
        selected = [candidates[int(index)] for index in np.atleast_1d(selected_indices)]
        occupied_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if self._active_platform_obb is not None:
            occupied_obbs.append(self._active_platform_obb)

        for spec in selected:
            if spec.scene_existing:
                try:
                    position, quaternion = simulator.get_object(
                        spec.prim_path
                    ).get_world_pose()
                    pose = [
                        *[float(value) for value in position],
                        *[float(value) for value in quaternion],
                    ]
                except Exception as exc:
                    raise RuntimeError(
                        f"Unable to query context platform {spec.prim_path}"
                    ) from exc
            else:
                pose = self._sample_context_platform_pose(spec, occupied_obbs)
                simulator.get_object(spec.prim_path).set_world_pose(pose)
            obb = self._platform_obb_from_pose(spec, np.asarray(pose, dtype=float))
            if obb is not None:
                occupied_obbs.append(obb)
            self._context_platform_specs.append(spec)
            self._context_platform_placements.append(
                ClutterPlatformPlacement(
                    prim_path=spec.prim_path,
                    role="context",
                    pose_7d=tuple(float(value) for value in pose),
                )
            )

        simulator.forward()
        # Query the post-forward poses and bind each support surface independently.
        refreshed: list[ClutterPlatformPlacement] = []
        for spec in self._context_platform_specs:
            position, quaternion = simulator.get_object(spec.prim_path).get_world_pose()
            refreshed.append(
                ClutterPlatformPlacement(
                    prim_path=spec.prim_path,
                    role="context",
                    pose_7d=tuple(
                        [float(value) for value in position]
                        + [float(value) for value in quaternion]
                    ),
                )
            )
            sampler = FurnitureSurfaceSampler([spec.to_surface()])
            sampler.bind_simulator(simulator)
            self._context_surface_samplers[spec.prim_path] = sampler
        self._context_platform_placements = refreshed
        self._refresh_episode_platform_obstacles(simulator)

    def _context_platform_object_capacity(self) -> int:
        """Maximum context platforms whose minimum clutter can be populated."""

        minimum_per_platform = int(self.config.context_objects_per_platform_min)
        if minimum_per_platform <= 0:
            return int(self.config.context_platforms_max)
        objects_after_required_target_layout = (
            len(self._object_specs)
            - 1
            - int(self.config.target_platform_distractors_min)
        )
        return max(0, objects_after_required_target_layout // minimum_per_platform)

    def _sample_context_platform_pose(
        self,
        spec: MomanipPlatformSpec,
        occupied_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> list[float]:
        radius = float(self.config.platform_spawn_footprint_radius)
        if spec.dimensions is not None:
            radius = max(
                radius,
                0.5 * float(np.hypot(spec.dimensions[0], spec.dimensions[1]))
                + 0.15,
            )
        attempts = max(1, int(self.config.clutter_platform_placement_retries))
        for _ in range(attempts):
            pose = np.asarray(
                self._navmesh_sampler.sample_pose(
                    self._rng,
                    footprint_radius=radius,
                ),
                dtype=float,
            )
            pose[2] = float(self.config.platform_spawn_z)
            if not self._platform_pose_scene_collision_free(spec, pose):
                continue
            obb = self._platform_obb_from_pose(spec, pose)
            if obb is None:
                continue
            if any(
                not obbs_separated(
                    obb,
                    other,
                    clearance=float(self.config.clutter_platform_clearance),
                )
                for other in occupied_obbs
            ):
                continue
            return pose.tolist()
        raise RuntimeError(f"Unable to place context platform {spec.platform_id}")

    def _refresh_episode_platform_obstacles(self, simulator: Any) -> None:
        obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        all_specs = [
            *([self._active_platform_spec] if self._active_platform_spec else []),
            *self._context_platform_specs,
        ]
        failures: list[dict[str, str]] = []
        padding = float(self.config.platform_nav_obstacle_padding)
        for spec in all_specs:
            if spec is None:
                continue
            obb = self._platform_obb_from_spec(simulator, spec)
            if obb is None:
                dimensions = getattr(spec, "dimensions", None)
                reason = "pose_or_orientation_unavailable"
                if dimensions is None:
                    reason = "missing_dimensions"
                else:
                    dimensions_array = np.asarray(dimensions, dtype=float)
                    if (
                        dimensions_array.shape != (3,)
                        or np.any(dimensions_array[:2] <= 1e-6)
                    ):
                        reason = "invalid_dimensions"
                failures.append(
                    {
                        "prim_path": str(getattr(spec, "prim_path", "")),
                        "platform_id": str(getattr(spec, "platform_id", "")),
                        "reason": reason,
                    }
                )
                continue
            obbs.append((obb[0], obb[1], obb[2] + padding))
        self.task_info["episode_platform_nav_obstacle_expected_count"] = len(
            all_specs
        )
        self.task_info["episode_platform_nav_obstacle_failures"] = failures
        self.task_info["episode_platform_nav_obstacle_build_failed"] = bool(failures)
        if failures:
            failed_prims = [
                failure["prim_path"] or f"<{failure['platform_id']}>"
                for failure in failures
            ]
            raise RuntimeError(
                "pick_v0.6 platform nav obstacle unavailable for "
                + ", ".join(failed_prims)
            )
        self._navmesh_sampler.set_obstacle_obbs(obbs)
        self.task_info["episode_platform_nav_obstacle_count"] = len(obbs)

    def _sample_count(self, minimum: int, maximum: int) -> int:
        if maximum <= minimum:
            return int(minimum)
        return int(self._rng.integers(int(minimum), int(maximum) + 1))

    @staticmethod
    def _object_planar_radius(spec: MomanipObjectSpec) -> float:
        if spec.dimensions is None:
            return 0.06
        dimensions = np.asarray(spec.dimensions, dtype=float)
        if dimensions.shape != (3,) or np.any(dimensions[:2] <= 1e-6):
            return 0.06
        return max(0.01, 0.5 * float(np.linalg.norm(dimensions[:2])))

    def _platform_usable_half_extents(
        self,
        spec: MomanipPlatformSpec,
    ) -> np.ndarray | None:
        if spec.surface_local_half_extents_xy is not None:
            half_extents = np.asarray(
                spec.surface_local_half_extents_xy,
                dtype=float,
            )
        elif spec.dimensions is not None:
            half_extents = 0.5 * np.asarray(spec.dimensions[:2], dtype=float)
        else:
            return None
        if half_extents.shape != (2,) or np.any(half_extents <= 1e-6):
            return None
        usable = half_extents - self._clutter_surface_margin(
            spec,
            support_half_extents=half_extents,
        )
        if np.any(usable <= 1e-6):
            return None
        return usable

    def _clutter_surface_margin(
        self,
        spec: MomanipPlatformSpec,
        *,
        support_half_extents: np.ndarray | None = None,
    ) -> float:
        """Keep the v0.5 margin unless it erases a small clutter support.

        Some validated v0.5 bedside tables intentionally use a large center
        sampling margin.  Applying that fixed margin to both objects can leave
        a support strip narrower than the smallest asset even though the real
        tabletop can safely hold two objects.  Retain the baseline margin on
        ordinary tables and cap it only enough to leave one smallest-footprint
        object plus the normal clutter clearance on the short axis.
        """

        baseline = self._platform_surface_margin(spec)
        if int(self.config.target_platform_distractors_min) <= 0:
            return baseline
        half = support_half_extents
        if half is None:
            if spec.surface_local_half_extents_xy is not None:
                half = np.asarray(spec.surface_local_half_extents_xy, dtype=float)
            elif spec.dimensions is not None:
                half = 0.5 * np.asarray(spec.dimensions[:2], dtype=float)
        if half is None or np.asarray(half).shape != (2,):
            return baseline
        object_specs = getattr(self, "_object_specs", self.config.object_specs)
        radii = [self._object_planar_radius(item) for item in object_specs]
        if not radii:
            return baseline
        required_usable_half = min(radii) + float(
            self.config.clutter_object_clearance
        )
        adaptive_cap = max(
            0.0,
            float(np.min(np.asarray(half, dtype=float))) - required_usable_half,
        )
        return min(float(baseline), adaptive_cap)

    def _effective_target_pair_constraints(
        self,
        half_extents: np.ndarray,
        first_radius: float,
        second_radius: float,
    ) -> tuple[float, float, float] | None:
        """Return geometry-clamped (clearance, min distance, max distance)."""

        half = np.asarray(half_extents, dtype=float)
        first = max(0.0, float(first_radius))
        second = max(0.0, float(second_radius))
        if half.shape != (2,) or first > float(np.min(half)) or second > float(
            np.min(half)
        ):
            return None
        available = float(np.max(np.maximum(2.0 * half - first - second, 0.0)))
        radius_sum = first + second
        minimum_clearance = float(self.config.clutter_object_clearance)
        available_clearance = available - radius_sum
        if available_clearance + 1e-9 < minimum_clearance:
            return None
        preferred_clearance = float(self.config.clutter_target_clearance)
        clearance = (
            preferred_clearance
            if preferred_clearance <= available_clearance
            else max(minimum_clearance, 0.5 * available_clearance)
        )
        preferred_minimum = float(
            self.config.clutter_target_pair_min_separation
        )
        geometry_minimum = (
            preferred_minimum
            if preferred_minimum <= available
            else 0.80 * available
        )
        minimum_distance = max(radius_sum + clearance, geometry_minimum)
        configured_maximum = float(self.config.clutter_target_pair_max_separation)
        maximum_distance = (
            min(configured_maximum, available)
            if configured_maximum > 0.0
            else available
        )
        if minimum_distance > maximum_distance + 1e-9:
            return None
        if self.config.multi_target_support_contour_enabled and self.multi_target_assignment_enabled:
            # Targets on opposite arcs have independently validated stands/routes.
            # The old rectangle's single-row span is not their distance limit.
            maximum_distance = 0.0
        return clearance, minimum_distance, maximum_distance

    def _minimum_target_pair_constraints(
        self,
        platform_spec: MomanipPlatformSpec,
    ) -> tuple[float, float, float] | None:
        half_extents = self._platform_usable_half_extents(platform_spec)
        if half_extents is None:
            return None
        minimum_radius_by_group: dict[str, float] = {}
        object_specs = getattr(self, "_object_specs", self.config.object_specs)
        for object_spec in object_specs:
            group = object_spec.instruction_taxonomy.confusion_group
            radius = self._object_planar_radius(object_spec)
            minimum_radius_by_group[group] = min(
                radius,
                minimum_radius_by_group.get(group, float("inf")),
            )
        radii = list(minimum_radius_by_group.values())
        candidates = [
            constraints
            for index, first in enumerate(radii)
            for second in radii[index + 1 :]
            if (
                constraints := self._effective_target_pair_constraints(
                    half_extents,
                    first,
                    second,
                )
            )
            is not None
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda item: (item[1], -item[2], item[0]))

    @staticmethod
    def _two_circles_can_fit_on_platform(
        half_extents: np.ndarray,
        first_radius: float,
        second_radius: float,
        *,
        clearance: float,
        minimum_center_distance: float = 0.0,
        maximum_center_distance: float = 0.0,
        require_single_axis_clearance: bool = False,
    ) -> bool:
        first = max(0.0, float(first_radius))
        second = max(0.0, float(second_radius))
        half = np.asarray(half_extents, dtype=float)
        if first > float(np.min(half)) or second > float(np.min(half)):
            return False
        max_axis_separation = np.maximum(
            2.0 * half - first - second,
            0.0,
        )
        max_center_distance = float(
            np.max(max_axis_separation)
            if require_single_axis_clearance
            else np.linalg.norm(max_axis_separation)
        )
        required_distance = max(
            first + second + max(0.0, float(clearance)),
            max(0.0, float(minimum_center_distance)),
        )
        allowed_maximum = float(maximum_center_distance)
        if allowed_maximum > 0.0 and required_distance > allowed_maximum + 1e-9:
            return False
        return max_center_distance + 1e-9 >= required_distance

    def _eligibility_support_contour(self, platform_spec):
        """Support for size screening before a placement frame is selected."""
        return self._placement_support_contour(platform_spec)

    def _eligible_target_indices_for_platform(
        self,
        platform_spec: MomanipPlatformSpec,
    ) -> list[int]:
        if int(self.config.target_platform_distractors_min) <= 0:
            # Explicit no-clutter validation should retain the legacy target and
            # platform pools; the inherited exact footprint adjustment remains
            # authoritative for single-object placement.
            return list(range(len(self._object_specs)))
        half_extents = self._platform_usable_half_extents(platform_spec)
        if half_extents is None:
            return []
        primary_support_width = primary_support_area = float("inf")
        if self.config.multi_target_support_contour_enabled:
            # This is only a necessary size prefilter. Height and pose are
            # checked against the actual object when placing each candidate.
            safe = self._eligibility_support_contour(platform_spec).buffer(
                -max(0.0, float(self.config.furniture_surface_margin))
            )
            if safe.is_empty:
                return []
            primary_support_width = float(np.min(
                np.asarray(safe.bounds[2:]) - np.asarray(safe.bounds[:2])
            ))
            primary_support_area = float(safe.area)
        minimum_distractors = int(self.config.target_platform_distractors_min)
        radii = [self._object_planar_radius(spec) for spec in self._object_specs]
        minimum_radius_by_group: dict[str, float] = {}
        for spec, radius in zip(self._object_specs, radii, strict=True):
            group = spec.instruction_taxonomy.confusion_group
            minimum_radius_by_group[group] = min(
                radius,
                minimum_radius_by_group.get(group, float("inf")),
            )
        eligible: list[int] = []
        for target_index, target_radius in enumerate(radii):
            if target_radius > float(np.min(half_extents)):
                continue
            dimensions = self._object_specs[target_index].dimensions
            if dimensions is not None:
                planar = np.asarray(dimensions, dtype=float)[:2]
                # The adaptive clutter margin does not replace the primary
                # target's margin. These are necessary conditions at ANY yaw:
                # a rotated box is never narrower than its shorter side and
                # cannot occupy less than its unrotated footprint area.
                # Exact contour, orientation and access checks still follow.
                if (float(np.min(planar)) > primary_support_width + 1e-9
                        or float(np.prod(planar)) > primary_support_area + 1e-9):
                    continue
            target_group = self._object_specs[
                target_index
            ].instruction_taxonomy.confusion_group
            fitting_groups = {
                other_group
                for other_group, other_radius in minimum_radius_by_group.items()
                if other_group != target_group
                and self._effective_target_pair_constraints(
                    half_extents,
                    target_radius,
                    other_radius,
                )
                is not None
            }
            if len(fitting_groups) >= minimum_distractors:
                eligible.append(target_index)
        return eligible

    def _object_support_contour(self, platform_spec, object_spec, quaternion, surface_z):
        from .platform_support_contour import support_contour

        dimensions = object_spec.dimensions
        clearance_height = .5
        if dimensions is not None:
            dims = np.asarray(dimensions, dtype=float)
            if dims.shape == (3,) and np.all(np.isfinite(dims)) and np.all(dims > 0):
                rotation = quat_to_matrix(np.asarray(quaternion, dtype=float))
                clearance_height = float(np.abs(rotation[2]) @ dims)
                clearance_height += self._object_furniture_spawn_clearance(object_spec)
                if platform_spec.object_spawn_surface_z is not None:
                    clearance_height += max(
                        0.0, float(platform_spec.object_spawn_surface_z) - float(surface_z)
                    )
        return support_contour(platform_spec, clearance_height=clearance_height)

    def _sample_active_platform_open_pose(self, spec):
        self._spatial_start_witnesses = []
        if not self.config.spatial_platform_sampling_enabled:
            return super()._sample_active_platform_open_pose(spec)
        from .spatial_platform_sampling import SpatialPlatformRegions, start_witnesses
        from .base_pick_task import _yaw_to_quat_xyzw

        radius = float(self.config.platform_spawn_footprint_radius)
        if spec.dimensions is not None:
            radius = max(radius, .5 * float(np.hypot(*spec.dimensions[:2])) + .15)
        nav = self._navmesh_sampler
        static_aabbs = nav._static_obstacle_aabbs_xy
        static_obbs = nav._static_obstacle_obbs_xy
        signature = tuple(tuple(np.asarray(part).ravel()) for obstacle in [*static_aabbs, *static_obbs] for part in obstacle)
        key = (str(nav.navmesh_path), self.config.spatial_platform_cell_size, radius,
               float(nav._obstacle_clearance), signature)
        pools = getattr(self, "_spatial_region_pools", {})
        if key not in pools:
            try:
                pools[key] = SpatialPlatformRegions.for_footprint(
                    nav._triangles_xy, radius, self.config.spatial_platform_cell_size,
                    obstacle_aabbs=static_aabbs, obstacle_obbs=static_obbs,
                    clearance=nav._obstacle_clearance)
            except ValueError as exc:
                self.task_info["spatial_platform_sampling"] = {
                    "reason": "no_footprint_region", "radius": radius}
                raise RuntimeError("spatial_platform_no_footprint_region") from exc
            self._spatial_region_pools = pools
        regions = pools[key]
        offsets = self._navmesh_sampler._build_circular_footprint_offsets_xy(
            radius, self._navmesh_sampler.footprint_n_samples)
        deadline = time.monotonic() + float(self.config.spatial_platform_sampling_timeout_s)
        diagnostics = {"cell_size": regions.cell_size, "region_count": len(regions.cells),
                       "proposals": [], "accepted_cell": None, "witness_count": 0}
        self.task_info["spatial_platform_sampling"] = diagnostics
        for _ in range(64):
            if time.monotonic() >= deadline:
                break
            xy, cell = regions.sample(self._rng)
            row = {"cell": list(cell), "xy": xy.tolist(), "reason": "platform_footprint"}
            diagnostics["proposals"].append(row)
            if not self._navmesh_sampler._is_position_valid(xy, offsets):
                continue
            for _ in range(3):
                if time.monotonic() >= deadline:
                    break
                yaw = float(self._rng.uniform(-np.pi, np.pi))
                pose = np.r_[xy, self.config.platform_spawn_z, _yaw_to_quat_xyzw(yaw)]
                row["reason"] = "platform_collision_or_approach"
                if not (self._platform_pose_scene_collision_free(spec, pose)
                        and self._platform_open_pose_has_operational_clearance(spec, pose)):
                    continue
                witnesses = start_witnesses(self, spec, pose)
                row["reason"] = "no_robot_start"
                if not witnesses:
                    continue
                self._spatial_start_witnesses = witnesses
                self._active_platform_spawn_mode = "open_random"
                self._active_platform_access_dir_xy = None
                self._active_platform_access_axis = None
                self._active_platform_access_sign = 1.0
                row["reason"] = "accepted"
                diagnostics.update(accepted_cell=list(cell), pose_7d=pose.tolist(),
                                   witness_count=len(witnesses))
                return pose.tolist()
        raise RuntimeError("spatial_platform_sampling_exhausted")

    def _sample_v0_6_primary_target_once(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        """Run one inherited v0.5 robot/target placement sample.

        Production keeps the inherited full reset-time route check.  The
        bounded wall/stand searches prevent it from hanging for minutes, and
        the validated goal is handed to the rollout planner for reuse.  The
        switch remains useful for diagnostic timing comparisons only.
        """

        validate_initial_nav_path = bool(
            self.config.validate_initial_nav_path
        )
        run_full_validation = bool(
            self.config.clutter_reset_full_nav_path_validation
        )
        self.task_info["clutter_reset_nav_validation"] = {
            "full_path_validation": bool(
                validate_initial_nav_path and run_full_validation
            ),
            "visibility_validation": bool(
                self.config.no_far_spawn_require_platform_visibility
            ),
            "route_authority": "rollout_planner",
        }
        if not validate_initial_nav_path or run_full_validation:
            # For open platforms the inherited sampler normally performs a
            # local stand-reachability sweep and then the full route validator
            # performs the same stand sweep again under one shared deadline.
            # In clutter production the full validator is authoritative (it
            # checks local workspace, closed-footprint nav and rectangular
            # projection), so skip only the redundant inner open-platform
            # sweep and leave the complete v0.5 route check enabled.
            original_open_gate = bool(
                self.config.platform_open_spawn_target_reachability_validation
            )
            if validate_initial_nav_path and run_full_validation:
                self.config.platform_open_spawn_target_reachability_validation = (
                    False
                )
            try:
                sample = self._sample_robot_and_target_with_nav_path()
            finally:
                self.config.platform_open_spawn_target_reachability_validation = (
                    original_open_gate
                )
            self.task_info["clutter_reset_nav_validation"][
                "redundant_open_stand_gate_skipped"
            ] = bool(validate_initial_nav_path and run_full_validation)
        else:
            self.config.validate_initial_nav_path = False
            try:
                sample = self._sample_robot_and_target_with_nav_path()
            finally:
                self.config.validate_initial_nav_path = validate_initial_nav_path

        return sample

    def _primary_contour_candidate_start(self, support, pose, yaw, *, placement_mode, deadline):
        """Validate a repaired primary placement against its common start."""
        if self._target_candidate_support_reachable(
            support, robot_xy=pose[:2], placement_mode=placement_mode, deadline=deadline,
        ):
            return pose, yaw
        return None

    def _sample_preplaced_target_group(self, candidates, *, max_attempts=1, deadline=None):
        """Resample a common start for fixed poses; preserve ordinary v0.6 defaults."""
        attempts = []
        last_error = RuntimeError('preplaced_target_group_access_failed')
        for attempt in range(max_attempts):
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                sample = self._sample_preplaced_target_group_once(candidates, deadline=deadline)
            except RuntimeError as exc:
                if str(exc) not in {'preplaced_target_group_access_failed', 'primary_target_route_validation_failed'}:
                    raise
                last_error = exc
                attempts.append(dict(attempt=attempt + 1, reason=str(exc),
                    candidates=deepcopy(self.task_info.get('target_candidate_placement_validation', [])),
                    last_access_route=deepcopy(self.task_info.get('no_far_spawn_wall_route_last'))))
                continue
            attempts.append(dict(attempt=attempt + 1, reason=None))
            self.task_info['preplaced_group_start_sampling'] = dict(attempts=attempts)
            return sample
        self.task_info['preplaced_group_start_sampling'] = dict(
            attempts=attempts, budget_exhausted=deadline is not None and time.monotonic() >= deadline)
        raise last_error

    def _sample_preplaced_target_group_once(self, candidates, *, deadline=None):
        """Apply the shared start/stand/route gates to geometry-supplied poses.

        A provider may constrain placement to a fixed, irregular support. It
        supplies poses only; the same primary sampler and per-target access
        gates still decide whether to admit that layout into collection.
        """
        self._validated_nav_goal_xy = self._validated_nav_path_xy = None
        self.task_info['target_candidate_placement_validation'] = []
        self.task_info['target_candidate_nav_routes'] = {}
        sample = self._sample_v0_6_primary_target_once()
        pose, _yaw, position, mode = sample
        primary, *others = candidates
        if (str(mode) != str(primary['placement_mode'])
                or not np.allclose(position, primary['support_position'], atol=1e-7, rtol=0)):
            raise RuntimeError('preplaced_primary_geometry_changed')
        if (self.config.validate_initial_nav_path
                and self.config.clutter_reset_full_nav_path_validation
                and self._validated_nav_path_xy is None):
            raise RuntimeError('primary_target_route_validation_failed')
        rows = self.task_info['target_candidate_placement_validation']
        routes = self.task_info['target_candidate_nav_routes']
        primary_source = 'shared_primary_target_sampler'
        if self._validated_nav_path_xy is None:
            # A geometry-supplied pair can bypass the ordinary primary access
            # sampler. Disabling the full reset route check must not silently
            # certify that primary while only checking the other objects.
            self._last_target_candidate_nav_route = None
            reachable = self._target_candidate_support_reachable(
                primary['support_position'], robot_xy=pose[:2],
                placement_mode=primary['placement_mode'],
                deadline=min(deadline if deadline is not None else float('inf'),
                             time.monotonic() + max(0., self.config.clutter_reset_target_pair_timeout_s)))
            primary_source = 'shared_primary_target_access_gate'
            if not reachable:
                rows.append(dict(primary, stand_reachable=False, source=primary_source))
                raise RuntimeError('primary_target_route_validation_failed')
            route = self._last_target_candidate_nav_route
            if route is not None:
                self._validated_nav_goal_xy = deepcopy(route.get('goal_xy'))
                self._validated_nav_path_xy = deepcopy(route.get('path_xy'))
        rows.append(dict(primary, stand_reachable=True, source=primary_source))
        if self._validated_nav_path_xy is not None:
            routes[str(primary['prim_path'])] = dict(
                goal_xy=deepcopy(self._validated_nav_goal_xy),
                path_xy=deepcopy(self._validated_nav_path_xy),
                source='v0.5_closed_footprint_route_validation')
        for candidate in others:
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError('preplaced_target_group_access_failed')
            reachable = self._target_candidate_support_reachable(
                candidate['support_position'], robot_xy=pose[:2],
                placement_mode=candidate['placement_mode'],
                deadline=min(deadline if deadline is not None else float('inf'),
                             time.monotonic() + max(0., self.config.clutter_reset_target_pair_timeout_s)))
            rows.append(dict(candidate, stand_reachable=bool(reachable),
                             source='shared_target_candidate_access_gate'))
            if reachable and self._last_target_candidate_nav_route is not None:
                routes[str(candidate['prim_path'])] = deepcopy(self._last_target_candidate_nav_route)
            if not reachable and not self.config.optional_target_access_enabled:
                raise RuntimeError('preplaced_target_group_access_failed')
        minimum = min(2, len(candidates)) if self.multi_target_assignment_enabled else len(candidates)
        if sum(row['stand_reachable'] for row in rows) < minimum:
            raise RuntimeError('preplaced_target_group_access_failed')
        return sample

    def _robot_spawn_context_platform_clearance(
        self,
        spawn_xy: Sequence[float],
    ) -> tuple[bool, float, str | None]:
        """Check point-to-OBB clearance from the shared robot start.

        Context platforms are added to the chassis nav obstacles, but the
        initial reset/stow arm extends beyond that footprint.  Rejecting the
        scene sample here prevents an otherwise unavoidable frame-zero arm
        collision without changing any inherited navigation or arm margin.
        """

        required = max(
            0.0,
            float(self.config.clutter_robot_context_platform_clearance),
        )
        robot_xy = np.asarray(spawn_xy, dtype=float).reshape(-1)[:2]
        minimum = float("inf")
        closest_prim: str | None = None
        placements_by_prim = {
            placement.prim_path: placement
            for placement in getattr(self, "_context_platform_placements", ())
        }
        for spec in getattr(self, "_context_platform_specs", ()):
            placement = placements_by_prim.get(spec.prim_path)
            if placement is None:
                continue
            obb = self._platform_obb_from_pose(
                spec,
                np.asarray(placement.pose_7d, dtype=float),
            )
            if obb is None:
                # Collision geometry construction remains fail-closed later;
                # do not turn missing metadata into a permissive finite value.
                continue
            center, axes, half_extents = obb
            local = np.asarray(axes, dtype=float).T @ (
                robot_xy - np.asarray(center, dtype=float)
            )
            outside = np.maximum(
                np.abs(local) - np.asarray(half_extents, dtype=float),
                0.0,
            )
            distance = float(np.linalg.norm(outside))
            if distance < minimum:
                minimum = distance
                closest_prim = str(spec.prim_path)
        return bool(minimum + 1e-9 >= required), minimum, closest_prim

    def _sample_v0_6_primary_target(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        """Sample a v0.5 placement whose start also clears context furniture."""

        attempts = max(
            1,
            int(self.config.clutter_robot_context_platform_clearance_retries),
        )
        rejected: list[dict[str, Any]] = []
        sample: tuple[np.ndarray, float, list[float], str] | None = None
        for attempt_index in range(attempts):
            candidate = self._sample_v0_6_primary_target_once()
            if self._activate_clutter_open_edge_access_from_sample(candidate):
                candidate = self._bias_wall_target_support_toward_access(candidate)
            if self.config.initial_navigation_clearance_validation:
                from .spawn_clearance import repair_spawn
                candidate = repair_spawn(self, candidate, self._initial_navigation_clearance_query())
            clear, clearance, closest_prim = (
                self._robot_spawn_context_platform_clearance(candidate[0][:2])
            )
            if clear:
                sample = candidate
                self.task_info["clutter_robot_context_platform_clearance"] = {
                    "ok": True,
                    "attempts": attempt_index + 1,
                    "required_clearance": float(
                        self.config.clutter_robot_context_platform_clearance
                    ),
                    "minimum_clearance": (
                        None if not np.isfinite(clearance) else float(clearance)
                    ),
                    "closest_context_platform_prim": closest_prim,
                    "rejected_samples": rejected,
                }
                break
            rejected.append(
                {
                    "attempt": attempt_index + 1,
                    "clearance": float(clearance),
                    "closest_context_platform_prim": closest_prim,
                }
            )
        if sample is None:
            self.task_info["clutter_robot_context_platform_clearance"] = {
                "ok": False,
                "attempts": attempts,
                "required_clearance": float(
                    self.config.clutter_robot_context_platform_clearance
                ),
                "rejected_samples": rejected,
            }
            raise RuntimeError(
                "Unable to sample a shared A/B robot start that clears context "
                f"platforms after {attempts} attempts"
            )
        return sample

    def _initial_navigation_clearance_query(self):
        """Use the live scene's freemap geometry, never another episode's world."""
        from .spawn_clearance import nominal_joint_positions

        env = self._bound_env
        checker = self.agent._self_collision_checker({'env': env})
        simulator = env._require_simulator()
        model = simulator.model._model
        # env's execution monitor is created only AFTER task.reset. Use a
        # query-local checker during sampling; do not start physics callbacks.
        if checker is None or checker.model is not model:
            from .self_collision import SelfCollisionChecker
            from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile
            robot = simulator.get_robot(env.robot_prim_path)
            checker = SelfCollisionChecker(
                model, simulator.data._data,
                simulator.model.body_name2id(robot.root_body_name),
                joint_addresses=robot._joint_qpos_address,
                gripper_coupling=robot._gripper_module_joint_coupling,
                structural_body_aliases=get_momanip_galbot_asset_profile().structural_body_aliases)
        positions = nominal_joint_positions(self)
        names = self.agent.config.whole_joints
        frame = [positions[name] for name in names]
        margin = self.agent.config.base_nav_arm_platform_margin
        # This query takes the compiled robot's base_link pose. The task's
        # spawn Z describes the asset origin, which is a different frame.
        # Preserve the planar robot's actual height; do not move it vertically.
        checker.query_data.qpos[:] = checker._joint_frame_qpos(names, frame)
        checker._kinematics.forward(checker.query_data, source_data=checker.live_data)
        base_z = float(checker.query_data.xpos[checker.frame_body, 2])

        def query(xy, yaw):
            if simulator.model._model is not model:
                raise RuntimeError('initial_navigation_clearance:stale_world')
            ok, detail = self.agent._base_nav_start_envelope_admissible(self._navmesh_sampler, xy, yaw)
            if not ok:
                return False, dict(stage='navigation_envelope', detail=detail)
            result = checker.check_return_scene_frames(
                names, [frame], base_pose=([*xy, base_z], [0., 0., np.sin(yaw/2), np.cos(yaw/2)]),
                body_prefixes=('right_arm_', 'right_gripper', 'left_arm_', 'left_gripper'),
                clearance_margin=margin)
            return result['ok'], dict(stage='scene_arm_clearance', detail=result)
        return query

    def _activate_clutter_open_edge_access_from_sample(
        self,
        sample: tuple[np.ndarray, float, list[float], str],
    ) -> bool:
        """Give an open clutter platform the same explicit edge lane as a wall one.

        The inherited open-platform sampler only proves a coarse geometric
        stand.  With two targets, interior samples on both eligible tables
        repeatedly passed that gate but later had no projection-safe or
        arm-safe solution.
        Select the platform edge already facing the sampled robot, then let the
        normal v0.5 wall-access bias move both robot and target together.  This
        preserves their sampled relative stand while making A and B share one
        collision-safe manipulation lane.
        """

        active = getattr(self, "_active_platform_spec", None)
        if not (
            int(self.config.target_platform_distractors_min) > 0
            and active is not None
            and getattr(self, "_active_platform_access_dir_xy", None) is None
            and getattr(self, "_active_platform_obb", None) is not None
        ):
            return False

        spawn_pose_7d = np.asarray(sample[0], dtype=float)
        center_xy, axes, half_extents = self._active_platform_obb
        axes = np.asarray(axes, dtype=float)
        half_extents = np.asarray(half_extents, dtype=float)
        robot_local = axes.T @ (
            spawn_pose_7d[:2] - np.asarray(center_xy, dtype=float)
        )
        # The access axis consumes platform depth; the orthogonal axis is the
        # lane in which A and B must be separated.  Pick the shallower support
        # axis for access so the longer axis remains available for the pair.
        # Choosing solely by nearest robot edge made the 1.55 x 0.55 m table
        # use its long end, leaving less than the required 0.52 m pair span.
        lateral_capacity = np.asarray(
            [half_extents[1], half_extents[0]],
            dtype=float,
        )
        axis = int(np.argmax(lateral_capacity))
        support_obb = self._active_platform_support_obb_for_placement(
            str(active.prim_path)
        )
        if support_obb is not None:
            # Seats, writing tablets and inset tops can have a different long
            # axis from the furniture collision bounds. Packing uses this
            # calibrated support rectangle, so edge selection must use it too.
            # Keep the established axis when the support sides are equal.
            support_half = np.asarray(support_obb[2], dtype=float)
            lateral_capacity = support_half[::-1]
            other_axis = 1 - axis
            if lateral_capacity[other_axis] > lateral_capacity[axis] + 1e-6:
                axis = other_axis
        sign = 1.0 if float(robot_local[axis]) >= 0.0 else -1.0
        access_dir = sign * axes[:, axis]
        norm = float(np.linalg.norm(access_dir))
        if norm <= 1e-6:
            return False
        access_dir = access_dir / norm

        self._active_platform_access_axis = axis
        self._active_platform_access_sign = sign
        self._active_platform_access_dir_xy = access_dir
        self.task_info["clutter_open_platform_edge_access"] = {
            "axis": axis,
            "sign": sign,
            "access_dir_xy": [float(value) for value in access_dir],
            "robot_local_xy": [float(value) for value in robot_local],
            "lateral_half_extent": float(lateral_capacity[axis]),
            "capacity_geometry": (
                "support_rectangle" if support_obb is not None else "furniture_obb"
            ),
            "nominal_height": (
                float(active.dimensions[2])
                if active.dimensions is not None
                else None
            ),
            "selection": "max_pair_lane_then_robot_facing_side",
        }
        return True

    def _platform_wall_pose_sampling_timeout_s(self) -> float | None:
        if (
            int(self.config.target_platform_distractors_max) <= 0
            and int(self.config.context_platforms_max) <= 0
        ):
            return super()._platform_wall_pose_sampling_timeout_s()
        return float(self.config.clutter_reset_wall_pose_timeout_s)

    def _wall_target_access_range(self, half: float) -> tuple[float, float]:
        lower, upper = super()._wall_target_access_range(half)
        active = self._active_platform_spec
        nominal_height = (
            float(active.dimensions[2])
            if active is not None and active.dimensions is not None
            else None
        )
        if (
            int(self.config.target_platform_distractors_min) > 0
            and nominal_height is not None
            and nominal_height >= float(self.config.clutter_high_platform_height)
        ):
            lower = max(
                float(lower),
                max(0.0, float(half))
                * float(self.config.clutter_high_platform_wall_access_min_ratio),
            )
            lower = min(float(lower), float(upper))
            if isinstance(getattr(self, "task_info", None), dict):
                self.task_info["clutter_high_platform_wall_access_range"] = {
                    "nominal_height": nominal_height,
                    "minimum_ratio": float(
                        self.config.clutter_high_platform_wall_access_min_ratio
                    ),
                    "lower": float(lower),
                    "upper": float(upper),
                }
        return float(lower), float(upper)

    def _bias_wall_target_support_toward_access(
        self,
        sample: tuple[np.ndarray, float, list[float], str],
    ) -> tuple[np.ndarray, float, list[float], str]:
        """Preserve the inherited robot-target stand while moving high targets."""

        original_spawn, original_yaw, original_target, _placement = sample
        adjusted = super()._bias_wall_target_support_toward_access(sample)
        active = self._active_platform_spec
        nominal_height = (
            float(active.dimensions[2])
            if active is not None and active.dimensions is not None
            else None
        )
        synthetic_open_access = bool(
            isinstance(getattr(self, "task_info", None), dict)
            and "clutter_open_platform_edge_access" in self.task_info
        )
        if not (
            int(self.config.target_platform_distractors_min) > 0
            and (
                synthetic_open_access
                or (
                    nominal_height is not None
                    and nominal_height
                    >= float(self.config.clutter_high_platform_height)
                )
            )
        ):
            return adjusted

        spawn, _adjusted_yaw, target, placement = adjusted
        target_delta_xy = (
            np.asarray(target[:2], dtype=float)
            - np.asarray(original_target[:2], dtype=float)
        )
        shifted_spawn = np.asarray(spawn, dtype=float).copy()
        shifted_spawn[:2] += target_delta_xy
        # Moving target and base by the same vector preserves the original
        # v0.5-relative stand, including its already-sampled facing quaternion.
        shifted_spawn[3:7] = np.asarray(original_spawn, dtype=float)[3:7]
        if isinstance(getattr(self, "task_info", None), dict):
            self.task_info["clutter_high_platform_robot_access_shift"] = {
                "target_delta_xy": [
                    float(target_delta_xy[0]),
                    float(target_delta_xy[1]),
                ],
                "preserved_target_distance": float(
                    np.linalg.norm(
                        np.asarray(original_target[:2], dtype=float)
                        - np.asarray(original_spawn[:2], dtype=float)
                    )
                ),
            }
        return shifted_spawn, float(original_yaw), target, str(placement)

    def _platform_can_host_object_count(
        self,
        platform_spec: MomanipPlatformSpec,
        *,
        count: int,
        clearance: float,
    ) -> bool:
        required_count = max(0, int(count))
        if required_count <= 0:
            return True
        half_extents = self._platform_usable_half_extents(platform_spec)
        if half_extents is None:
            return False
        fitting_by_group: dict[str, float] = {}
        for spec in self._object_specs:
            radius = self._object_planar_radius(spec)
            if radius > float(np.min(half_extents)):
                continue
            group = spec.instruction_taxonomy.confusion_group
            fitting_by_group[group] = min(
                radius,
                fitting_by_group.get(group, float("inf")),
            )
        fitting_radii = sorted(fitting_by_group.values())
        if len(fitting_radii) < required_count:
            return False
        if required_count == 1:
            return True
        # This inexpensive lower-bound check catches truly undersized supports
        # before reset. Exact OBB placement and collision planning remain
        # authoritative. ``clearance`` is relevant to context-only packing;
        # target pairs use the geometry-adaptive target constraint helper.
        if required_count == 2 and clearance >= float(
            self.config.clutter_target_clearance
        ):
            return self._effective_target_pair_constraints(
                half_extents,
                fitting_radii[0],
                fitting_radii[1],
            ) is not None
        return self._two_circles_can_fit_on_platform(
            half_extents,
            fitting_radii[0],
            fitting_radii[1],
            clearance=clearance,
            require_single_axis_clearance=True,
        )

    def _platform_clutter_rejection_reason(
        self,
        platform_spec: MomanipPlatformSpec,
        *,
        required_object_count: int,
    ) -> str | None:
        """Return a cheap, asset-level rejection reason for clutter support.

        ``FurnitureSurfaceSampler`` can safely place one object on a calibrated
        seat band, but the v0.6 multi-object sampler needs a continuous 2-D
        support rectangle.  Falling back to the full furniture AABB for a sofa
        samples armrests, backrests and empty gaps as if they were tabletop.
        """

        if int(required_object_count) <= 0:
            return None
        if (
            bool(platform_spec.seat_only)
            and platform_spec.surface_local_half_extents_xy is None
            and not bool(self.config.clutter_allow_implicit_seat_support)
        ):
            return "implicit_seat_support"
        if self._platform_usable_half_extents(platform_spec) is None:
            return "missing_usable_support_rectangle"
        return None

    def _active_platform_candidates(self) -> list[MomanipPlatformSpec]:
        required_object_count = 1 + int(
            self.config.target_platform_distractors_min
        )
        rejected_reasons: dict[str, str] = {}
        candidates: list[MomanipPlatformSpec] = []
        for spec in self._platform_specs:
            support_reason = self._platform_clutter_rejection_reason(
                spec,
                required_object_count=(
                    required_object_count
                    if int(self.config.target_platform_distractors_min) > 0
                    else 0
                ),
            )
            if support_reason is not None:
                rejected_reasons[spec.platform_id] = support_reason
                continue
            if not self._scheduled_target_indices(spec, self._eligible_target_indices_for_platform(spec)):
                rejected_reasons[spec.platform_id] = "insufficient_clutter_capacity"
                continue
            candidates.append(spec)
        requested_count = getattr(self, "_requested_layout_target_count", None)
        if not candidates and requested_count is not None and requested_count > 4:
            # Keep the dense slot, but adapt its count to this split's platform
            # and object pool. Never silently turn a dense slot into a pair.
            self._requested_layout_target_count = requested_count - 1
            self._layout_count_adjustment_reason = "no_platform_passed_row_prefilter"
            return self._active_platform_candidates()
        self.task_info["clutter_platform_prefilter"] = {
            "configured_count": len(self._platform_specs),
            "eligible_count": len(candidates),
            "rejected_platform_ids": [
                spec.platform_id
                for spec in self._platform_specs
                if spec not in candidates
            ],
            "rejected_platform_reasons": rejected_reasons,
        }
        return candidates

    def _clutter_capacity_fits(self, usable_half_extents, radii):
        """Constructive capacity only; exact placement remains authoritative.

        Both platform selection and remaining-object selection must use the
        same packing rule. The supplied extents already exclude edge margins.
        """
        half = np.asarray(usable_half_extents, dtype=float)
        count = len(radii)
        if not count:
            return True
        clearance = max(float(self.config.clutter_object_clearance),
                        float(self.config.clutter_target_clearance))
        diameter = 2 * max(radii)
        span = 2 * sum(radii) + (count - 1) * clearance
        if span <= 2 * max(half) and diameter <= 2 * min(half):
            return True
        if self.config.multi_target_capacity_grid_prefilter_enabled:
            for columns in range(1, count + 1):
                rows = (count + columns - 1) // columns
                width = columns * diameter + (columns - 1) * clearance
                depth = rows * diameter + (rows - 1) * clearance
                if width <= 2 * half[0] and depth <= 2 * half[1]:
                    return True
        return False

    def _scheduled_target_indices(self, platform, indices):
        """Constructive capacity prefilter; actual layout gates still apply."""
        count = getattr(self, "_requested_layout_target_count", None)
        if count is None or count <= 2:
            return indices
        half = self._platform_usable_half_extents(platform)
        if half is None:
            return []
        # Usable half extents already exclude the surface margin.
        smallest = {}
        for spec in self._object_specs:
            group = spec.instruction_taxonomy.confusion_group
            smallest[group] = min(smallest.get(group, float("inf")), self._object_planar_radius(spec))
        accepted = []
        for index in indices:
            spec = self._object_specs[index]
            others = sorted(radius for group, radius in smallest.items()
                            if group != spec.instruction_taxonomy.confusion_group)[:count - 1]
            if len(others) != count - 1:
                continue
            radii = [self._object_planar_radius(spec), *others]
            if self._clutter_capacity_fits(half, radii):
                accepted.append(index)
        return accepted

    def _platform_wall_target_region_valid(
        self,
        *,
        center_xy: np.ndarray,
        axes: np.ndarray,
        half_extents: np.ndarray,
        access_axis: int,
    ) -> bool:
        """Check that a wall placement can host two reachable target lanes."""

        if not super()._platform_wall_target_region_valid(
            center_xy=center_xy,
            axes=axes,
            half_extents=half_extents,
            access_axis=access_axis,
        ):
            return False
        if (
            int(self.config.target_platform_distractors_max) == 0
            and int(self.config.context_platforms_max) == 0
        ):
            return True

        axis = int(access_axis)
        lateral_axis = 1 - axis
        half = np.asarray(half_extents, dtype=float)
        access_lower, access_upper = self._signed_wall_target_access_range(
            float(half[axis])
        )
        access_count = max(
            1,
            int(self.config.platform_wall_spawn_target_region_access_samples),
        )
        access_linear = np.linspace(access_lower, access_upper, access_count)
        access_values = [0.5 * (access_lower + access_upper)] + [
            float(value)
            for value in access_linear
            if abs(float(value) - 0.5 * (access_lower + access_upper)) > 1e-9
        ]
        margin = self._clutter_surface_margin(self._active_platform_spec)
        lateral_half = float(half[lateral_axis])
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
        if lateral_limit <= 1e-6:
            return False

        active = self._active_platform_spec
        pair_constraints = (
            self._minimum_target_pair_constraints(active)
            if active is not None
            else None
        )
        if pair_constraints is None:
            return False
        _clearance, min_pair_distance, max_pair_distance = pair_constraints
        valid_locals: list[np.ndarray] = []
        for access_value in access_values:
            for lateral_ratio_value in (-1.0, 1.0, -0.8, 0.8, -0.6, 0.6, 0.0):
                local = np.zeros(2, dtype=float)
                local[axis] = float(access_value)
                local[lateral_axis] = float(
                    lateral_ratio_value * lateral_limit
                )
                target_xy = np.asarray(center_xy, dtype=float) + np.asarray(
                    axes, dtype=float
                ) @ local
                ok, _metrics = self._wall_target_xy_has_valid_stand(
                    target_xy,
                    axes=np.asarray(axes, dtype=float),
                    access_axis=axis,
                )
                if not ok:
                    continue
                for other in valid_locals:
                    separation = float(np.linalg.norm(local - other))
                    opposite_lanes = bool(
                        float(local[lateral_axis] * other[lateral_axis]) < 0.0
                    )
                    if (
                        opposite_lanes
                        and separation >= min_pair_distance - 1e-9
                        and (
                            max_pair_distance <= 0.0
                            or separation <= max_pair_distance + 1e-9
                        )
                    ):
                        return True
                valid_locals.append(local.copy())
        return False

    def _placement_support_contour(self, platform_spec):
        """Provider hook: return the support in the shared placement OBB frame."""
        from .platform_support_contour import support_contour
        return support_contour(platform_spec, clearance_height=0.0)

    def _placement_object_support_contour(self, platform_spec, spec, quaternion, surface_z):
        return self._object_support_contour(platform_spec, spec, quaternion, surface_z)

    def _placement_contour_candidates(self, platform_spec, spec, quaternion,
                                      contour, lower, upper, margin, direction,
                                      occupied, radius, clearance, *, preferred_origin=None):
        from .platform_support_contour import contour_candidates
        return contour_candidates(contour, lower, upper, margin, direction,
                                  occupied, radius, clearance)

    def _placement_geometry_valid(self, spec, quaternion, support_position):
        """Additional provider constraints, before accepting a shared draw."""
        return True

    def _prefer_primary_contour_candidates(self, spec, quaternion, support_position):
        """Provider may rank alternatives even when the original point fits."""
        return False

    def _do_randomize(
        self,
    ) -> tuple[
        np.ndarray,
        float,
        list[float],
        list[float],
        str,
        str | None,
        list[float] | None,
        list[float] | None,
    ]:
        randomize_start = time.monotonic()
        if (
            int(self.config.target_platform_distractors_max) == 0
            and int(self.config.context_platforms_max) == 0
        ):
            # This is the architectural baseline gate: a no-clutter v0.6
            # episode must consume the exact same RNG sequence and use the
            # exact same target/platform/robot sampling implementation as
            # v0.5.  Keeping a separate "equivalent" implementation here
            # previously introduced silent distribution drift.
            self.task_info["clutter_baseline_passthrough"] = True
            return super()._do_randomize()
        if self._active_platform_spec is None:
            raise RuntimeError("pick_v0.6 requires an active platform")
        prefilter_start = time.monotonic()
        eligible_target_indices = self._eligible_target_indices_for_platform(
            self._active_platform_spec
        )
        eligible_target_indices = self._scheduled_target_indices(self._active_platform_spec, eligible_target_indices)
        timing = self.task_info.setdefault("clutter_reset_stage_timing_s", {})
        timing["target_prefilter"] = float(
            time.monotonic() - prefilter_start
        )
        if not eligible_target_indices:
            raise RuntimeError(
                "Active platform cannot host a target with minimum clutter: "
                f"{self._active_platform_spec.prim_path}"
            )
        eligible_by_group: dict[str, list[int]] = {}
        for index in eligible_target_indices:
            group = self._object_specs[
                index
            ].instruction_taxonomy.confusion_group
            eligible_by_group.setdefault(group, []).append(index)
        group_names = sorted(eligible_by_group)
        sampling_policy = self.config.object_sampling_group_policy
        if sampling_policy == "coarse_v1":
            target_index, sampling_bucket, bucket_count = choose_asset(
                eligible_by_group, self._rng, sampling_policy)
        else:
            selected_group = group_names[
                int(self._rng.integers(0, len(group_names)))
            ]
            group_indices = eligible_by_group[selected_group]
            target_index = int(
                group_indices[int(self._rng.integers(0, len(group_indices)))]
            )
            sampling_bucket, bucket_count = selected_group, len(group_names)
        target_spec = self._object_specs[target_index]
        self.task_info["instruction_target_class_sampling"] = {
            "strategy": ("uniform_feasible_sampling_bucket_then_asset"
                         if sampling_policy == "coarse_v1"
                         else "uniform_feasible_instruction_class_then_asset"),
            "sampling_policy": sampling_policy,
            "selected_sampling_bucket": sampling_bucket,
            "eligible_sampling_bucket_count": bucket_count,
            "eligible_asset_count": len(eligible_target_indices),
            "eligible_class_count": len(group_names),
            "selected_group": (
                target_spec.instruction_taxonomy.confusion_group
            ),
        }
        self._target_prim_path = target_spec.prim_path
        # Keep the legacy singular distractor empty. Runtime collision checking
        # therefore excludes only the intended target in v0.6.
        self._distractor_prim_path = None
        self._distractor_initial_quat = None

        remaining_template = [
            spec
            for index, spec in enumerate(self._object_specs)
            if index != target_index
        ]
        context_count = len(self._context_platform_specs)
        minimum_context_objects = (
            context_count * int(self.config.context_objects_per_platform_min)
        )
        available_for_target = len(remaining_template) - minimum_context_objects
        target_minimum = int(self.config.target_platform_distractors_min)
        target_group = target_spec.instruction_taxonomy.confusion_group
        available_target_groups = {
            spec.instruction_taxonomy.confusion_group
            for spec in remaining_template
            if spec.instruction_taxonomy.confusion_group != target_group
        }
        target_maximum = min(
            int(self.config.target_platform_distractors_max),
            available_for_target,
            len(available_target_groups),
        )
        if target_maximum < target_minimum:
            raise RuntimeError(
                "pick_v0.6 object pool cannot satisfy minimum clutter counts"
            )
        requested_target_distractor_count = (
            target_maximum if self.multi_target_assignment_enabled
            else self._sample_count(target_minimum, target_maximum)
        )
        scheduled_count = getattr(self, "_requested_layout_target_count", None)
        if self.multi_target_assignment_enabled and scheduled_count is not None:
            requested_target_distractor_count = scheduled_count - 1
            if requested_target_distractor_count > target_maximum:
                raise RuntimeError("Object classes cannot satisfy scheduled target count")
        target_distractor_count = requested_target_distractor_count
        layout_retry_limit = (
            max(1, int(self.config.target_pair_layout_retries))
            if target_distractor_count > 0
            else 1
        )
        layout_failures: list[dict[str, Any]] = []
        last_layout_error: RuntimeError | None = None
        primary_sampling_s = 0.0
        pair_sampling_s = 0.0
        for layout_attempt in range(layout_retry_limit):
            primary_start = time.monotonic()
            try:
                spawn_pose_7d, robot_yaw, target_support_pos, placement_mode = (
                    self._sample_v0_6_primary_target()
                )
                if placement_mode == _PLACEMENT_FLOOR:
                    raise RuntimeError("pick_v0.6 requires a target support platform")
            except RuntimeError as exc:
                from .scene_cleanup_runtime import spatial_reset_failure
                if not spatial_reset_failure(exc):
                    raise
                last_layout_error = exc
                layout_failures.append({
                    "attempt": int(layout_attempt + 1), "reason": str(exc),
                    "platform_access": deepcopy(self.task_info.get("vln_platform_sample_recovery")),
                })
                # An offstage platform cannot be repaired by another support
                # sample; move straight to the outer platform/layout retry.
                if self._active_platform_spawn_mode == "offstage_fallback":
                    self.task_info["target_pair_layout_sampling"] = {
                        "attempts": layout_attempt + 1, "retry_limit": layout_retry_limit,
                        "rejected_attempts": layout_failures, "exhausted": True,
                    }
                    raise
                continue
            finally:
                primary_sampling_s += time.monotonic() - primary_start
                timing["primary_target_sampling"] = float(primary_sampling_s)
            if (
                bool(self.config.validate_initial_nav_path)
                and bool(self.config.clutter_reset_full_nav_path_validation)
                and hasattr(self, "_validated_nav_path_xy")
                and getattr(self, "_validated_nav_path_xy", None) is None
            ):
                # The inherited v0.5 sampler deliberately returns its last
                # visible fallback when its bounded route search expires.  A
                # single-target rollout can try more goals later, but paired
                # collection must not admit an A target without a route while
                # requiring one for B.  Reject this cheap primary attempt
                # before spending the separate B-route budget.
                last_layout_error = RuntimeError(
                    "primary_target_route_validation_failed"
                )
                layout_failures.append(
                    {
                        "attempt": int(layout_attempt + 1),
                        "reason": "primary_target_route_validation_failed",
                    }
                )
                continue
            target_quat = self._sample_object_quat(
                target_spec,
                placement_mode=placement_mode,
                align_wall_access=True,
            )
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
            self.task_info["target_candidate_placement_validation"] = [
                {
                    "object_id": target_spec.object_id,
                    "prim_path": target_spec.prim_path,
                    "source": "v0.5_primary_target_sampler_with_pair_lane",
                    "support_position": [
                        float(value) for value in target_support_pos
                    ],
                    "access_aligned_quaternion": True,
                    "stand_reachable": True,
                }
            ]

            remaining_specs = list(remaining_template)
            self._rng.shuffle(remaining_specs)
            active_obb, active_surface_z = self._support_geometry(
                self._active_platform_spec,
                placement_mode,
            )
            target_offsets = object_footprint_offsets(
                target_spec,
                target_quat,
                active_obb[1],
            )
            if self.config.multi_target_support_contour_enabled:
                from .platform_support_contour import footprint_fits, contour_candidates
                contour = self._placement_object_support_contour(
                    self._active_platform_spec, target_spec, target_quat, active_surface_z,
                )
                point = (np.asarray(target_support_pos[:2]) - active_obb[0]) @ active_obb[1]
                # Match the primary footprint adjustment above. The asset's
                # clutter inset is not the inherited primary footprint margin;
                # applying it here can push short objects beyond arm reach.
                margin = self._primary_placement_surface_margin()
                original_valid = (footprint_fits(contour, point, target_offsets[0], target_offsets[1], margin)
                                  and self._placement_geometry_valid(target_spec, target_quat, target_support_pos))
                prefer_candidates = self._prefer_primary_contour_candidates(
                    target_spec, target_quat, target_support_pos)
                if not original_valid or prefer_candidates:
                    original_route = deepcopy(self._last_target_candidate_nav_route)
                    # The inherited primary sampler clamps to its global
                    # rectangle margin. Curved boundaries can differ from
                    # that rectangle: sample a supported point before rejecting
                    # the layout, and validate the route to that exact point.
                    direction = getattr(self, "_active_platform_access_dir_xy", None)
                    if direction is None:
                        direction = np.asarray(spawn_pose_7d[:2]) - active_obb[0]
                    local_direction = np.asarray(direction) @ active_obb[1]
                    candidates = self._placement_contour_candidates(
                        self._active_platform_spec, target_spec, target_quat,
                        contour, target_offsets[0], target_offsets[1], margin,
                        local_direction, [], target_offsets[2], 0.0,
                        **({'preferred_origin': point} if original_valid and prefer_candidates else {}),
                    )
                    if not prefer_candidates:
                        candidates.sort(key=lambda candidate: float(np.linalg.norm(candidate - point)))
                    deadline = time.monotonic() + max(
                        0.0, float(self.config.clutter_reset_target_pair_timeout_s)
                    )
                    adjusted_support = None
                    evaluated_candidates = 0
                    geometry_rejections = 0
                    for candidate in candidates:
                        if time.monotonic() >= deadline:
                            break
                        evaluated_candidates += 1
                        xy = active_obb[0] + active_obb[1] @ candidate
                        proposed = [float(xy[0]), float(xy[1]), float(target_support_pos[2])]
                        if not self._placement_geometry_valid(target_spec, target_quat, proposed):
                            geometry_rejections += 1
                            continue
                        candidate_start = self._primary_contour_candidate_start(
                            proposed, spawn_pose_7d, robot_yaw,
                            placement_mode=str(placement_mode), deadline=deadline,
                        )
                        if candidate_start is not None:
                            spawn_pose_7d, robot_yaw = candidate_start
                            adjusted_support = proposed
                            break
                    used_original = adjusted_support is None and original_valid
                    if used_original:
                        # Ranking is optional: an exhausted preference search
                        # must not discard an already admitted original draw.
                        adjusted_support = list(target_support_pos)
                        self._last_target_candidate_nav_route = original_route
                    if adjusted_support is None:
                        last_layout_error = RuntimeError("primary_contour_placement_unreachable")
                        layout_failures.append({
                            "attempt": layout_attempt + 1, "reason": str(last_layout_error),
                            "target_object_id": target_spec.object_id,
                            "candidate_count": len(candidates),
                            "evaluated_candidates": evaluated_candidates,
                            "deadline_reached": time.monotonic() >= deadline,
                            "footprint_lower_xy": target_offsets[0].tolist(),
                            "footprint_upper_xy": target_offsets[1].tolist(),
                            "primary_contour_search": {
                                "candidate_count": len(candidates),
                                "evaluated_candidates": evaluated_candidates,
                                "geometry_rejections": geometry_rejections,
                                "reachability_checks": evaluated_candidates - geometry_rejections,
                                "all_candidates_evaluated": evaluated_candidates == len(candidates),
                                # A reachability call can itself hit its deadline.
                                # Even evaluating the final candidate does not
                                # prove that geometry alone made the draw fail.
                                "deadline_reached": time.monotonic() >= deadline,
                                "budget_s": float(self.config.clutter_reset_target_pair_timeout_s),
                            },
                        })
                        continue
                    self.task_info["primary_contour_adjustment"] = {
                        "original_support_position": list(target_support_pos),
                        "support_position": adjusted_support,
                        "edge_margin_m": float(margin),
                        "route_revalidated": not used_original,
                        "retained_original_after_preference_search": used_original,
                    }
                    target_support_pos = adjusted_support
                    target_pos = self._object_spawn_position_on_surface(
                        target_support_pos, target_spec, target_quat,
                    )
                    validation = self.task_info["target_candidate_placement_validation"][0]
                    validation.update(support_position=list(target_support_pos))
                    if not used_original:
                        validation["source"] = "collision_contour_with_revalidated_route"
                    route = self._last_target_candidate_nav_route
                    if route is not None:
                        self._validated_nav_goal_xy = deepcopy(route["goal_xy"])
                        self._validated_nav_path_xy = deepcopy(route["path_xy"])
            if not self._placement_geometry_valid(target_spec, target_quat, target_support_pos):
                last_layout_error = RuntimeError("primary_provider_geometry_rejected")
                layout_failures.append({"attempt": layout_attempt + 1, "reason": str(last_layout_error)})
                continue
            if not self._primary_target_support_valid_for_layout(
                target_support_pos,
                robot_xy=spawn_pose_7d[:2],
                placement_mode=str(placement_mode),
            ):
                last_layout_error = RuntimeError("primary_target_layout_stand_rejected")
                layout_failures.append({
                    "attempt": layout_attempt + 1,
                    "reason": str(last_layout_error),
                })
                continue
            occupied = {
                str(placement_mode): [(target_pos[:2], target_offsets[2])]
            }
            occupied_instruction_groups = {
                str(placement_mode): {target_group}
            }
            target_protected = [(target_pos[:2], target_offsets[2])]
            placements = []
            pair_start = time.monotonic()
            pair_deadline = pair_start + max(
                0.0,
                float(self.config.clutter_reset_target_pair_timeout_s),
            )
            self._initialize_target_access_layout()
            try:
                for _ in range(target_distractor_count):
                    if self.multi_target_assignment_enabled:
                        # Each additional object gets a bounded placement budget.
                        pair_deadline = time.monotonic() + max(
                            0.0, float(self.config.clutter_reset_target_pair_timeout_s)
                        )
                    placements.append(
                        self._sample_feasible_clutter_object(
                            remaining_specs,
                            platform_spec=self._active_platform_spec,
                            platform_prim_path=str(placement_mode),
                            support_obb=active_obb,
                            surface_z=active_surface_z,
                            occupied=occupied[str(placement_mode)],
                            occupied_instruction_groups=(
                                occupied_instruction_groups[str(placement_mode)]
                            ),
                            protected=target_protected,
                            role=_ROLE_TARGET_DISTRACTOR,
                            robot_xy=np.asarray(spawn_pose_7d[:2], dtype=float),
                            deadline=pair_deadline,
                        )
                    )
            except RuntimeError as exc:
                pair_sampling_s += time.monotonic() - pair_start
                timing["target_pair_sampling"] = float(pair_sampling_s)
                # The configured count is a range, not a requirement to keep
                # the first randomly drawn optional maximum.  Once the minimum
                # A/B layout is valid, retain it instead of throwing the whole
                # placement away because a second or third optional object does
                # not fit this particular support/asset combination.
                if len(placements) >= target_minimum and scheduled_count is None:
                    target_distractor_count = len(placements)
                    self.task_info["target_platform_distractor_capacity_cap"] = {
                        "requested": int(requested_target_distractor_count),
                        "effective": int(target_distractor_count),
                        "reason": str(exc)[:500],
                    }
                    self.task_info["target_pair_layout_sampling"] = {
                        "attempts": int(layout_attempt + 1),
                        "retry_limit": int(layout_retry_limit),
                        "rejected_attempts": layout_failures,
                        "optional_count_capped": True,
                    }
                    break
                last_layout_error = exc
                layout_failures.append(
                    {
                        "attempt": int(layout_attempt + 1),
                        "reason": str(exc)[:500],
                        "candidate_sampling": deepcopy(self.task_info.get(
                            "target_candidate_sampling_diagnostics", [])),
                    }
                )
                continue
            pair_sampling_s += time.monotonic() - pair_start
            timing["target_pair_sampling"] = float(pair_sampling_s)
            self.task_info["target_pair_layout_sampling"] = {
                "attempts": int(layout_attempt + 1),
                "retry_limit": int(layout_retry_limit),
                "rejected_attempts": layout_failures,
            }
            break
        else:
            self.task_info["target_pair_layout_sampling"] = {
                "attempts": int(layout_retry_limit),
                "retry_limit": int(layout_retry_limit),
                "rejected_attempts": layout_failures,
                "exhausted": True,
            }
            raise RuntimeError(
                "Unable to sample a v0.5 target placement with feasible "
                "same-platform instruction targets"
            ) from last_layout_error

        for context_index, platform_spec in enumerate(self._context_platform_specs):
            forbidden_groups = self._context_platform_forbidden_groups(
                platform_spec, occupied_instruction_groups[str(placement_mode)]
            )
            platforms_left = len(self._context_platform_specs) - context_index - 1
            reserve = platforms_left * int(
                self.config.context_objects_per_platform_min
            )
            minimum = int(self.config.context_objects_per_platform_min)
            maximum = min(
                int(self.config.context_objects_per_platform_max),
                len(remaining_specs) - reserve,
            )
            if maximum < minimum:
                raise RuntimeError(
                    "pick_v0.6 object pool cannot populate context platforms"
                )
            support_obb, surface_z = self._support_geometry(
                platform_spec,
                platform_spec.prim_path,
            )
            platform_occupied: list[tuple[list[float], float]] = []
            occupied[platform_spec.prim_path] = platform_occupied
            platform_instruction_groups: set[str] = set()
            occupied_instruction_groups[
                platform_spec.prim_path
            ] = platform_instruction_groups
            available_context_groups = {
                spec.instruction_taxonomy.confusion_group
                for spec in remaining_specs
                if spec.instruction_taxonomy.confusion_group not in forbidden_groups
            }
            maximum = min(maximum, len(available_context_groups))
            if maximum < minimum:
                raise RuntimeError(
                    "pick_v0.6 object pool cannot provide distinct visual "
                    f"classes for context platform {platform_spec.prim_path}"
                )
            requested_count = self._sample_count(minimum, maximum)
            placed_count = 0
            for _ in range(requested_count):
                try:
                    placements.append(
                        self._sample_feasible_clutter_object(
                            remaining_specs,
                            platform_spec=platform_spec,
                            platform_prim_path=platform_spec.prim_path,
                            support_obb=support_obb,
                            surface_z=surface_z,
                            occupied=platform_occupied,
                            occupied_instruction_groups=(
                                platform_instruction_groups
                            ),
                            forbidden_instruction_groups=forbidden_groups,
                            protected=(),
                            role=_ROLE_CONTEXT_DISTRACTOR,
                        )
                    )
                    placed_count += 1
                except RuntimeError as exc:
                    if placed_count < minimum:
                        raise
                    self.task_info.setdefault(
                        "context_platform_object_capacity_caps", []
                    ).append(
                        {
                            "platform_prim_path": platform_spec.prim_path,
                            "requested": int(requested_count),
                            "effective": int(placed_count),
                            "reason": str(exc)[:500],
                        }
                    )
                    break
        self._clutter_object_placements = placements
        self.task_info["clutter_requested_counts"] = {
            "target_platform_distractors": target_distractor_count,
            "context_platforms": context_count,
            "context_objects": sum(
                item.role == _ROLE_CONTEXT_DISTRACTOR for item in placements
            ),
        }
        if self.multi_target_assignment_enabled:
            self.task_info["target_assignment_capacity"] = {
                "method": ("scheduled_packing" if scheduled_count is not None else "bounded_geometry_placement"),
                "requested_targets": scheduled_count,
                "scheduled_targets": getattr(self, "_scheduled_layout_target_count", None),
                "count_adjustment_reason": (
                    getattr(self, "_layout_count_adjustment_reason", None) if scheduled_count is not None else None
                ),
                "maximum_targets": 1 + target_maximum,
                "placed_targets": 1 + target_distractor_count,
                "support_half_extents_m": np.asarray(active_obb[2], dtype=float).tolist(),
                "stop_reason": self.task_info.get("target_platform_distractor_capacity_cap", {}).get("reason"),
            }
        self.task_info["instruction_class_layout"] = {
            "strategy": "class_unique_per_platform",
            "enabled": True,
            "platform_confusion_groups": {
                prim_path: sorted(groups)
                for prim_path, groups in occupied_instruction_groups.items()
            },
        }
        timing["primary_target_sampling"] = float(primary_sampling_s)
        timing["target_pair_sampling"] = float(pair_sampling_s)
        timing["randomize_total"] = float(time.monotonic() - randomize_start)
        return (
            spawn_pose_7d,
            robot_yaw,
            target_pos,
            target_quat,
            placement_mode,
            None,
            None,
            None,
        )

    def _support_geometry(
        self,
        platform_spec: MomanipPlatformSpec | None,
        platform_prim_path: str,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float]:
        if platform_spec is None:
            raise RuntimeError("Missing platform spec for clutter placement")
        if (
            self._active_platform_spec is not None
            and str(platform_spec.prim_path)
            == str(self._active_platform_spec.prim_path)
        ):
            obb = self._active_platform_support_obb_for_placement(platform_prim_path)
            sampler = self._furniture_sampler
        else:
            placement = next(
                (
                    item
                    for item in self._context_platform_placements
                    if item.prim_path == platform_prim_path
                ),
                None,
            )
            if placement is None:
                raise RuntimeError(
                    f"Missing context platform pose for {platform_prim_path}"
                )
            obb = self._platform_support_obb_from_pose(
                platform_spec,
                np.asarray(placement.pose_7d, dtype=float),
            )
            sampler = self._context_surface_samplers.get(platform_prim_path)
        if obb is None or sampler is None:
            raise RuntimeError(
                f"Missing support geometry for platform {platform_prim_path}"
            )
        return obb, float(sampler.get_surface_top_z(platform_prim_path))

    def _context_platform_forbidden_groups(
        self, platform_spec: MomanipPlatformSpec, target_groups: set[str]
    ) -> set[str]:
        # Every object on the target platform may become the instruction
        # target. Match the same normalized platform description used by the
        # final grounding check, including generic names such as "cabinet".
        target_name = platform_instruction_name({"name": self._active_platform_spec.name})
        context_name = platform_instruction_name({"name": platform_spec.name})
        if set(target_name.split()).issubset(context_name.split()):
            return set(target_groups)
        return set()

    def _sample_feasible_clutter_object(
        self,
        candidates: list[MomanipObjectSpec],
        **placement_kwargs: Any,
    ) -> ClutterObjectPlacement:
        """Choose without replacement while rejecting assets that do not fit."""

        if not candidates:
            raise RuntimeError("No unused object assets remain for clutter placement")
        occupied_instruction_groups = placement_kwargs.get(
            "occupied_instruction_groups"
        )
        forbidden_groups = placement_kwargs.pop("forbidden_instruction_groups", set())
        indices_by_group: dict[str, list[int]] = {}
        for index, spec in enumerate(candidates):
            group = spec.instruction_taxonomy.confusion_group
            if group in forbidden_groups:
                continue
            if (
                isinstance(occupied_instruction_groups, set)
                and group in occupied_instruction_groups
            ):
                continue
            indices_by_group.setdefault(group, []).append(index)
        group_names = sorted(indices_by_group)
        group_order = self._rng.permutation(len(group_names))
        candidate_order: list[int] = []
        target_candidate = placement_kwargs.get("role") == _ROLE_TARGET_DISTRACTOR
        geometry_filtered_count = 0
        if target_candidate and placement_kwargs.get("protected"):
            platform_spec = placement_kwargs.get("platform_spec")
            usable_half_extents = (
                self._platform_usable_half_extents(platform_spec)
                if platform_spec is not None
                else None
            )
            if usable_half_extents is not None:
                first_radius = float(placement_kwargs["protected"][0][1])
                scheduled = getattr(self, "_requested_layout_target_count", None)
                smallest_by_group = {
                    group: min(self._object_planar_radius(candidates[index]) for index in indices)
                    for group, indices in indices_by_group.items()
                } if scheduled is not None and scheduled >= 4 else {}
                occupied_radii = [float(radius) for _, radius in placement_kwargs.get("occupied", [])]

                def leaves_room_for_remaining(index, group):
                    if not smallest_by_group:
                        return True
                    slots = scheduled - len(occupied_radii) - 1
                    tail = sorted(radius for name, radius in smallest_by_group.items() if name != group)[:slots]
                    if len(tail) != slots:
                        return False
                    radii = [*occupied_radii, self._object_planar_radius(candidates[index]), *tail]
                    return self._clutter_capacity_fits(usable_half_extents, radii)

                for group, group_indices in list(indices_by_group.items()):
                    fitting_indices = [
                        index
                        for index in group_indices
                        if self._effective_target_pair_constraints(
                            usable_half_extents,
                            first_radius,
                            self._object_planar_radius(candidates[index]),
                        )
                        is not None
                        and leaves_room_for_remaining(index, group)
                    ]
                    geometry_filtered_count += len(group_indices) - len(
                        fitting_indices
                    )
                    if fitting_indices:
                        indices_by_group[group] = fitting_indices
                    else:
                        indices_by_group.pop(group)
                # Preserve the already-randomized class order while dropping
                # classes that cannot fit beside this particular target.  The
                # old loop spent most of a small platform's bounded reset
                # budget rediscovering these deterministic radius failures and
                # could time out before reaching its known smallest fallback.
                group_order_names = [
                    group_names[int(raw_group_index)]
                    for raw_group_index in group_order
                    if group_names[int(raw_group_index)] in indices_by_group
                ]
            else:
                group_order_names = [
                    group_names[int(raw_group_index)]
                    for raw_group_index in group_order
                ]
        else:
            group_order_names = [
                group_names[int(raw_group_index)]
                for raw_group_index in group_order
            ]
        per_class_limit = max(
            1,
            int(self.config.target_candidate_assets_per_class),
        )
        if self.config.object_sampling_group_policy == "coarse_v1":
            group_order_names = coarse_class_order(
                {name: indices_by_group[name] for name in group_order_names}, self._rng)
        for group_name in group_order_names:
            group_indices = indices_by_group[group_name]
            shuffled = [
                int(value) for value in self._rng.permutation(group_indices)
            ]
            if not target_candidate:
                candidate_order.extend(shuffled)
                continue

            # Keep the first probe uniformly random within the instruction
            # class.  If it does not fit, include the smallest-footprint asset
            # as the deterministic feasibility fallback before moving to the
            # next class.  This bounds reset cost without making every normal
            # placement select the same tiny distractor.
            selected = shuffled[:1]
            if per_class_limit > 1:
                fallback_order = sorted(
                    group_indices,
                    key=lambda index: (
                        self._object_planar_radius(candidates[int(index)]),
                        candidates[int(index)].object_id,
                    ),
                )
                selected.extend(
                    int(index)
                    for index in fallback_order
                    if int(index) not in selected
                )
            candidate_order.extend(selected[:per_class_limit])
        failures: list[str] = []
        attempted_groups: set[str] = set()
        for raw_index in candidate_order:
            deadline = placement_kwargs.get("deadline")
            if deadline is not None and time.monotonic() >= float(deadline):
                failures.append("target_pair_sampling_timeout")
                break
            index = int(raw_index)
            spec = candidates[index]
            taxonomy = spec.instruction_taxonomy
            attempted_groups.add(taxonomy.confusion_group)
            if (
                isinstance(occupied_instruction_groups, set)
                and taxonomy.confusion_group in occupied_instruction_groups
            ):
                failures.append(
                    f"{spec.object_id}:duplicate_visual_class:"
                    f"{taxonomy.confusion_group}"
                )
                continue
            try:
                object_placement_kwargs = dict(placement_kwargs)
                object_placement_kwargs.pop("occupied_instruction_groups", None)
                placement = self._sample_clutter_object(
                    spec,
                    **object_placement_kwargs,
                )
            except RuntimeError as exc:
                failures.append(f"{spec.object_id}:{exc}")
                continue
            candidates.pop(index)
            if isinstance(occupied_instruction_groups, set):
                occupied_instruction_groups.add(taxonomy.confusion_group)
            if target_candidate:
                self.task_info["target_candidate_asset_search"] = {
                    "bounded": True,
                    "asset_trial_count": int(len(failures) + 1),
                    "instruction_class_trial_count": int(len(attempted_groups)),
                    "assets_per_class_limit": int(per_class_limit),
                    "geometry_filtered_asset_count": int(
                        geometry_filtered_count
                    ),
                }
            return placement
        platform_prim_path = placement_kwargs.get("platform_prim_path")
        if target_candidate:
            self.task_info["target_candidate_asset_search"] = {
                "bounded": True,
                "asset_trial_count": int(len(failures)),
                "instruction_class_trial_count": int(len(attempted_groups)),
                "assets_per_class_limit": int(per_class_limit),
                "geometry_filtered_asset_count": int(geometry_filtered_count),
                "exhausted": True,
            }
        raise RuntimeError(
            "No remaining object asset fits clutter platform "
            f"{platform_prim_path}; rejected={failures}"
        )

    def _wall_target_stand_candidates(self, target_xy, *, axes, access_axis, **kwargs):
        if (self.config.multi_target_support_contour_enabled
                and getattr(self, "_active_platform_spawn_mode", None) != "wall"
                and getattr(self, "_active_platform_access_dir_xy", None) is not None):
            direction = np.asarray(self._active_platform_access_dir_xy, dtype=float)
            direction = direction / np.linalg.norm(direction)
            frame = np.column_stack((direction, [-direction[1], direction[0]]))
            previous_sign = self._active_platform_access_sign
            self._active_platform_access_sign = 1.0
            try:
                return super()._wall_target_stand_candidates(
                    target_xy, axes=frame, access_axis=0, **kwargs)
            finally:
                self._active_platform_access_sign = previous_sign
        return super()._wall_target_stand_candidates(
            target_xy, axes=axes, access_axis=access_axis, **kwargs)

    def _access_side(self) -> dict[str, Any] | None:
        axis = getattr(self, "_active_platform_access_axis", None)
        if axis is None:
            return None
        return {
            "axis": int(axis),
            "sign": float(self._active_platform_access_sign),
            "access_dir_xy": np.asarray(self._active_platform_access_dir_xy).tolist(),
        }

    def _set_access_side(self, side: dict[str, Any]) -> None:
        self._active_platform_access_axis = int(side["axis"])
        self._active_platform_access_sign = float(side["sign"])
        self._active_platform_access_dir_xy = np.asarray(side["access_dir_xy"], dtype=float)

    def _restore_target_access_side(self, prim_path: str) -> None:
        side = self.task_info.get("target_candidate_access_sides", {}).get(prim_path)
        if side is not None:
            self._set_access_side(side)
            self.task_info["active_platform_access_dir_xy"] = list(side["access_dir_xy"])
            self.task_info["active_platform_access_axis"] = int(side["axis"])
            self.task_info["active_platform_access_sign"] = float(side["sign"])

    def _initialize_target_access_layout(self) -> None:
        # Reset for each complete layout attempt, never inherit a failed layout's sides.
        self.task_info["target_candidate_sampling_diagnostics"] = []
        side = self._access_side()
        enabled = bool(
            self.multi_target_assignment_enabled
            and self.config.multi_target_open_multiside_probability > 0
            and "clutter_open_platform_edge_access" in self.task_info
            and getattr(self, "_active_platform_spawn_mode", None) != "wall"
            and side is not None
        )
        mixed = enabled and self._rng.random() < self.config.multi_target_open_multiside_probability
        self.task_info["target_access_layout"] = {
            "requested_mode": "multi_side" if mixed else "single_side",
            "eligible_open_platform": enabled,
            "realized_mode": "single_side",
            "used_sides": [(side["axis"], side["sign"])] if side else [],
            "support_policy": "collision_contour" if self.config.multi_target_support_contour_enabled else "rectangle",
            "rejected_side_trials": [],
        }
        if self.config.multi_target_support_contour_enabled:
            contour = self._placement_support_contour(self._active_platform_spec)
            # Failed layout attempts must not leave routes for an earlier
            # position of the same object in the next assignment group.
            routes = {}
            if getattr(self, "_validated_nav_path_xy", None) is not None:
                routes[str(self._target_prim_path)] = {
                    "goal_xy": deepcopy(self._validated_nav_goal_xy),
                    "path_xy": deepcopy(self._validated_nav_path_xy),
                    "source": "v0.5_closed_footprint_route_validation",
                }
            self.task_info["target_candidate_nav_routes"] = routes
            self.task_info["target_access_layout"].update(
                support_area_m2=float(contour.area), support_bounds_local_xy=list(contour.bounds),
                support_source="MuJoCo convex collision top, clipped to annotated height +/- 0.015 m",
            )
        self.task_info["target_candidate_access_sides"] = (
            {str(self._target_prim_path): side} if side is not None else {}
        )

    def _sample_clutter_object(self, spec: MomanipObjectSpec, **kwargs: Any) -> ClutterObjectPlacement:
        layout = getattr(self, "task_info", {}).get("target_access_layout", {})
        if (kwargs.get("role") != _ROLE_TARGET_DISTRACTOR
                or layout.get("requested_mode") != "multi_side"):
            return self._sample_clutter_object_on_side(spec, **kwargs)
        primary_side = self._access_side()
        axes = np.asarray(self._active_platform_obb[1])
        sides = [{"axis": axis, "sign": sign,
                  "access_dir_xy": (sign * axes[:, axis]).tolist()}
                 for axis in (0, 1) for sign in (-1.0, 1.0)]
        if self.config.multi_target_support_contour_enabled:
            # Angles are in the platform frame. Jitter avoids fixed compass rows.
            offset = float(self._rng.uniform(0., np.pi / 6))
            sides = []
            for angle in offset + np.arange(12) * (np.pi / 6):
                local = np.array([np.cos(angle), np.sin(angle)])
                axis = int(np.argmax(np.abs(local)))
                sides.append({"axis": axis, "sign": float(np.sign(local[axis])),
                              "access_dir_xy": (axes @ local).tolist()})
            sides.append(primary_side)
        used = self.task_info["target_candidate_access_sides"]
        self._rng.shuffle(sides)
        sides.sort(key=lambda side: sum(
            float(np.dot(entry["access_dir_xy"], side["access_dir_xy"])) > np.cos(np.pi / 4)
            for entry in used.values()))
        deadline = kwargs.get("deadline")
        last_error = None
        try:
            for index, side in enumerate(sides):
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    break
                self._set_access_side(side)
                trial = dict(kwargs)
                # A blocked edge must not consume the entire object's budget.
                if deadline is not None:
                    trial["deadline"] = now + (deadline - now) / min(4, len(sides) - index)
                try:
                    placement = self._sample_clutter_object_on_side(spec, **trial)
                    used[str(spec.prim_path)] = deepcopy(side)
                    layout["used_sides"] = sorted({
                        (int(entry["axis"]), float(entry["sign"])) for entry in used.values()
                    })
                    directions = [entry["access_dir_xy"] for entry in used.values()]
                    layout["used_directions_xy"] = deepcopy(directions)
                    layout["realized_mode"] = "multi_side" if any(
                        np.dot(a, b) < np.cos(np.pi / 4)
                        for a in directions for b in directions) else "single_side"
                    return placement
                except RuntimeError as exc:
                    last_error = exc
                    layout["rejected_side_trials"].append({
                        "prim_path": str(spec.prim_path), **side, "reason": str(exc)[:200],
                    })
            raise RuntimeError("No accessible side fits target within placement budget") from last_error
        finally:
            if primary_side is not None:
                self._set_access_side(primary_side)

    def _requires_candidate_access(self) -> bool:
        """Two accessible targets suffice; extra objects can remain distractors."""
        if not self.multi_target_assignment_enabled or not self.config.optional_target_access_enabled:
            return True
        reachable = {
            str(row["prim_path"])
            for row in self.task_info.get("target_candidate_placement_validation", [])
            if row.get("stand_reachable") is True
        }
        return len(reachable) < 2

    def _sample_clutter_object_on_side(
        self,
        spec: MomanipObjectSpec,
        *,
        platform_spec: MomanipPlatformSpec | None,
        platform_prim_path: str,
        support_obb: tuple[np.ndarray, np.ndarray, np.ndarray],
        surface_z: float,
        occupied: list[tuple[list[float], float]],
        protected: Sequence[tuple[Any, float]],
        role: str,
        robot_xy: Sequence[float] | None = None,
        deadline: float | None = None,
    ) -> ClutterObjectPlacement:
        target_candidate = role == _ROLE_TARGET_DISTRACTOR
        quaternion = (
            self._sample_object_quat(
                spec,
                placement_mode=platform_prim_path,
                align_wall_access=True,
            )
            if target_candidate
            else self._sample_object_quat(spec)
        )
        min_offset, max_offset, radius = object_footprint_offsets(
            spec,
            quaternion,
            support_obb[1],
        )
        edge_margin = self._clutter_surface_margin(
            platform_spec,
            support_half_extents=np.asarray(support_obb[2], dtype=float),
        )
        pair_constraints: tuple[float, float, float] | None = None
        if target_candidate and protected:
            pair_constraints = self._effective_target_pair_constraints(
                self._platform_usable_half_extents(platform_spec),
                float(protected[0][1]),
                radius,
            )
            if pair_constraints is None:
                raise RuntimeError(
                    "Target pair cannot fit adaptive support constraints on "
                    f"{platform_prim_path}"
                )
        local_lower, local_upper = self._target_candidate_local_bounds(
            support_obb,
            platform_prim_path=platform_prim_path,
            target_candidate=target_candidate,
            footprint_min_offset_xy=min_offset,
            footprint_max_offset_xy=max_offset,
            edge_margin=edge_margin,
        )
        attempts = max(
            1,
            int(
                self.config.target_candidate_placement_retries
                if target_candidate
                else self.config.clutter_object_placement_retries
            ),
        )
        pairwise_clearance = (
            float(pair_constraints[0])
            if pair_constraints is not None
            else float(self.config.clutter_object_clearance)
        )
        rejection_counts = {
            "support_region_empty": 0,
            "occupied_clearance": 0,
            "target_clearance": 0,
            "target_pair_too_far": 0,
            "target_stand_unreachable": 0,
        }
        packed_positions = None
        if target_candidate and getattr(self, "_requested_layout_target_count", None) is not None:
            from .multi_target_layout import packing_candidates

            center, axes, half = support_obb
            lower = -np.asarray(half) + edge_margin - min_offset
            upper = np.asarray(half) - edge_margin - max_offset
            if local_lower is not None:
                lower = np.maximum(lower, local_lower)
            if local_upper is not None:
                upper = np.minimum(upper, local_upper)
            axis = getattr(self, "_active_platform_access_axis", None)
            if axis is None:
                axis = int(np.argmin(upper - lower))
            local_occupied = [((np.asarray(point) - center) @ axes, other_radius)
                              for point, other_radius in occupied]
            packed_positions = packing_candidates(
                lower, upper, local_occupied, radius, pairwise_clearance, access_axis=axis,
            )
        contour = None
        if self.config.multi_target_support_contour_enabled and platform_spec is not None:
            from .platform_support_contour import contour_candidates
            contour = self._placement_object_support_contour(
                platform_spec, spec, quaternion, surface_z,
            )
            if target_candidate:
                center, axes, _half = support_obb
                direction = np.asarray(self._active_platform_access_dir_xy) @ axes
                local_occupied = [((np.asarray(point) - center) @ axes, other_radius)
                                  for point, other_radius in occupied]
                packed_positions = self._placement_contour_candidates(
                    platform_spec, spec, quaternion,
                    contour, min_offset, max_offset, edge_margin, direction,
                    local_occupied, radius, pairwise_clearance)
        evaluated_positions = 0
        stand_failure_stages = {}
        route_failure_reasons = {}
        stand_failures_at_deadline = 0
        rejected_access_candidates = []

        def record_failed_search(reason):
            if not target_candidate:
                return
            self.task_info.setdefault("target_candidate_sampling_diagnostics", []).append({
                "object_id": spec.object_id,
                "access_side": deepcopy(self._access_side()),
                "reason": reason,
                "candidate_count": None if packed_positions is None else len(packed_positions),
                "attempt_limit": attempts,
                "evaluated_positions": evaluated_positions,
                "deadline_reached": deadline is not None and time.monotonic() >= deadline,
                "rejection_counts": dict(rejection_counts),
                "stand_failure_stages": dict(stand_failure_stages),
                "route_failure_reasons": dict(route_failure_reasons),
                "stand_failures_at_deadline": stand_failures_at_deadline,
                "rejected_access_candidates": rejected_access_candidates,
            })

        for attempt_index in range(attempts):
            if deadline is not None and time.monotonic() >= deadline:
                record_failed_search("deadline")
                raise RuntimeError("target_pair_sampling_timeout")
            if packed_positions is not None:
                if attempt_index >= len(packed_positions):
                    break
                world_xy = np.asarray(support_obb[0]) + np.asarray(support_obb[1]) @ packed_positions[attempt_index]
                support_position = [float(world_xy[0]), float(world_xy[1]), float(surface_z)]
            else:
                support_position = (
                    self._structured_target_support_position(
                        support_obb=support_obb,
                        surface_z=surface_z,
                        footprint_min_offset_xy=min_offset,
                        footprint_max_offset_xy=max_offset,
                        edge_margin=edge_margin,
                        local_lower_xy=local_lower,
                        local_upper_xy=local_upper,
                        protected=protected,
                        candidate_radius=radius,
                        pair_constraints=pair_constraints,
                        attempt_index=attempt_index,
                        robot_xy=robot_xy,
                    )
                    if target_candidate and protected and not self.multi_target_assignment_enabled
                    else sample_support_position_in_obb(
                        self._rng,
                        center_xy=support_obb[0],
                        axes_xy=support_obb[1],
                        half_extents_xy=support_obb[2],
                        surface_z=surface_z,
                        footprint_min_offset_xy=min_offset,
                        footprint_max_offset_xy=max_offset,
                        edge_margin=edge_margin,
                        local_lower_xy=local_lower,
                        local_upper_xy=local_upper,
                    )
                )
            evaluated_positions += 1
            if support_position is None:
                rejection_counts["support_region_empty"] += 1
                if target_candidate:
                    continue
                break
            if contour is not None:
                from .platform_support_contour import footprint_fits
                local_point = (np.asarray(support_position[:2]) - support_obb[0]) @ support_obb[1]
                if not footprint_fits(contour, local_point, min_offset, max_offset, edge_margin):
                    rejection_counts["support_region_empty"] += 1
                    continue
            if not self._placement_geometry_valid(spec, quaternion, support_position):
                rejection_counts["support_region_empty"] += 1
                continue
            if not circle_separated(
                support_position[:2],
                radius,
                occupied,
                clearance=pairwise_clearance,
            ):
                rejection_counts["occupied_clearance"] += 1
                continue
            if not circle_separated(
                support_position[:2],
                radius,
                protected,
                clearance=pairwise_clearance,
            ):
                rejection_counts["target_clearance"] += 1
                continue
            if target_candidate and not self._target_candidate_within_pair_zone(
                support_position,
                protected=protected,
                pair_constraints=pair_constraints,
            ):
                rejection_counts["target_pair_too_far"] += 1
                continue
            stand_reachable = False
            if target_candidate:
                self._last_target_candidate_access_check = None
                stand_reachable = self._target_candidate_support_reachable(
                    support_position,
                    robot_xy=robot_xy,
                    placement_mode=platform_prim_path,
                    deadline=deadline,
                )
                if not stand_reachable:
                    rejection_counts["target_stand_unreachable"] += 1
                    check = self._last_target_candidate_access_check or {}
                    stage = check.get("stage", "unrecorded")
                    stand_failure_stages[stage] = stand_failure_stages.get(stage, 0) + 1
                    route_reason = check.get("route_reason")
                    if route_reason is not None:
                        route_failure_reasons[route_reason] = route_failure_reasons.get(route_reason, 0) + 1
                    stand_failures_at_deadline += int(check.get("deadline_reached", False))
                    # Preserve enough same-proposal geometry to inspect reset
                    # failures in 3D. These are proposed placements, not a
                    # settled physics snapshot or an executed robot pose.
                    if len(rejected_access_candidates) < 4:
                        rejected_access_candidates.append({
                            "support_position": [float(v) for v in support_position],
                            "object_quaternion": [float(v) for v in quaternion],
                            "robot_xy": None if robot_xy is None else
                                [float(v) for v in robot_xy[:2]],
                            "access_check": deepcopy(check),
                            # Other stages may leave an earlier route in task_info.
                            "route": deepcopy(self.task_info.get(
                                "no_far_spawn_wall_route_last"))
                                if stage == "route_gate" else None,
                            "scope": "rejected placement proposal; not settled or executed",
                        })
                    if self._requires_candidate_access():
                        continue
                candidate_nav_route = (
                    deepcopy(self._last_target_candidate_nav_route)
                    if stand_reachable else None
                )
            else:
                candidate_nav_route = None
            position = self._object_spawn_position_on_surface(
                support_position,
                spec,
                quaternion,
                platform_spec=platform_spec,
            )
            if target_candidate and isinstance(
                getattr(self, "task_info", None), dict
            ):
                side = self._access_side()
                if side is not None:
                    self.task_info.setdefault("target_candidate_access_sides", {})[str(spec.prim_path)] = side
                if candidate_nav_route is not None:
                    self.task_info.setdefault(
                        "target_candidate_nav_routes", {}
                    )[str(spec.prim_path)] = candidate_nav_route
                self.task_info.setdefault(
                    "target_candidate_placement_validation", []
                ).append(
                    {
                        "object_id": spec.object_id,
                        "prim_path": spec.prim_path,
                        "source": "v0.5_target_access_region_and_stand_gate",
                        "support_position": [
                            float(value) for value in support_position
                        ],
                        "access_aligned_quaternion": True,
                        "stand_reachable": bool(stand_reachable),
                        "sampling_attempts": int(attempt_index + 1),
                        "effective_pair_clearance_m": pairwise_clearance,
                        "effective_pair_min_separation_m": (
                            float(pair_constraints[1])
                            if pair_constraints is not None
                            else None
                        ),
                        "effective_pair_max_separation_m": (
                            float(pair_constraints[2])
                            if pair_constraints is not None
                            else None
                        ),
                        "effective_platform_edge_margin_m": edge_margin,
                        "rejection_counts": dict(rejection_counts),
                    }
                )
            occupied.append((position[:2], radius))
            return ClutterObjectPlacement(
                spec=spec,
                support_platform_prim_path=platform_prim_path,
                role=role,
                position=tuple(float(value) for value in position),
                quaternion_xyzw=tuple(float(value) for value in quaternion),
                footprint_radius=radius,
            )
        record_failed_search("candidate_or_attempt_limit")
        raise RuntimeError(
            f"Unable to place clutter object {spec.object_id} on "
            f"{platform_prim_path}; rejection_counts={rejection_counts}"
        )

    def _structured_target_support_position(
        self,
        *,
        support_obb: tuple[np.ndarray, np.ndarray, np.ndarray],
        surface_z: float,
        footprint_min_offset_xy: Sequence[float],
        footprint_max_offset_xy: Sequence[float],
        edge_margin: float,
        local_lower_xy: Sequence[float] | None,
        local_upper_xy: Sequence[float] | None,
        protected: Sequence[tuple[Any, float]],
        candidate_radius: float,
        attempt_index: int,
        robot_xy: Sequence[float],
        pair_constraints: tuple[float, float, float] | None = None,
    ) -> list[float] | None:
        """Generate a bounded B candidate around A instead of blind rejection."""

        center_xy, axes, half_extents = support_obb
        half = np.asarray(half_extents, dtype=float)
        minimum = np.asarray(footprint_min_offset_xy, dtype=float)
        maximum = np.asarray(footprint_max_offset_xy, dtype=float)
        lower = -half + float(edge_margin) - minimum
        upper = half - float(edge_margin) - maximum
        if local_lower_xy is not None:
            lower = np.maximum(lower, np.asarray(local_lower_xy, dtype=float))
        if local_upper_xy is not None:
            upper = np.minimum(upper, np.asarray(local_upper_xy, dtype=float))
        if np.any(upper < lower):
            return None

        anchor_position, anchor_radius = protected[0]
        anchor_local = np.asarray(axes, dtype=float).T @ (
            np.asarray(anchor_position[:2], dtype=float)
            - np.asarray(center_xy, dtype=float)
        )
        if pair_constraints is None:
            min_distance = (
                float(candidate_radius)
                + float(anchor_radius)
                + float(self.config.clutter_target_clearance)
            )
            min_distance = max(
                min_distance,
                float(self.config.clutter_target_pair_min_separation),
            )
            max_distance = float(self.config.clutter_target_pair_max_separation)
            if max_distance <= 0.0:
                max_distance = min_distance + 0.20
        else:
            _clearance, min_distance, max_distance = pair_constraints
        if min_distance > max_distance + 1e-9:
            return None

        if getattr(self, "_active_platform_access_axis", None) is not None:
            # A one-sided wall platform has a meaningful lateral axis.  Put B
            # deterministically in the lane opposite A and keep the same
            # access depth, with small depth offsets only as fallbacks.  This
            # avoids wasting attempts on the occupied lane or diagonal moves
            # that leave v0.5's reachable wall-access band.
            access_axis = int(self._active_platform_access_axis)
            lateral_axis = 1 - access_axis
            distance_fractions = (0.92, 0.84, 0.76, 0.68)
            distance = max(
                min_distance,
                max_distance
                * distance_fractions[
                    (attempt_index // 4) % len(distance_fractions)
                ],
            )
            midpoint = 0.5 * float(lower[lateral_axis] + upper[lateral_axis])
            lane_sign = (
                -1.0
                if float(anchor_local[lateral_axis]) >= midpoint
                else 1.0
            )
            access_offsets = (0.0, -0.04, 0.04, 0.0)
            candidate_local = anchor_local.copy()
            candidate_local[lateral_axis] += lane_sign * float(distance)
            candidate_local[access_axis] += access_offsets[attempt_index % 4]
            candidate_local = np.clip(candidate_local, lower, upper)
        else:
            # On an open platform, keep B beside A relative to the initial
            # robot instead of sampling an arbitrary radial direction.  This
            # preserves A's v0.5 access depth and gives both roles comparable
            # stand geometry from the same placement.
            robot_local = np.asarray(axes, dtype=float).T @ (
                np.asarray(robot_xy[:2], dtype=float)
                - np.asarray(center_xy, dtype=float)
            )
            toward_robot = robot_local - anchor_local
            toward_norm = float(np.linalg.norm(toward_robot))
            if toward_norm <= 1e-9:
                toward_robot = np.asarray([1.0, 0.0], dtype=float)
            else:
                toward_robot = toward_robot / toward_norm
            lateral = np.asarray(
                [-toward_robot[1], toward_robot[0]], dtype=float
            )
            distance_fractions = (0.90, 0.80, 1.0, 0.70)
            distance = min_distance + (
                max_distance - min_distance
            ) * distance_fractions[
                (attempt_index // 2) % len(distance_fractions)
            ]
            side_sign = 1.0 if attempt_index % 2 == 0 else -1.0
            depth_offsets = (0.0, -0.03, 0.03, 0.0)
            depth_offset = depth_offsets[
                (attempt_index // 8) % len(depth_offsets)
            ]
            candidate_local = np.clip(
                anchor_local
                + side_sign * lateral * float(distance)
                + toward_robot * float(depth_offset),
                lower,
                upper,
            )
        pair_distance = float(np.linalg.norm(candidate_local - anchor_local))
        if not (
            min_distance - 1e-9
            <= pair_distance
            <= max_distance + 1e-9
        ):
            # Clipping a nominal lateral offset at a support boundary can make
            # it shorter than the requested pair clearance even though a
            # diagonal point in the same admissible rectangle is valid. Search
            # that small 2-D box deterministically before rejecting the asset.
            # This is geometry completion, not random retry: every returned
            # point still passes the normal circle and stand-reachability gates.
            midpoint = 0.5 * (lower + upper)
            values_by_axis = []
            for axis_index in range(2):
                raw_values = [
                    float(lower[axis_index]),
                    float(upper[axis_index]),
                    float(midpoint[axis_index]),
                    float(
                        np.clip(
                            anchor_local[axis_index],
                            lower[axis_index],
                            upper[axis_index],
                        )
                    ),
                    float(
                        np.clip(
                            anchor_local[axis_index] - min_distance,
                            lower[axis_index],
                            upper[axis_index],
                        )
                    ),
                    float(
                        np.clip(
                            anchor_local[axis_index] + min_distance,
                            lower[axis_index],
                            upper[axis_index],
                        )
                    ),
                    float(
                        np.clip(
                            anchor_local[axis_index] - max_distance,
                            lower[axis_index],
                            upper[axis_index],
                        )
                    ),
                    float(
                        np.clip(
                            anchor_local[axis_index] + max_distance,
                            lower[axis_index],
                            upper[axis_index],
                        )
                    ),
                ]
                # Include a small deterministic edge grid so a clipped
                # lateral circle can be completed near its analytic boundary,
                # instead of jumping to a distant corner/depth lane.
                raw_values.extend(
                    float(value)
                    for value in np.linspace(
                        lower[axis_index], upper[axis_index], 17
                    )
                )
                values_by_axis.append(
                    tuple(dict.fromkeys(round(value, 12) for value in raw_values))
                )
            fallback_candidates: list[tuple[tuple[float, ...], np.ndarray]] = []
            candidate_points = [
                np.asarray([first, second], dtype=float)
                for first in values_by_axis[0]
                for second in values_by_axis[1]
            ]
            # Sample the exact admissible separation circles as well as the
            # rectangle grid.  Circle points avoid quantisation forcing an
            # otherwise lateral target into a substantially different depth.
            for distance_value in (
                min_distance,
                0.5 * (min_distance + max_distance),
                max_distance,
            ):
                for angle in np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False):
                    point = anchor_local + float(distance_value) * np.asarray(
                        [np.cos(angle), np.sin(angle)], dtype=float
                    )
                    if bool(np.all(point >= lower) and np.all(point <= upper)):
                        candidate_points.append(point)
            for fallback in candidate_points:
                distance = float(np.linalg.norm(fallback - anchor_local))
                if not (
                    min_distance - 1e-9
                    <= distance
                    <= max_distance + 1e-9
                ):
                    continue
                if getattr(self, "_active_platform_access_axis", None) is not None:
                    access_axis = int(self._active_platform_access_axis)
                    lateral_axis = 1 - access_axis
                    desired_sign = (
                        -1.0
                        if float(anchor_local[lateral_axis])
                        >= float(midpoint[lateral_axis])
                        else 1.0
                    )
                    lateral_delta = float(
                        fallback[lateral_axis] - anchor_local[lateral_axis]
                    )
                    wrong_lane = float(lateral_delta * desired_sign <= 0.0)
                    score = (
                        wrong_lane,
                        abs(
                            float(
                                fallback[access_axis]
                                - anchor_local[access_axis]
                            )
                        ),
                        abs(distance - 0.5 * (min_distance + max_distance)),
                        float(fallback[0]),
                        float(fallback[1]),
                    )
                else:
                    displacement = fallback - anchor_local
                    # The first target already has a validated v0.5 access
                    # depth.  Prefer a lateral B candidate at that same depth;
                    # moving behind/across the platform was the main source of
                    # counterfactual projection-safe goal loss.
                    access_depth_shift = abs(
                        float(np.dot(displacement, toward_robot))
                    )
                    score = (
                        access_depth_shift,
                        abs(distance - 0.5 * (min_distance + max_distance)),
                        float(fallback[0]),
                        float(fallback[1]),
                    )
                fallback_candidates.append((score, fallback))
            if not fallback_candidates:
                return None
            fallback_candidates.sort(key=lambda item: item[0])
            candidate_local = fallback_candidates[
                int(attempt_index) % len(fallback_candidates)
            ][1]
        candidate_world = np.asarray(center_xy, dtype=float) + np.asarray(
            axes, dtype=float
        ) @ candidate_local
        return [
            float(candidate_world[0]),
            float(candidate_world[1]),
            float(surface_z),
        ]

    def _target_candidate_within_pair_zone(
        self,
        support_position: Sequence[float],
        *,
        protected: Sequence[tuple[Any, float]],
        pair_constraints: tuple[float, float, float] | None = None,
    ) -> bool:
        if pair_constraints is None:
            min_separation = float(
                self.config.clutter_target_pair_min_separation
            )
            max_separation = float(
                self.config.clutter_target_pair_max_separation
            )
        else:
            _clearance, min_separation, max_separation = pair_constraints
        if not protected:
            return True
        candidate_xy = np.asarray(support_position[:2], dtype=float)
        distances = (
            float(
                np.linalg.norm(
                    candidate_xy - np.asarray(position[:2], dtype=float)
                )
            )
            for position, _radius in protected
        )
        return any(
            distance >= min_separation - 1e-9
            and (
                max_separation <= 0.0
                or distance <= max_separation + 1e-9
            )
            for distance in distances
        )

    def _target_candidate_local_bounds(
        self,
        support_obb: tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        platform_prim_path: str,
        target_candidate: bool,
        footprint_min_offset_xy: Sequence[float],
        footprint_max_offset_xy: Sequence[float],
        edge_margin: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the safe target-access region for an additional target.

        Same-platform objects are instruction targets, not ordinary visual
        clutter.  On a one-sided platform both A and B therefore use the exact
        Pick v0.5 access-depth range. Multi-target layouts can use the full
        lateral support span; legacy pairs retain their central lateral band.
        Every sampled position still passes stand and route validation.
        """

        if (
            not target_candidate
            or getattr(self, "_active_platform_spec", None) is None
            or str(platform_prim_path)
            != str(self._active_platform_spec.prim_path)
            or getattr(self, "_active_platform_access_axis", None) is None
        ):
            return None, None

        axis = int(self._active_platform_access_axis)
        half_extents = np.asarray(support_obb[2], dtype=float)
        footprint_min = np.asarray(footprint_min_offset_xy, dtype=float)
        footprint_max = np.asarray(footprint_max_offset_xy, dtype=float)
        safe_lower = -half_extents + float(edge_margin) - footprint_min
        safe_upper = half_extents - float(edge_margin) - footprint_max
        if np.any(safe_upper < safe_lower):
            return np.ones(2, dtype=float), -np.ones(2, dtype=float)

        lower = np.full(2, -np.inf, dtype=float)
        upper = np.full(2, np.inf, dtype=float)
        desired_access_lower, desired_access_upper = (
            self._signed_wall_target_access_range(float(half_extents[axis]))
        )
        # v0.5 samples an access-biased body origin first, then clamps it for
        # the selected object's footprint.  Clipping both ends reproduces that
        # ordering; directly intersecting the two ranges incorrectly rejects
        # every deep object on a shallow table.
        lower[axis] = float(
            np.clip(desired_access_lower, safe_lower[axis], safe_upper[axis])
        )
        upper[axis] = float(
            np.clip(desired_access_upper, safe_lower[axis], safe_upper[axis])
        )

        lateral_axis = 1 - axis
        if self.multi_target_assignment_enabled:
            # The central band biases a single target toward the initial
            # robot stand. It is not a geometric capacity limit: subsequent
            # targets have their own validated stands and routes.
            lower[lateral_axis] = safe_lower[lateral_axis]
            upper[lateral_axis] = safe_upper[lateral_axis]
            return lower, upper
        lateral_half = float(half_extents[lateral_axis])
        # Use the same geometry-adaptive margin that produced ``safe_lower`` /
        # ``safe_upper`` above.  Reintroducing the inherited fixed furniture
        # margin here collapses the lateral lane on small, otherwise valid
        # bedside tables and makes every B placement report
        # ``support_region_empty``.
        margin = max(0.0, float(edge_margin))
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
        lower[lateral_axis] = float(
            np.clip(-lateral_limit, safe_lower[lateral_axis], safe_upper[lateral_axis])
        )
        upper[lateral_axis] = float(
            np.clip(lateral_limit, safe_lower[lateral_axis], safe_upper[lateral_axis])
        )
        return lower, upper

    def _primary_placement_surface_margin(self):
        return max(0.0, float(self.config.furniture_surface_margin))

    def _primary_target_support_valid_for_layout(
        self, support_position, *, robot_xy, placement_mode: str,
    ) -> bool:
        """Allow composed tasks to validate the final adjusted primary point."""
        return True

    def _target_candidate_support_reachable(
        self,
        support_position: Sequence[float],
        *,
        robot_xy: Sequence[float] | None,
        placement_mode: str,
        deadline: float | None = None,
    ) -> bool:
        """Require a v0.5 stand and a route from the shared paired start."""

        self._last_target_candidate_nav_route = None
        self._last_target_candidate_access_check = None

        def finish(ok, stage, *, checked_deadline=deadline):
            # Deadline is an independent observation: a gate failure at the
            # deadline does not prove that time alone caused the rejection.
            self._last_target_candidate_access_check = {
                "ok": bool(ok), "stage": stage,
                "deadline_reached": checked_deadline is not None
                and time.monotonic() >= float(checked_deadline),
            }
            return bool(ok)

        if getattr(self, "_active_platform_obb", None) is None:
            return finish(True, "no_platform_gate")
        position = [float(value) for value in support_position]
        coarse_ok: bool
        synthetic_open_access = bool(
            isinstance(getattr(self, "task_info", None), dict)
            and "clutter_open_platform_edge_access" in self.task_info
        )
        if (
            getattr(self, "_active_platform_access_axis", None) is not None
            and not synthetic_open_access
        ):
            coarse_ok = bool(
                self._target_support_on_active_platform_access_side(
                    position,
                    placement_mode=str(placement_mode),
                )
                and self._target_support_graspable_from_wall_access(
                    position,
                    placement_mode=str(placement_mode),
                    deadline=deadline,
                )
            )
        else:
            robot = (
                None
                if robot_xy is None
                else np.asarray(robot_xy, dtype=float)[:2]
            )
            coarse_ok = bool(
                self._target_support_graspable_from_open_access(
                    position,
                    robot_xy=robot,
                    placement_mode=str(placement_mode),
                    deadline=deadline,
                )
            )
        if not coarse_ok or robot_xy is None:
            return finish(coarse_ok, "stand_gate")
        pair_route_validation = self._target_candidate_local_route_validation_enabled()
        if not pair_route_validation:
            return finish(True, "route_gate_disabled")
        if deadline is not None and time.monotonic() >= float(deadline):
            return finish(False, "deadline_before_route")

        # The local stand gate above does not prove that the frozen A/B robot
        # start can reach that stand.  Validate the same closed-footprint path
        # and rectangular swept projection used by the inherited v0.5 reset.
        # Preserve A's route while probing B; a successful B route is stored by
        # prim path and restored when the counterfactual snapshot is replayed.
        previous_goal = deepcopy(self._validated_nav_goal_xy)
        previous_path = deepcopy(self._validated_nav_path_xy)
        try:
            route_deadline = (
                float(deadline)
                if deadline is not None
                else time.monotonic()
                + max(0.0, float(self.config.clutter_reset_target_pair_timeout_s))
            )
            route_info = getattr(self, "task_info", {})
            route_info.pop("no_far_spawn_wall_route_last", None)
            route_ok = self._no_far_spawn_access_route_ok(
                robot_xy=np.asarray(robot_xy, dtype=float)[:2],
                target_xy=np.asarray(position[:2], dtype=float),
                placement_mode=str(placement_mode),
                deadline=route_deadline,
            )
            if route_ok and self._validated_nav_path_xy is not None:
                self._last_target_candidate_nav_route = {
                    "goal_xy": deepcopy(self._validated_nav_goal_xy),
                    "path_xy": deepcopy(self._validated_nav_path_xy),
                    "source": "v0.5_closed_footprint_route_validation",
                }
            result = finish(route_ok, "route_gate", checked_deadline=route_deadline)
            route_detail = route_info.get("no_far_spawn_wall_route_last") or {}
            if not route_ok and route_detail.get("reason"):
                self._last_target_candidate_access_check["route_reason"] = route_detail["reason"]
            return result
        finally:
            self._validated_nav_goal_xy = previous_goal
            self._validated_nav_path_xy = previous_path

    def _target_candidate_local_route_validation_enabled(self) -> bool:
        return bool(
            getattr(
                self.config,
                "clutter_reset_target_pair_route_validation",
                getattr(
                    self.config,
                    "clutter_reset_full_nav_path_validation",
                    True,
                ),
            )
        )

    def _place_additional_episode_entities(self, simulator: Any) -> None:
        # A same-platform object can become the target in the paired replay.
        # Give every candidate identical target-grade contact parameters before
        # the initial snapshot is captured; model parameters are not part of a
        # MuJoCo data-only snapshot.
        candidate_target_prims = [
            str(self._target_prim_path),
            *[
                str(placement.spec.prim_path)
                for placement in self._clutter_object_placements
                if placement.role == _ROLE_TARGET_DISTRACTOR
            ],
        ]
        self._target_contact_params.apply_to_targets(
            simulator,
            candidate_target_prims,
        )
        self.task_info["target_candidate_contact_params"] = {
            "mode": "atomic_multi_target",
            "prim_paths": list(dict.fromkeys(candidate_target_prims)),
        }
        origin = np.asarray(self.config.clutter_object_offstage_origin, dtype=float)
        spacing = float(self.config.clutter_object_offstage_spacing)
        placement_by_prim = {
            placement.spec.prim_path: placement
            for placement in self._clutter_object_placements
        }
        scene_objects = [*self._object_specs, *getattr(self.config, "external_object_specs", [])]
        for index, spec in enumerate(scene_objects):
            if spec.prim_path == self._target_prim_path:
                continue
            placement = placement_by_prim.get(spec.prim_path)
            if placement is not None:
                pose = [*placement.position, *placement.quaternion_xyzw]
            else:
                pose = [
                    float(origin[0] + spacing * (index % 32)),
                    float(origin[1] + spacing * (index // 32)),
                    float(origin[2]),
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ]
            simulator.get_object(spec.prim_path).set_world_pose(pose)

        # Validate before the parent emits episode_init. Retrying after that
        # write would leave a stale layout identity at the start of the metric.
        if self.config.initial_robot_contact_validation:
            self._validate_initial_robot_contacts(self._bound_env)

    def _install_target_assignment_metadata(
        self,
        *,
        assignment_index: int,
        candidate_prim_paths: list[str],
        group_id: str,
        paired_target_episode_id: Any = None,
    ) -> None:
        valid_count = (2 <= len(candidate_prim_paths) <= 6
                       if self.multi_target_assignment_enabled else len(candidate_prim_paths) == 2)
        if not valid_count or len(set(candidate_prim_paths)) != len(candidate_prim_paths):
            raise RuntimeError(
                "Target-assignment groups require exactly two candidate prims"
            )
        candidate_specs = [
            self._spec_by_prim[str(prim_path)]
            for prim_path in candidate_prim_paths
        ]
        positions_by_prim: dict[str, np.ndarray] = {
            str(self._target_prim_path): np.asarray(
                self.task_info.get("target_pos", [0.0, 0.0, 0.0]),
                dtype=float,
            )
        }
        positions_by_prim.update(
            {
                str(item.spec.prim_path): np.asarray(item.position, dtype=float)
                for item in self._clutter_object_placements
            }
        )
        robot_xy = np.asarray(
            self.task_info.get("robot_spawn_xy", [0.0, 0.0]), dtype=float
        )[:2]
        ease_scores = {
            prim_path: float(
                np.linalg.norm(positions_by_prim[prim_path][:2] - robot_xy)
            )
            for prim_path in candidate_prim_paths
        }
        ease_order = sorted(
            candidate_prim_paths,
            key=lambda prim_path: (ease_scores[prim_path], prim_path),
        )
        current_rank = ease_order.index(str(self._target_prim_path))
        candidate_object_ids = [spec.object_id for spec in candidate_specs]
        current_object_id = self._spec_by_prim[
            self._target_prim_path
        ].object_id
        counterfactual_object_id = next(
            object_id
            for object_id in candidate_object_ids
            if object_id != current_object_id
        )
        self.task_info.update(
            {
                "target_assignment_retention_policy": self.config.target_assignment_retention_policy,
                "target_assignment_group_id": str(group_id),
                "target_candidate_prim_paths": list(candidate_prim_paths),
                "target_candidate_object_ids": candidate_object_ids,
                "target_assignment_index": int(assignment_index),
                "counterfactual_target_object_id": (
                    None if self.multi_target_assignment_enabled else counterfactual_object_id
                ),
                "counterfactual_target_object_ids": [
                    item for item in candidate_object_ids if item != current_object_id
                ],
                "target_assignment_candidate_count": len(candidate_object_ids),
                "target_assignment_min_successes": (
                    2 if self.multi_target_assignment_enabled else None
                ),
                "paired_target_episode_id": paired_target_episode_id,
                "target_ease_metric": "initial_planar_distance_to_robot",
                "target_ease_scores_m": {
                    self._spec_by_prim[prim_path].object_id: ease_scores[
                        prim_path
                    ]
                    for prim_path in candidate_prim_paths
                },
                "target_ease_rank": int(current_rank),
                "target_is_easiest_object": current_rank == 0,
                # Completeness is established from accepted outcome events,
                # never optimistically in an episode-init record.
                "target_assignment_group_complete": False,
            }
        )

    def _ensure_clean_target_assignment_metadata(self) -> None:
        if not self.target_assignment_pairing_enabled:
            return
        if "target_assignment_group_id" in self.task_info:
            return
        same_platform = [
            item
            for item in self._clutter_object_placements
            if item.role == _ROLE_TARGET_DISTRACTOR
        ]
        if not same_platform:
            raise RuntimeError(
                "Target assignment pairing has no same-platform candidate"
            )
        counterparts = (same_platform if self.multi_target_assignment_enabled else [
            same_platform[int(self._rng.integers(0, len(same_platform)))]
        ])
        group_id = str(
            getattr(self, "_episode_id", None)
            or self.task_info.get("layout_id")
        )
        self._install_target_assignment_metadata(
            assignment_index=0,
            candidate_prim_paths=[
                str(self._target_prim_path),
                *(str(item.spec.prim_path) for item in counterparts),
            ],
            group_id=group_id,
        )

    def _requires_unique_classes_on_support(self, support_prim: str) -> bool:
        return True

    def _annotation_clutter_placements(self):
        return self._clutter_object_placements

    def _refresh_episode_annotations(self) -> None:
        super()._refresh_episode_annotations()
        target_spec = self._spec_by_prim[self._target_prim_path]
        target_platform_prim = str(self.task_info["target_placement_mode"])
        target_payload = self._object_payload(target_spec, is_target=True)
        target_payload.update(
            {
                "role": _ROLE_TARGET,
                "support_platform_prim_path": target_platform_prim,
                "initial_position": list(self.task_info.get("target_pos", [])),
                "initial_quaternion_xyzw": list(
                    self.task_info.get("target_quat_xyzw", [])
                ),
            }
        )
        object_payloads = [target_payload]
        for placement in self._annotation_clutter_placements():
            payload = self._object_payload(placement.spec, is_target=False)
            payload.update(
                {
                    "role": placement.role,
                    "support_platform_prim_path": (
                        placement.support_platform_prim_path
                    ),
                    "initial_position": list(placement.position),
                    "initial_quaternion_xyzw": list(placement.quaternion_xyzw),
                    "footprint_radius": float(placement.footprint_radius),
                }
            )
            object_payloads.append(payload)

        objects_by_support: dict[str, list[dict[str, Any]]] = {}
        for payload in object_payloads:
            support_prim = str(payload.get("support_platform_prim_path") or "")
            objects_by_support.setdefault(support_prim, []).append(payload)
        duplicate_groups_by_support: dict[str, list[str]] = {}
        for support_prim, payloads in objects_by_support.items():
            groups = [
                str(item.get("visual_confusion_group") or "unclassified")
                for item in payloads
            ]
            duplicate_groups = sorted(
                group for group in set(groups) if groups.count(group) > 1
            )
            if duplicate_groups and self._requires_unique_classes_on_support(support_prim):
                duplicate_groups_by_support[support_prim] = duplicate_groups
        if duplicate_groups_by_support:
            self.task_info["instruction_class_uniqueness_failed"] = True
            self.task_info[
                "instruction_class_duplicate_groups_by_support"
            ] = duplicate_groups_by_support
            raise RuntimeError(
                "pick_v0.6 per-platform visual classes are not unique: "
                f"{duplicate_groups_by_support}"
            )

        target_taxonomy = target_spec.instruction_taxonomy
        target_candidates = [
            item
            for item in objects_by_support.get(target_platform_prim, [])
            if str(item.get("instruction_class")) == target_taxonomy.class_id
        ]
        if len(target_candidates) != 1 or not bool(
            target_candidates[0].get("is_target", False)
        ):
            self.task_info["instruction_class_uniqueness_failed"] = True
            raise RuntimeError(
                "pick_v0.6 target instruction class does not uniquely identify "
                f"the target on {target_platform_prim}: "
                f"class={target_taxonomy.class_id}, matches="
                f"{[item.get('object_id') for item in target_candidates]}"
            )
        platform_payloads: list[dict[str, Any]] = []
        active_payload = dict(self._platform_payload(self._active_platform_spec) or {})
        active_payload.update(
            {
                "role": "target_support",
                "pose_7d": self._target_platform_pose_7d,
            }
        )
        platform_payloads.append(active_payload)
        context_by_prim = {
            item.prim_path: item for item in self._context_platform_placements
        }
        for spec in self._context_platform_specs:
            payload = dict(self._platform_payload(spec) or {})
            placement = context_by_prim.get(spec.prim_path)
            payload.update(
                {
                    "role": "context",
                    "pose_7d": list(placement.pose_7d) if placement else None,
                }
            )
            platform_payloads.append(payload)

        try:
            grounding = class_unique_grounding(
                objects=object_payloads,
                target_object_id=target_spec.object_id,
                active_platform=active_payload,
                platforms=platform_payloads,
            )
        except ValueError as exc:
            self.task_info["instruction_class_uniqueness_failed"] = True
            raise RuntimeError(str(exc)) from exc
        platform_name = grounding["platform_name"]
        platform_name_zh = {
            "coffee table": "茶几", "round wooden table": "圆木桌",
            "round side table": "圆边桌", "side table": "边桌",
            "long table": "长桌", "nightstand": "床头柜",
        }.get(platform_name, platform_name)
        instruction = f"pick up the {target_taxonomy.name_en} on the {platform_name}"
        instruction_zh = f"抓取{platform_name_zh}上的{target_taxonomy.name_zh}"
        instruction_annotation = {
            "version": V0_6_INSTRUCTION_ANNOTATION_VERSION, **grounding,
            "instruction": instruction, "instruction_zh": instruction_zh,
            "target_object_id": target_spec.object_id,
        }

        layout_core = {
            "target_object_prim_path": self._target_prim_path,
            "target_platform_prim_path": target_platform_prim,
            "platforms": platform_payloads,
            "objects": object_payloads,
        }
        # Hash only logical identities and poses. Asset catalog paths may be
        # absolute and therefore differ between local and remote machines.
        layout_identity = {
            "target_platform_prim_path": target_platform_prim,
            "platforms": [
                {
                    "platform_id": item.get("platform_id"),
                    "prim_path": item.get("prim_path"),
                    "role": item.get("role"),
                    "pose_7d": item.get("pose_7d"),
                }
                for item in platform_payloads
            ],
            "objects": sorted(
                [
                {
                    "object_id": item.get("object_id"),
                    "prim_path": item.get("prim_path"),
                    "role": (
                        "support_object"
                        if item.get("support_platform_prim_path")
                        == target_platform_prim
                        else item.get("role")
                    ),
                    "support_platform_prim_path": item.get(
                        "support_platform_prim_path"
                    ),
                    "initial_position": item.get("initial_position"),
                    "initial_quaternion_xyzw": item.get(
                        "initial_quaternion_xyzw"
                    ),
                }
                for item in object_payloads
                ],
                key=lambda item: str(item.get("object_id")),
            ),
        }
        if hasattr(self, "_scene_cleanup_runtime"):
            layout_identity["scene_variant_id"] = self._scene_cleanup_runtime.metadata()["variant_id"]
        layout_json = json.dumps(layout_identity, sort_keys=True, default=str)
        layout_id = hashlib.sha256(layout_json.encode("utf-8")).hexdigest()[:16]
        self._episode_layout = {"layout_id": layout_id, **layout_core}
        distractors = [item for item in object_payloads if not item["is_target"]]
        self.task_info.update(
            {
                "task_version": ("pick_v0.6.8" if self.multi_target_assignment_enabled else
                                 "pick_v0.6.7" if shared_pick_release(self.config) else "pick_v0.6"),
                "objects": object_payloads,
                "platforms": platform_payloads,
                "episode_layout": self._episode_layout,
                "layout_id": layout_id,
                "language_instruction": instruction,
                "language_instruction_zh": instruction_zh,
                "instruction_annotation": instruction_annotation,
                "instruction_class_uniqueness_failed": False,
                "distractor_object_id": (
                    distractors[0]["object_id"] if distractors else None
                ),
                "distractor_object_ids": [
                    item["object_id"] for item in distractors
                ],
                "distractor_prim_paths": [item["prim_path"] for item in distractors],
                "context_platforms": platform_payloads[1:],
            }
        )
        self.metadata["description"] = instruction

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
        snapshot = obs.get("snapshot") if isinstance(obs, dict) else None
        self._record_right_arm_command_tracking(snapshot, info, action)
        reward_value, terminated_value, truncated_value = super().on_step(
            obs,
            info,
            action=action,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        if self._clutter_object_placements:
            contact_failure = self._clutter_contact_failure(info)
            if contact_failure is not None:
                failure_reason, placement, contact_pair = contact_failure
                self.task_info["distractor_collision"] = True
                self.task_info["distractor_collision_pair"] = list(contact_pair)
                self.task_info["distractor_failure_prim_path"] = (
                    placement.spec.prim_path if placement is not None else None
                )
                self.task_info["distractor_support_platform_prim_path"] = (
                    placement.support_platform_prim_path
                    if placement is not None
                    else None
                )
                # Evaluation may record incidental contact without ending the
                # rollout; collection retains its strict contact rejection.
                if (failure_reason != "distractor_unexpected_contact"
                        or getattr(self.config, "fail_on_distractor_contact", True)):
                    self.task_info["failure_reason"] = failure_reason
                    self.task_info["success"] = False
                    return min(float(reward_value), -1.0), False, True

        if snapshot is None or not self._clutter_object_placements:
            return reward_value, terminated_value, truncated_value

        if (
            not self._clutter_settled_reference
            and bool(self.task_info.get("target_ready", False))
        ):
            support_failure = self._capture_clutter_settled_reference(snapshot)
            if support_failure is not None:
                self.task_info["distractor_fell_off_platform"] = True
                self.task_info["distractor_failure_prim_path"] = support_failure
                self.task_info["failure_reason"] = "distractor_fell_off_platform"
                self.task_info["success"] = False
                return min(float(reward_value), -1.0), False, True

        if self._clutter_settled_reference:
            failure_reason, failure_prim = self._clutter_motion_failure(snapshot)
            if failure_reason is not None:
                self.task_info[failure_reason] = True
                self.task_info["distractor_failure_prim_path"] = failure_prim
                self.task_info["failure_reason"] = failure_reason
                self.task_info["success"] = False
                return min(float(reward_value), -1.0), False, True
        return reward_value, terminated_value, truncated_value

    def _record_right_arm_command_tracking(
        self,
        snapshot: Any,
        info: dict[str, Any],
        action: Any,
    ) -> None:
        """Record command-vs-physics arm error around the grasp endpoint."""

        if snapshot is None or action is None:
            return
        metadata = getattr(action, "metadata", None)
        phase = metadata.get("phase") if isinstance(metadata, dict) else None
        if phase not in {"pregrasp", "grasp", "grasp_settle", "gripper_close"}:
            return
        command = getattr(action, "command", None)
        command_states = (
            command.get("joint_states", []) if isinstance(command, dict) else []
        )
        robot_prim_path = str(info.get("robot_prim_path", "/World/robot"))
        commanded = {}
        for command_state in command_states:
            if str(getattr(command_state, "prim_path", "")) == robot_prim_path:
                commanded.update(joint_position_map(command_state))
        actual = joint_position_map(find_joint_state(snapshot, robot_prim_path))
        errors = [
            abs(float(actual[name]) - float(commanded[name]))
            for name in commanded
            if name.startswith("right_arm_joint") and name in actual
        ]
        if not errors:
            return
        linf = float(max(errors))
        phase_metrics = self.task_info.setdefault(
            "right_arm_command_tracking_by_phase", {}
        ).setdefault(
            str(phase),
            {"samples": 0, "max_joint_error_rad": 0.0},
        )
        phase_metrics["samples"] = int(phase_metrics["samples"]) + 1
        phase_metrics["latest_joint_error_rad"] = linf
        phase_metrics["max_joint_error_rad"] = max(
            float(phase_metrics["max_joint_error_rad"]), linf
        )

    @staticmethod
    def _contact_name_is_under_prim(name: str, prim_path: str) -> bool:
        name = str(name or "")
        prim_path = str(prim_path or "").rstrip("/")
        return bool(
            name
            and prim_path
            and (name == prim_path or name.startswith(f"{prim_path}/"))
        )

    def _clutter_contact_failure(
        self,
        info: dict[str, Any],
    ) -> tuple[
        str,
        ClutterObjectPlacement | None,
        tuple[str, str],
    ] | None:
        """Reject every distractor contact except its assigned support."""

        try:
            simulator = info["env"]._require_simulator()
            contacts = list(simulator.get_contacts())
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.task_info["distractor_contact_query_error"] = repr(exc)
            return (
                "distractor_contact_query_failed",
                None,
                ("contact_query", type(exc).__name__),
            )

        for contact in contacts:
            pair = _contact_name_pair(contact, simulator)
            if pair is None:
                continue
            for placement in self._clutter_object_placements:
                distractor_prim = placement.spec.prim_path
                distractor_sides = [
                    self._contact_name_is_under_prim(name, distractor_prim)
                    for name in pair
                ]
                if not any(distractor_sides):
                    continue

                # Contacts between two collider children of the same rigid
                # object are internal and do not represent an external impact.
                external_names = [
                    name
                    for name, is_distractor in zip(
                        pair,
                        distractor_sides,
                        strict=True,
                    )
                    if not is_distractor
                ]
                if not external_names:
                    continue
                if self._clutter_contact_is_assigned_support(placement, external_names):
                    continue
                return "distractor_unexpected_contact", placement, pair
        return None

    def _clutter_contact_is_assigned_support(self, placement, external_names):
        if str(placement.support_platform_prim_path) == _PLACEMENT_FLOOR:
            # A floor obstacle's assigned support is the ground
            # itself, which carries no platform prim path; the ground is
            # recognised by the same naming the traversability grid uses.  A
            # contact with a table leg, a wall or the robot is still an event.
            return all(self._contact_name_is_floor(name) for name in external_names)
        return all(
            self._contact_name_is_under_prim(name, placement.support_platform_prim_path)
            for name in external_names
        )

    @staticmethod
    def _contact_name_is_floor(name: str | None) -> bool:
        """Whether a contact participant is the scene's ground surface."""
        leaf = str(name or "").rstrip("/").rsplit("/", 1)[-1].lower()
        for prefix in ("collision_", "visual_", "col_"):
            if leaf.startswith(prefix):
                leaf = leaf[len(prefix):]
                break
        return leaf.startswith(("floor", "ground"))

    def _capture_clutter_settled_reference(self, snapshot: Any) -> str | None:
        references: dict[str, list[float]] = {}
        for placement in self._clutter_object_placements:
            state = find_rigid_body_state(snapshot, placement.spec.prim_path)
            if state is None or not self._clutter_supported(placement, state):
                return placement.spec.prim_path
            references[placement.spec.prim_path] = [
                float(value) for value in state.position
            ]
        self._clutter_settled_reference = references
        self.task_info["clutter_settled_reference"] = references
        return None

    def _platform_support_contains_xy(self, platform_spec, local_xy, half_extents, tolerance):
        if self.config.multi_target_support_contour_enabled and platform_spec is not None:
            from shapely.geometry import Point
            return bool(self._placement_support_contour(platform_spec).buffer(float(tolerance)).covers(Point(local_xy)))
        return super()._platform_support_contains_xy(platform_spec, local_xy, half_extents, tolerance)

    def _floor_clutter_supported(
        self,
        placement: ClutterObjectPlacement,
        state: Any,
        support_checks: dict[str, Any],
        diagnostics: dict[str, Any],
    ) -> bool:
        """Whether a floor-supported clutter body still rests on the floor.

        The floor has no platform spec, so there is no OBB to check: support is
        the compiled bottom against the floor height the task itself uses.  A
        body that rolled onto a rug, a step or another object reads as a support
        delta outside the tolerance and fails like an object off its table.
        """
        task_info = getattr(self, "task_info", None)
        task_info = task_info if isinstance(task_info, dict) else {}
        surface_z = 0.0
        if str(task_info.get("target_placement_mode") or "") == _PLACEMENT_FLOOR:
            surface_z = float(task_info.get("target_support_z") or 0.0)
        body_position = np.asarray(state.position, dtype=float)
        body_quaternion = np.asarray(state.orientation, dtype=float)
        diagnostics.update(support="floor", surface_z=surface_z,
                           body_position=body_position.tolist())
        bottom_z = self._object_bottom_z(
            placement.spec,
            body_position,
            body_quaternion,
        )
        if bottom_z is None:
            diagnostics["status"] = "ok_no_bottom_geometry"
            support_checks[placement.spec.prim_path] = diagnostics
            return True
        diagnostics.update(
            bottom_z=float(bottom_z),
            support_z_delta=float(bottom_z) - surface_z,
            support_z_tolerance=float(
                self.config.clutter_support_z_tolerance
            ),
        )
        supported = abs(float(bottom_z) - surface_z) <= float(
            self.config.clutter_support_z_tolerance
        )
        diagnostics["status"] = "ok_floor" if supported else "outside_floor_z"
        support_checks[placement.spec.prim_path] = diagnostics
        return supported

    def _clutter_supported(
        self,
        placement: ClutterObjectPlacement,
        state: Any,
    ) -> bool:
        diagnostics: dict[str, Any] = {
            "support_platform_prim_path": (
                placement.support_platform_prim_path
            ),
        }
        task_info = getattr(self, "task_info", None)
        support_checks = (
            task_info.setdefault("clutter_support_checks", {})
            if isinstance(task_info, dict)
            else {}
        )
        if str(placement.support_platform_prim_path) == _PLACEMENT_FLOOR:
            # An obstacle under the table stands on the ground, and
            # the ground is a placement mode rather than an entry in
            # ``config.platform_specs``; without this branch every floor clutter
            # object fails as ``missing_platform_spec``.  The check is the floor
            # counterpart of the platform one: the compiled bottom sits on the
            # floor plane the task itself uses (``target_support_z``, 0.0 for a
            # floor target) within ``clutter_support_z_tolerance``.
            return self._floor_clutter_supported(
                placement, state, support_checks, diagnostics
            )
        platform_spec = self._platform_spec_by_prim.get(
            placement.support_platform_prim_path
        )
        if platform_spec is None:
            diagnostics["status"] = "missing_platform_spec"
            support_checks[placement.spec.prim_path] = diagnostics
            return False
        try:
            support_obb, surface_z = self._support_geometry(
                platform_spec,
                placement.support_platform_prim_path,
            )
        except RuntimeError as exc:
            diagnostics.update(
                status="missing_support_geometry",
                error=str(exc),
            )
            support_checks[placement.spec.prim_path] = diagnostics
            return False
        body_position = np.asarray(state.position, dtype=float)
        body_quaternion = np.asarray(state.orientation, dtype=float)
        center = body_position.copy()
        if placement.spec.geometry_center is not None:
            geometry_center = np.asarray(
                placement.spec.geometry_center,
                dtype=float,
            )
            if geometry_center.shape == (3,):
                center = center + quat_to_matrix(body_quaternion) @ geometry_center
        local_xy = support_obb[1].T @ (center[:2] - support_obb[0])
        diagnostics.update(
            body_position=body_position.tolist(),
            geometry_center_world=center.tolist(),
            support_local_xy=local_xy.tolist(),
            support_half_extents_xy=support_obb[2].tolist(),
            support_xy_tolerance=float(
                self.config.clutter_support_xy_tolerance
            ),
            surface_z=float(surface_z),
        )
        if not self._platform_support_contains_xy(
            platform_spec, local_xy, support_obb[2],
            float(self.config.clutter_support_xy_tolerance),
        ):
            diagnostics["status"] = "outside_support_xy"
            support_checks[placement.spec.prim_path] = diagnostics
            return False
        bottom_z = self._object_bottom_z(
            placement.spec,
            body_position,
            body_quaternion,
        )
        if bottom_z is None:
            diagnostics["status"] = "ok_no_bottom_geometry"
            support_checks[placement.spec.prim_path] = diagnostics
            return True
        diagnostics.update(
            bottom_z=float(bottom_z),
            support_z_delta=float(bottom_z) - float(surface_z),
            support_z_tolerance=float(
                self.config.clutter_support_z_tolerance
            ),
        )
        supported = abs(float(bottom_z) - float(surface_z)) <= float(
            self.config.clutter_support_z_tolerance
        )
        diagnostics["status"] = "ok" if supported else "outside_support_z"
        support_checks[placement.spec.prim_path] = diagnostics
        return supported

    def _clutter_motion_failure(
        self,
        snapshot: Any,
    ) -> tuple[str | None, str | None]:
        for placement in self._clutter_object_placements:
            prim_path = placement.spec.prim_path
            reference = self._clutter_settled_reference.get(prim_path)
            state = find_rigid_body_state(snapshot, prim_path)
            if reference is None or state is None:
                self.task_info["clutter_motion_failure"] = {
                    "prim_path": prim_path,
                    "reason": "state_missing",
                    "has_reference": reference is not None,
                    "has_state": state is not None,
                }
                return "distractor_state_missing", prim_path
            position = np.asarray(state.position, dtype=float)
            reference_position = np.asarray(reference, dtype=float)
            delta = position - reference_position
            lift_delta = float(delta[2])
            displacement = float(np.linalg.norm(delta))
            if position[2] > reference_position[2] + float(self.config.clutter_lift_tolerance):
                self.task_info["clutter_motion_failure"] = {
                    "prim_path": prim_path,
                    "reason": "wrong_object_lifted",
                    "reference_position": [float(v) for v in reference_position],
                    "current_position": [float(v) for v in position],
                    "delta": [float(v) for v in delta],
                    "lift_delta": lift_delta,
                    "lift_tolerance": float(self.config.clutter_lift_tolerance),
                }
                return "wrong_object_lifted", prim_path
            if displacement > float(self.config.clutter_displacement_tolerance):
                self.task_info["clutter_motion_failure"] = {
                    "prim_path": prim_path,
                    "reason": "distractor_displaced",
                    "reference_position": [float(v) for v in reference_position],
                    "current_position": [float(v) for v in position],
                    "delta": [float(v) for v in delta],
                    "displacement": displacement,
                    "displacement_tolerance": float(
                        self.config.clutter_displacement_tolerance
                    ),
                }
                if getattr(self.config, "fail_on_distractor_displacement", True):
                    return "distractor_displaced", prim_path
                # Keep diagnostics and continue scanning: another distractor
                # may have been lifted even when this one was only displaced.
                self.task_info["distractor_displaced"] = True
                self.task_info.setdefault("distractor_displacement_events", {})[
                    prim_path
                ] = dict(self.task_info["clutter_motion_failure"])
                del self.task_info["clutter_motion_failure"]
        return None, None

    def _recovery_annotation(self) -> dict[str, Any]:
        annotation = super()._recovery_annotation()
        annotation["task_version"] = "pick_v0.6"
        annotation["task_behavior_version"] = PICK_V0_5_BEHAVIOR_VERSION
        if shared_pick_release(getattr(self, "config", None)):
            annotation.update(dataset_version="v0.6.7", task_version="pick_v0.6.7",
                              task_behavior_version="pick_v0.6.7", pick_behavior_version="pick_v0.5.7")
        if self.multi_target_assignment_enabled:
            annotation.update(dataset_version="v0.6.8", task_version="pick_v0.6.8",
                              task_behavior_version="pick_v0.6.8")
        annotation["layout_id"] = self.task_info.get("layout_id")
        direction = getattr(self, "_active_platform_access_dir_xy", None)
        annotation["replay_runtime"] = {
            "active_platform_spawn_mode": getattr(self, "_active_platform_spawn_mode", "unknown"),
            "active_platform_access_dir_xy": (
                np.asarray(direction, dtype=float).tolist() if direction is not None else None),
            "active_platform_access_axis": getattr(self, "_active_platform_access_axis", None),
            "active_platform_access_sign": getattr(self, "_active_platform_access_sign", 1.0),
        }
        return annotation

    def _append_episode_init_metric(self) -> None:
        if hasattr(self, "_scene_cleanup_runtime"):
            self.task_info["scene_cleanup"] = self._scene_cleanup_runtime.metadata()
        self._ensure_clean_target_assignment_metadata()
        annotation = self._recovery_annotation()
        self.task_info.update(annotation)
        self.append_metric_line(
            {
                "event": "episode_init",
                "scene_cleanup": deepcopy(self.task_info.get("scene_cleanup")),
                "scene_id": self.task_info.get("scene_id"),
                "robot_spawn_xy": self.task_info.get("robot_spawn_xy"),
                "robot_yaw": self.task_info.get("robot_yaw"),
                "active_platform": self.task_info.get("active_platform"),
                "platforms": self.task_info.get("platforms", []),
                "target_placement_mode": self.task_info.get("target_placement_mode"),
                "target_object_id": self.task_info.get("target_object_id"),
                "objects": self.task_info.get("objects", []),
                "episode_layout": self.task_info.get("episode_layout"),
                "language_instruction": self.task_info.get("language_instruction"),
                "language_instruction_zh": self.task_info.get(
                    "language_instruction_zh"
                ),
                "instruction_annotation": self.task_info.get(
                    "instruction_annotation"
                ),
                "target_assignment_group_id": self.task_info.get(
                    "target_assignment_group_id"
                ),
                "target_candidate_object_ids": self.task_info.get(
                    "target_candidate_object_ids"
                ),
                "target_assignment_index": self.task_info.get(
                    "target_assignment_index"
                ),
                "target_access_layout": deepcopy(self.task_info.get("target_access_layout")),
                "target_candidate_access_sides": deepcopy(self.task_info.get("target_candidate_access_sides", {})),
                "target_candidate_nav_routes": deepcopy(self.task_info.get("target_candidate_nav_routes", {})),
                "target_candidate_placement_validation": deepcopy(self.task_info.get("target_candidate_placement_validation", [])),
                "target_access": self._access_side(),
                "active_platform_spawn_mode": getattr(self, "_active_platform_spawn_mode", None),
                "platform_open_operational_clearance_last": deepcopy(self.task_info.get("platform_open_operational_clearance_last")),
                "active_platform_support_obb_center_xy": self.task_info.get("active_platform_support_obb_center_xy"),
                "active_platform_support_obb_axes_xy": self.task_info.get("active_platform_support_obb_axes_xy"),
                "active_platform_support_obb_half_extents_xy": self.task_info.get("active_platform_support_obb_half_extents_xy"),
                "target_assignment_capacity": self.task_info.get("target_assignment_capacity"),
                "target_assignment_min_successes": self.task_info.get("target_assignment_min_successes"),
                "target_assignment_candidate_count": self.task_info.get("target_assignment_candidate_count"),
                "counterfactual_target_object_ids": self.task_info.get("counterfactual_target_object_ids"),
                "counterfactual_target_object_id": self.task_info.get(
                    "counterfactual_target_object_id"
                ),
                "paired_target_episode_id": self.task_info.get(
                    "paired_target_episode_id"
                ),
                "target_ease_metric": self.task_info.get(
                    "target_ease_metric"
                ),
                "target_ease_scores_m": self.task_info.get(
                    "target_ease_scores_m"
                ),
                "target_ease_rank": self.task_info.get("target_ease_rank"),
                "target_is_easiest_object": self.task_info.get(
                    "target_is_easiest_object"
                ),
                "target_assignment_retention_policy": (
                    self.config.target_assignment_retention_policy if self.target_assignment_pairing_enabled else None
                ),
                "target_assignment_group_complete": self.task_info.get(
                    "target_assignment_group_complete", False
                ),
                "used_arm": self.task_info.get("used_arm"),
                "robot_initial_distance_to_target": self.task_info.get(
                    "robot_initial_distance_to_target"
                ),
                **annotation,
            }
        )


__all__ = [
    "MomanipPickV0_6Task",
    "MomanipPickV0_6TaskConfig",
    "MomanipTargetAssignmentRequest",
]
