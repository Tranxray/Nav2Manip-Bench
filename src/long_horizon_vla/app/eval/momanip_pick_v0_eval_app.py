from __future__ import annotations


import argparse
import collections
import concurrent.futures
import contextlib
import copy
import faulthandler
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from long_horizon_vla.runtime.events import EventManager, EventScope
from long_horizon_vla.runtime.commands import JointState
from long_horizon_vla.runtime.scene_config import RenderSimulatorConfig

from long_horizon_vla.agent.action_prefix_scheduler import ActionPrefixScheduler
from long_horizon_vla.agent.momanip_delta_eef import (
    ACTION_NAMES,
    MOMANIP_COMPACT_OBSERVATION_SCHEMA,
    MOMANIP_DELTA_EEF_ACTION_SCHEMA,
    MOMANIP_OPENPI_OBSERVATION_SCHEMA,
    OPENPI_STATE_NAMES,
    STATE_NAMES,
    MomanipCompactObservationBuilder,
    MomanipDeltaEefController,
    MomanipDeltaEefControllerConfig,
)
from long_horizon_vla.agent.policy import WebsocketPolicyClient
from long_horizon_vla.app.eval.momanip_dataset_episode import (
    MomanipDatasetEpisode,
    dataset_asset_selection,
    load_dataset_episodes,
    prepare_dataset_episode,
    restore_dataset_episode,
    validate_dataset_scene_config,
)
from long_horizon_vla.app.eval.momanip_v06_eval_support import (
    MomanipPickV06ClosedLoopEvalTaskConfig,
    is_v06,
    validate_capsules,
)
from long_horizon_vla.common.momanip_galbot_assets import (
    get_momanip_galbot_asset_profile,
)
from long_horizon_vla.env.momanip_env import MomanipSceneEnv
from long_horizon_vla.utils.momanip_eval_watchdog import heartbeat
from long_horizon_vla.randomize import load_events_from_config
from long_horizon_vla.task.momanip import (
    MOMANIP_NAVMESH_OBJ_PATH,
    MOMANIP_SCENE_CONFIG_PATH,
    MOMANIP_SCENE_OBSTACLE_AABBS_PATH,
    MomanipPickV0Task,
    MomanipPickV0TaskConfig,
)
from long_horizon_vla.task.momanip.momanip_pick_v0_task import (
    CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES,
    DEFAULT_CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILE,
    MomanipPickV0ClosedLoopEvalTaskConfig,
)
from long_horizon_vla.task.momanip.momanip_pick_v0_6_task import (
    MomanipPickV0_6Task,
    MomanipPickV0_6TaskConfig,
)
from long_horizon_vla.utils.log_utils import setup_logger
from long_horizon_vla.utils.snapshot_accessors import (
    find_joint_state,
    joint_position_map,
)

logger = setup_logger(__name__, "INFO")

_VIDEO_STATUS_PANEL_HEIGHT = 116
_VIDEO_TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
_THIRD_PERSON_IMAGE_KEY = "observation.rgbs.third_view_rgb_camera"
_CLOSED_LOOP_SUCCESS_MODES = ("legacy_joint_reset", "eef_stable_hold")
_DEFAULT_RESPONSE_AVAILABLE_AFTER_STEPS = 10
_SOURCE_STATE_ALIGNMENT_ATOL = 2e-4
_INITIAL_RIGHT_GRIPPER_PROTOCOL = "right_gripper_fresh_snapshot_v2"
_DATASET_VLN_ARM_INTENT_DISTANCE_M = 3.0
_DATASET_VLN_EEF_TRANSLATION_INTENT_MIN_M = 0.002
_DATASET_VLN_EEF_ROTATION_INTENT_MIN_RAD = 0.01
_DATASET_VLN_HANDOFF_POLICY_PROTOCOL = (
    "momanip_v125_intent_only_safe_materialization_v2"
)
_DATASET_VLN_CHASSIS_EXECUTION_POLICY = (
    "kinematic_while_ghost_dynamic_after_materialization"
)


def _dataset_vln_handoff_policy_contract() -> dict[str, Any]:
    """Stable identity for the policy-driven VLN-to-manipulation handoff."""
    return {
        "protocol": _DATASET_VLN_HANDOFF_POLICY_PROTOCOL,
        "arm_intent_distance_m": _DATASET_VLN_ARM_INTENT_DISTANCE_M,
        "unconditional_unlock_distance_m": None,
        "eef_translation_intent_min_m": (
            _DATASET_VLN_EEF_TRANSLATION_INTENT_MIN_M
        ),
        "eef_rotation_intent_min_rad": _DATASET_VLN_EEF_ROTATION_INTENT_MIN_RAD,
        "manipulation_lock": "initial_upper_body_pose_every_physics_substep",
        "collision_materialization": "enable_contact_check_rollback_v1",
        "chassis_execution": _DATASET_VLN_CHASSIS_EXECUTION_POLICY,
        "unsafe_materialization_behavior": "remain_ghost_and_retry",
        "transition_not_reached_status": "transition_not_reached",
        "unsafe_materialization_status": "materialization_failed",
    }


@dataclass(frozen=True)
class _RenderProfile:
    name: str
    render_substeps: int
    episode_warmup_render_steps: int
    replay_source_prefix: bool
    histogram_enabled: bool

    def training_protocol(self) -> dict[str, Any] | None:
        if self.name != "v125_exact":
            return None
        return {
            "episode_warmup_render_steps": self.episode_warmup_render_steps,
            "record_per_render_step": self.render_substeps,
            "warmup_replay": "source_frames_0_to_start_minus_1",
            "histogram_enabled": True,
            "histogram_tau": 10.0,
            "histogram_white_scale": 4.0,
        }


_RENDER_PROFILES = {
    "legacy": _RenderProfile(
        name="legacy",
        render_substeps=4,
        episode_warmup_render_steps=0,
        replay_source_prefix=False,
        histogram_enabled=False,
    ),
    "v125_exact": _RenderProfile(
        name="v125_exact",
        render_substeps=1,
        episode_warmup_render_steps=20,
        replay_source_prefix=True,
        histogram_enabled=True,
    ),
}


@dataclass
class _DatasetVlnGhostController:
    """Gate manipulation while the dataset VLN prefix remains a ghost."""

    transition_xy: np.ndarray
    transition_yaw: float
    target_xy: np.ndarray
    source_action_protocol: dict[str, Any]
    arm_intent_distance_m: float = _DATASET_VLN_ARM_INTENT_DISTANCE_M
    arm_unlock_distance_m: None = None
    eef_translation_intent_min_m: float = _DATASET_VLN_EEF_TRANSLATION_INTENT_MIN_M
    eef_rotation_intent_min_rad: float = _DATASET_VLN_EEF_ROTATION_INTENT_MIN_RAD
    active: bool = False
    materialized: bool = False
    materialization_step: int | None = None
    materialization_reason: str | None = None
    materialization_target_distance_m: float | None = None
    materialization_eef_translation_norm_m: float | None = None
    materialization_eef_rotation_norm_rad: float | None = None
    materialization_safety_result: dict[str, Any] | None = None
    materialization_failure_reason: str | None = None
    materialization_collision_pair: list[str | None] | None = None
    unsafe_materialization_attempts: int = 0
    last_target_distance_m: float | None = None
    minimum_target_distance_m: float | None = None
    navigation_entered_target_3m: bool = False
    navigation_entered_target_3m_step: int | None = None
    navigation_entered_target_3m_distance_m: float | None = None
    manipulation_locked_steps: int = 0
    locked_joint_state: JointState | None = None
    start_result: dict[str, Any] | None = None
    finish_result: dict[str, Any] | None = None

    @classmethod
    def from_episode(cls, episode: MomanipDatasetEpisode) -> _DatasetVlnGhostController:
        source_action_protocol = episode.training_action_protocol()
        transition_xy = np.asarray(
            source_action_protocol.get("vln_transition_world_xy"), dtype=np.float64
        )
        transition_yaw = float(
            source_action_protocol.get("vln_transition_world_yaw_rad", float("nan"))
        )
        episode_init = episode.episode_init
        metadata_transition_xy = np.asarray(
            episode_init.get("vln_transition_xy"), dtype=np.float64
        )
        target_distance = float(
            episode_init.get("vln_transition_target_distance_m", float("nan"))
        )
        transition_visibility = episode_init.get("vln_transition_visibility") or {}
        if not isinstance(transition_visibility, dict):
            transition_visibility = {}
        target_heading = float(
            transition_visibility.get("target_heading_rad", float("nan"))
        )
        if (
            transition_xy.shape != (2,)
            or not np.isfinite(transition_xy).all()
            or not np.isfinite(transition_yaw)
            or metadata_transition_xy.shape != (2,)
            or not np.isfinite(metadata_transition_xy).all()
            or not np.isfinite(target_distance)
            or target_distance <= 0.0
            or not np.isfinite(target_heading)
        ):
            raise ValueError(
                "Dataset VLN ghost execution requires finite transition and target "
                "geometry "
                f"contract: {episode.episode_name}"
            )
        if not np.allclose(
            metadata_transition_xy,
            transition_xy,
            rtol=0.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Dataset VLN transition metadata does not match the source action "
                f"protocol: {episode.episode_name}"
            )
        target_xy = metadata_transition_xy + target_distance * np.asarray(
            [np.cos(target_heading), np.sin(target_heading)], dtype=np.float64
        )
        return cls(
            transition_xy=transition_xy,
            transition_yaw=transition_yaw,
            target_xy=target_xy,
            source_action_protocol=source_action_protocol,
        )

    def start(self, env: MomanipSceneEnv, joint_state: JointState | None) -> None:
        # Capture the restored pose once, rather than following any subsequent
        # dynamics drift. Include fingers as well as torso, arms, and head.
        if joint_state is None:
            raise ValueError("Ghost navigation requires a restored robot joint state")
        positions = joint_position_map(joint_state)
        robot = env._require_simulator().get_robot(joint_state.prim_path)
        chassis_joints = set(robot._chassis_joint_names)
        names = [name for name in positions if name not in chassis_joints]
        values = np.asarray([positions[name] for name in names], dtype=float)
        if not names or not np.isfinite(values).all():
            raise ValueError(
                "Ghost navigation requires finite upper-body joint positions"
            )
        self.locked_joint_state = JointState(
            names=names,
            positions=values.copy(),
            prim_path=joint_state.prim_path,
        )
        result = env.set_robot_collision_enabled(False)
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise RuntimeError(f"Failed to enter dataset VLN ghost mode: {result!r}")
        self.start_result = dict(result)
        self.active = True

    def apply_chassis_execution_policy(self, command: Any) -> None:
        """Hold the initial upper-body pose until safe materialization succeeds."""
        command.metadata["lock_non_chassis_joints"] = self.active
        command.metadata["ghost_substep_joint_lock"] = self.active
        if self.active:
            if self.locked_joint_state is None:
                raise RuntimeError("Ghost navigation has no captured upper-body pose")
            command.command["joint_states"] = [copy.deepcopy(self.locked_joint_state)]
            # Finger joints are already included in the captured pose. Do not
            # let width commands overwrite their fixed actuator targets.
            command.command.pop("gripper_widths", None)
            command.command.pop("right_gripper_width", None)
            command.command.pop("left_gripper_width", None)
        requested = bool(command.metadata.get("kinematic_chassis_pose", False))
        command.metadata["kinematic_chassis_pose"] = bool(requested and self.active)
        command.metadata["kinematic_chassis_execution_policy"] = (
            _DATASET_VLN_CHASSIS_EXECUTION_POLICY
        )

    @staticmethod
    def _lock_manipulation_action(
        action: np.ndarray,
        state: np.ndarray,
        state_names: list[str] | tuple[str, ...],
    ) -> np.ndarray:
        """Keep base deltas while holding torso, right EEF, and gripper."""
        value = np.asarray(action, dtype=np.float32).copy()
        measured = np.asarray(state, dtype=np.float32)
        names = [str(name) for name in state_names]
        if measured.shape != (len(names),) or not np.isfinite(measured).all():
            raise ValueError(
                "Dataset VLN manipulation lock requires a finite state matching "
                f"state_names: state={measured.shape}, names={len(names)}"
            )
        try:
            torso_lift = float(measured[names.index("torso_lift")])
        except ValueError as error:
            raise KeyError("Dataset VLN state has no torso_lift field") from error
        if "right_gripper_width" in names:
            gripper_closed = float(
                measured[names.index("right_gripper_width")] <= 0.0625
            )
        elif "right_gripper_closed" in names:
            gripper_closed = float(measured[names.index("right_gripper_closed")] >= 0.5)
        else:
            raise KeyError("Dataset VLN state has no right gripper width/closed field")
        value[ACTION_NAMES.index("torso_lift_target")] = torso_lift
        value[
            ACTION_NAMES.index("right_eef_delta_x_torso") : ACTION_NAMES.index(
                "right_gripper_closed"
            )
        ] = 0.0
        value[ACTION_NAMES.index("right_gripper_closed")] = gripper_closed
        return value

    def gate_action(
        self,
        env: MomanipSceneEnv,
        info: dict[str, Any],
        action: np.ndarray,
        state: np.ndarray,
        state_names: list[str] | tuple[str, ...],
        *,
        episode_step: int,
    ) -> tuple[np.ndarray, bool]:
        raw = np.asarray(action, dtype=np.float32)
        if raw.shape != (len(ACTION_NAMES),) or not np.isfinite(raw).all():
            raise ValueError(
                "Dataset VLN action gate requires a finite action with shape "
                f"({len(ACTION_NAMES)},), got {raw.shape}"
            )
        if not self.active:
            return raw.copy(), False
        try:
            position, _quaternion = info["robot_world_pose"]
        except (KeyError, TypeError, ValueError) as error:
            raise KeyError(
                "Dataset VLN ghost transition requires info['robot_world_pose']"
            ) from error
        xy = np.asarray(position, dtype=np.float64)[:2]
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid robot position for VLN transition: {position!r}")
        target_distance = float(np.linalg.norm(xy - self.target_xy))
        translation = raw[
            ACTION_NAMES.index("right_eef_delta_x_torso") : ACTION_NAMES.index(
                "right_eef_delta_rx_torso"
            )
        ]
        rotation = raw[
            ACTION_NAMES.index("right_eef_delta_rx_torso") : ACTION_NAMES.index(
                "right_gripper_closed"
            )
        ]
        translation_norm = float(np.linalg.norm(translation))
        rotation_norm = float(np.linalg.norm(rotation))
        valid_arm_intent = bool(
            translation_norm >= self.eef_translation_intent_min_m
            or rotation_norm >= self.eef_rotation_intent_min_rad
        )
        self.last_target_distance_m = target_distance
        self.minimum_target_distance_m = (
            target_distance
            if self.minimum_target_distance_m is None
            else min(self.minimum_target_distance_m, target_distance)
        )
        if (
            not self.navigation_entered_target_3m
            and target_distance <= self.arm_intent_distance_m
        ):
            self.navigation_entered_target_3m = True
            self.navigation_entered_target_3m_step = int(episode_step)
            self.navigation_entered_target_3m_distance_m = target_distance
        arm_intent_unlock = bool(
            target_distance <= self.arm_intent_distance_m and valid_arm_intent
        )
        # Proximity alone does not mean the policy has stopped navigating.
        if not arm_intent_unlock:
            self.manipulation_locked_steps += 1
            return (
                self._lock_manipulation_action(raw, state, state_names),
                False,
            )
        result = env.materialize_robot_collision_safely()
        self.materialization_safety_result = (
            dict(result)
            if isinstance(result, dict)
            else {"invalid_result_repr": repr(result)}
        )
        if not isinstance(result, dict) or result.get("ok") is not True:
            self.unsafe_materialization_attempts += 1
            self.materialization_failure_reason = str(
                result.get("reason", "materialization_safety_check_failed")
                if isinstance(result, dict)
                else "invalid_materialization_safety_result"
            )
            collision_pair = (
                result.get("collision_pair") if isinstance(result, dict) else None
            )
            self.materialization_collision_pair = (
                [str(value) if value is not None else None for value in collision_pair]
                if isinstance(collision_pair, (list, tuple))
                else None
            )
            self.manipulation_locked_steps += 1
            return (
                self._lock_manipulation_action(raw, state, state_names),
                False,
            )
        self.finish_result = dict(result)
        self.active = False
        self.materialized = True
        self.materialization_step = int(episode_step)
        self.materialization_reason = "valid_arm_intent_within_3m"
        self.materialization_target_distance_m = target_distance
        self.materialization_eef_translation_norm_m = translation_norm
        self.materialization_eef_rotation_norm_rad = rotation_norm
        return raw.copy(), True

    def finish(self, env: MomanipSceneEnv) -> dict[str, Any]:
        if self.active:
            result = env.set_robot_collision_enabled(True)
            if not isinstance(result, dict) or result.get("ok") is not True:
                raise RuntimeError(
                    f"Failed to restore robot collision after VLN rollout: {result!r}"
                )
            self.finish_result = dict(result)
            self.active = False
        return self.audit()

    def audit(self) -> dict[str, Any]:
        status = (
            "materialized"
            if self.materialized
            else (
                "materialization_failed"
                if self.materialization_failure_reason is not None
                else "transition_not_reached"
            )
        )
        return {
            "status": status,
            "handoff_policy": _dataset_vln_handoff_policy_contract(),
            "source_action_protocol": self.source_action_protocol,
            "transition_world_xy": self.transition_xy.tolist(),
            "transition_world_yaw_rad": self.transition_yaw,
            "target_world_xy": self.target_xy.tolist(),
            "arm_intent_distance_m": self.arm_intent_distance_m,
            "arm_unlock_distance_m": self.arm_unlock_distance_m,
            "eef_translation_intent_min_m": self.eef_translation_intent_min_m,
            "eef_rotation_intent_min_rad": self.eef_rotation_intent_min_rad,
            "materialized": self.materialized,
            "arm_unlocked": self.materialized,
            "materialization_step": self.materialization_step,
            "materialization_reason": self.materialization_reason,
            "materialization_target_distance_m": (
                self.materialization_target_distance_m
            ),
            "materialization_eef_translation_norm_m": (
                self.materialization_eef_translation_norm_m
            ),
            "materialization_eef_rotation_norm_rad": (
                self.materialization_eef_rotation_norm_rad
            ),
            "materialization_safety_result": self.materialization_safety_result,
            "materialization_failure_reason": self.materialization_failure_reason,
            "materialization_collision_pair": self.materialization_collision_pair,
            "unsafe_materialization_attempts": self.unsafe_materialization_attempts,
            "last_target_distance_m": self.last_target_distance_m,
            "minimum_target_distance_m": self.minimum_target_distance_m,
            "navigation_entered_target_3m": self.navigation_entered_target_3m,
            "navigation_entered_target_3m_step": (
                self.navigation_entered_target_3m_step
            ),
            "navigation_entered_target_3m_distance_m": (
                self.navigation_entered_target_3m_distance_m
            ),
            "manipulation_locked_steps": self.manipulation_locked_steps,
            "start_result": self.start_result,
            "finish_result": self.finish_result,
        }


def _apply_language_instruction_override(
    task_info: dict[str, Any],
    *,
    source_episode_uuid: str | None,
    instruction: str | None,
    expected_episode_uuid: str | None,
    instruction_source: str | None,
    expected_sha256: str | None,
) -> tuple[str, str]:
    recorded = str(task_info.get("language_instruction") or "").strip()
    if instruction is None:
        return "recorded", hashlib.sha256(recorded.encode()).hexdigest()
    override = instruction.strip()
    if not override:
        raise ValueError("Language instruction override must be non-empty")
    if source_episode_uuid is None or source_episode_uuid != expected_episode_uuid:
        raise ValueError(
            "Language instruction override episode UUID mismatch: "
            f"dataset={source_episode_uuid!r}, expected={expected_episode_uuid!r}"
        )
    if instruction_source not in {
        "semantic_jsonl", "pick_variants:appearance", "pick_variants:relational", "pick_variants:platform"
    }:
        raise ValueError(
            "Language instruction override must declare semantic_jsonl or a supported pick_variants variant, "
            f"got {instruction_source!r}"
        )
    actual_sha256 = hashlib.sha256(override.encode()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Language instruction override SHA-256 mismatch: "
            f"expected={expected_sha256!r}, actual={actual_sha256}"
        )
    task_info["language_instruction"] = override
    task_info["language_instruction_source"] = instruction_source
    task_info["language_instruction_sha256"] = actual_sha256
    return instruction_source, actual_sha256


def _formal_render_config(profile: _RenderProfile) -> RenderSimulatorConfig:
    config = RenderSimulatorConfig()
    config.fast_load = True
    config.isaac_sim_config.headless = True
    from long_horizon_vla.common.kit_experience import DEFAULT
    config.isaac_sim_config.experience = str(DEFAULT)
    if profile.histogram_enabled:
        config.isaac_sim_config.extra_args = [
            "--/rtx/post/histogram/enabled=true",
            "--/rtx/post/histogram/tau=10.0",
            "--/rtx/post/histogram/whiteScale=4.0",
        ]
    return config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Closed-loop MomanipPickV0 evaluation over WebSocket"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--scene-config", type=Path, default=MOMANIP_SCENE_CONFIG_PATH)
    parser.add_argument("--navmesh-path", type=Path, default=MOMANIP_NAVMESH_OBJ_PATH)
    parser.add_argument(
        "--scene-obstacles",
        default=str(MOMANIP_SCENE_OBSTACLE_AABBS_PATH),
        help="Obstacle JSON path, or 'none'.",
    )
    parser.add_argument(
        "--asset-filter-config",
        type=Path,
        help=(
            "Collection JSON whose assets object defines evaluation "
            "object/platform pools."
        ),
    )
    parser.add_argument(
        "--render-event-config",
        type=Path,
        help=(
            "Apply the render randomization settings from this file."
        ),
    )
    parser.add_argument(
        "--render-profile",
        choices=tuple(_RENDER_PROFILES),
        default="legacy",
        help=(
            "Rendering contract. 'legacy' uses four render passes per current "
            "snapshot without exposure-history warmup; 'v125_exact' reproduces "
            "the v1.2.5 offline histogram and source-prefix exposure history."
        ),
    )
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--fail-on-self-collision", action=argparse.BooleanOptionalAction, default=True,
        help="Terminate on robot self-clearance violations when monitoring is enabled.",
    )
    parser.add_argument(
        "--monitor-self-collision", action=argparse.BooleanOptionalAction, default=None,
        help="Run extra per-physics-substep self-clearance checks (defaults to --fail-on-self-collision). "
             "Use with --no-fail-on-self-collision for diagnostics only; physical contacts are unchanged.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help=(
            "Use exact initial snapshots from an exported Momanip dataset instead "
            "of randomly sampled task resets."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        help="Source episode indices used with --dataset-root.",
    )
    parser.add_argument(
        "--language-instruction-override",
        help=(
            "Replace the recorded task prompt for one UUID-pinned dataset episode. "
            "The UUID, source, and SHA-256 arguments are mandatory with this option."
        ),
    )
    parser.add_argument("--language-instruction-episode-uuid")
    parser.add_argument("--language-instruction-source")
    parser.add_argument("--language-instruction-sha256")
    parser.add_argument(
        "--dataset-start-frame",
        type=int,
        default=0,
        help=(
            "Snapshot frame used when --dataset-start-mode=fixed. Ignored when "
            "the first non-settle frame is selected dynamically."
        ),
    )
    parser.add_argument(
        "--dataset-start-mode",
        choices=("fixed", "first_non_settle"),
        default="fixed",
        help=(
            "Choose a fixed snapshot frame or resolve each episode's first "
            "non-settle frame from its Parquet phase column."
        ),
    )
    parser.add_argument(
        "--zero-first-non-settle-base-velocity",
        action="store_true",
        help=(
            "Set only the first policy observation's base-velocity state to zero "
            "to match a training-time first-non-settle boundary correction."
        ),
    )
    parser.add_argument(
        "--initial-right-gripper-width",
        type=float,
        help=(
            "Set the physical right gripper width in meters after legacy snapshot "
            "restore and before the first observation; 0 closes it. By default "
            "the recorded width is preserved."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument(
        "--require-joint-reset",
        action="store_true",
        help="Deprecated compatibility flag; strict joint reset is now the default.",
    )
    parser.add_argument(
        "--relax-joint-reset",
        action="store_true",
        help="Disable the redundant right-arm reset check (not for official metrics).",
    )
    parser.add_argument(
        "--closed-loop-success-mode",
        choices=_CLOSED_LOOP_SUCCESS_MODES,
        default="legacy_joint_reset",
        help=(
            "Success contract for this evaluator. The default preserves existing "
            "task/datagen behavior; formal closed-loop evaluation explicitly uses "
            "eef_stable_hold."
        ),
    )
    parser.add_argument(
        "--closed-loop-eef-base-pos-target-profile",
        choices=tuple(CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES),
        default=None,
        help=(
            "Named EEF reset target for eef_stable_hold. Defaults to the bound "
            "robot profile's target (v149_compact, the compact-reset FK, for "
            "both legacy and G1). 'legacy' matches the manipulation-only reset "
            "and 'v125' the Astra navigation fold; both are legacy-robot only."
        ),
    )
    parser.add_argument(
        "--closed-loop-eef-base-pos-tolerance",
        type=float,
        default=0.10,
        help=(
            "EEF-to-rest Euclidean position tolerance in metres for "
            "--closed-loop-success-mode=eef_stable_hold."
        ),
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        help=(
            "Actions consumed before the next inference. Defaults to the policy "
            "server's recommended_replan_steps, or 1 for older servers."
        ),
    )
    parser.add_argument(
        "--simulated-response-delay-steps",
        type=int,
        help=(
            "Minimum control steps before an asynchronous response becomes usable. "
            f"Defaults to {_DEFAULT_RESPONSE_AVAILABLE_AFTER_STEPS} for "
            "action-prefix evaluation."
        ),
    )
    parser.add_argument(
        "--action-reference-mode",
        choices=("replan", "episode", "measured"),
        default="replan",
        help=(
            "EEF/base delta reference semantics: 'replan' resets accumulated "
            "targets whenever a new chunk is requested (legacy behavior), "
            "'episode' preserves accumulated targets across replans, and "
            "'measured' applies every delta relative to the current measured pose."
        ),
    )
    parser.add_argument(
        "--eef-reference-mode",
        choices=("replan", "episode", "measured"),
        help="Override --action-reference-mode for the EEF reference only.",
    )
    parser.add_argument(
        "--base-reference-mode",
        choices=("replan", "episode", "measured"),
        help="Override --action-reference-mode for the base reference only.",
    )
    parser.add_argument(
        "--kinematic-chassis-pose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply predicted base targets as immediate planar poses. With "
            "dataset VLN ghost navigation, this applies only while the ghost is "
            "active; chassis tracking becomes dynamic after materialization."
        ),
    )
    parser.add_argument(
        "--dataset-vln-ghost-navigation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Disable robot contacts and lock manipulation during the dataset VLN "
            "prefix. Within 3 m, valid EEF intent restores contacts and unlocks "
            "manipulation; reaching 1.5 m unlocks it unconditionally."
        ),
    )
    parser.add_argument(
        "--eef-reanchor-position-threshold",
        type=float,
        help=(
            "When integrating EEF targets, hard re-anchor to the measured EEF "
            "before the next delta if position tracking error exceeds this many meters."
        ),
    )
    parser.add_argument(
        "--ik-validation-profile",
        choices=("legacy", "strict"),
        default="strict",
        help=(
            "IK acceptance contract. 'legacy' reproduces the v0.5.5.1 formal "
            "evaluation (5 cm position residual only); 'strict' additionally "
            "uses 2 cm position, orientation, soft-limit, and joint-jump checks."
        ),
    )
    parser.add_argument(
        "--eef-reanchor-rotation-threshold",
        type=float,
        help=(
            "When integrating EEF targets, hard re-anchor to the measured EEF "
            "before the next delta if rotation tracking error exceeds this many "
            "radians."
        ),
    )
    parser.add_argument(
        "--commit-on-gripper-close",
        action="store_true",
        help=(
            "When a close transition is imminent, execute the complete returned "
            "chunk so contact and retreat are not split by replanning."
        ),
    )
    parser.add_argument(
        "--gripper-close-lookahead",
        type=int,
        default=15,
        help="Maximum close-transition offset that triggers full-chunk commitment.",
    )
    parser.add_argument(
        "--commit-max-obj-to-tcp",
        type=float,
        default=float("inf"),
        help="Require the task-reported object/TCP distance to be below this value.",
    )
    parser.add_argument(
        "--commit-gripper-close-lead-steps",
        type=int,
        default=0,
        help="Advance gripper closure only after a full contact chunk is committed.",
    )
    parser.add_argument("--commit-eef-position-scale", type=float, default=1.0)
    parser.add_argument("--commit-eef-rotation-scale", type=float, default=1.0)
    parser.add_argument(
        "--control-dt",
        type=float,
        help=(
            "Evaluation control period. Defaults to policy metadata control_dt, "
            "or 0.1 s for legacy servers."
        ),
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record the synchronized policy RGB observations as an MP4 mosaic.",
    )
    parser.add_argument(
        "--record-third-person-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When policy video recording is enabled, also create the extra "
            "third-person sensor and record its output. Use "
            "--no-record-third-person-video to avoid rendering that sensor."
        ),
    )
    parser.add_argument(
        "--save-rollout-trace",
        action="store_true",
        help="Save per-step states, policy actions, and controller diagnostics.",
    )
    parser.add_argument(
        "--state-audit-warmup-samples",
        type=int,
        default=5,
        help="Minimum policy-state observations before systematic OOD rejection.",
    )
    parser.add_argument(
        "--state-audit-max-outside-fraction-per-dim",
        type=float,
        default=0.50,
        help=(
            "Reject an evaluation when any model-state dimension falls outside "
            "its training q01/q99 interval more often than this fraction."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _asset_filter(path: Path | None) -> tuple[set[str] | None, set[str] | None]:
    if path is None:
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assets = payload.get("assets", payload)
    object_payload = assets.get("objects", {})
    platform_payload = assets.get("platforms", {})
    object_ids = object_payload.get("ids") or object_payload.get("object_ids")
    platform_prims = platform_payload.get("prims") or platform_payload.get(
        "platform_prims"
    )
    return (
        {str(value) for value in object_ids} if object_ids else None,
        {str(value) for value in platform_prims} if platform_prims else None,
    )


def _build_task_config(
    args: argparse.Namespace,
    dataset_episodes: list[MomanipDatasetEpisode] | None = None,
) -> MomanipPickV0TaskConfig:
    config_type = (
        MomanipPickV0ClosedLoopEvalTaskConfig
        if args.closed_loop_success_mode == "eef_stable_hold"
        else MomanipPickV0TaskConfig
    )
    if is_v06(dataset_episodes):
        config_type = (
            MomanipPickV06ClosedLoopEvalTaskConfig
            if args.closed_loop_success_mode == "eef_stable_hold"
            else MomanipPickV0_6TaskConfig
        )
    config_kwargs: dict[str, Any] = {
        "max_steps": args.max_steps,
        "seed": args.seed,
    }
    if args.closed_loop_success_mode == "eef_stable_hold":
        config_kwargs["right_eef_rest_use_planned_target"] = (
            args.closed_loop_eef_base_pos_target_profile != "v149_compact"
        )
        config_kwargs["closed_loop_eef_base_pos_target"] = (
            CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES[
                args.closed_loop_eef_base_pos_target_profile
            ]
        )
        config_kwargs["closed_loop_eef_base_pos_tolerance"] = (
            args.closed_loop_eef_base_pos_tolerance
        )
    # The evaluation pool is bound before task imports. Do not invoke the
    # inherited v0.5 factory, which hard-codes the former nine platforms.
    from long_horizon_vla.task.momanip.scene_config import default_platform_specs
    pool = os.environ.get("MOMANIP_PLATFORM_POOL_JSON")
    if pool:
        from long_horizon_vla.utils.momanip_asset_pools import load_platform_specs
        from long_horizon_vla.common.path import STORAGE_ROOT
        config_kwargs["platform_specs"] = load_platform_specs(
            json.loads(pool), project_root=Path(__file__).resolve().parents[4],
            storage_root=STORAGE_ROOT,
        )
    else:
        config_kwargs["platform_specs"] = default_platform_specs()
    from long_horizon_vla.utils.momanip_platform_instances import apply_platform_instances
    config_kwargs["platform_specs"] = apply_platform_instances(
        config_kwargs["platform_specs"], [{"episode_init": episode.episode_init} for episode in (dataset_episodes or [])])
    config = config_type(**config_kwargs)
    if is_v06(dataset_episodes):
        config.fail_on_distractor_contact = False
        config.fail_on_distractor_displacement = False
    if args.relax_joint_reset:
        config.right_arm_reset_joint_tolerance = float("inf")
    config.navmesh_path = args.navmesh_path
    config.scene_obstacle_aabbs_path = (
        None if args.scene_obstacles.lower() == "none" else Path(args.scene_obstacles)
    )
    if dataset_episodes is None:
        object_ids, platform_prims = _asset_filter(args.asset_filter_config)
    else:
        object_ids, platform_prims = dataset_asset_selection(dataset_episodes)
    if object_ids is not None:
        config.object_specs = [
            spec for spec in config.object_specs if spec.object_id in object_ids
        ]
    if platform_prims is not None:
        config.platform_specs = [
            spec for spec in config.platform_specs if spec.prim_path in platform_prims
        ]
    if not config.object_specs:
        raise ValueError("Evaluation object pool is empty")
    if not config.platform_specs:
        raise ValueError("Evaluation platform pool is empty")
    config.furniture_surfaces = [spec.to_surface() for spec in config.platform_specs]
    return config


def _sensor_paths(env: MomanipSceneEnv, image_keys: list[str]) -> dict[str, str]:
    by_key = {
        f"observation.rgbs.{sensor.name}": sensor.prim_path
        for sensor in env.scene_config.sensors
        if sensor.type == "rgb_camera"
    }
    missing = [key for key in image_keys if key not in by_key]
    if missing:
        raise KeyError(f"Scene is missing policy RGB sensors: {missing}")
    return {key: by_key[key] for key in image_keys}


def _sync_and_read_images(
    env: MomanipSceneEnv,
    observation: dict[str, Any],
    sensor_paths: dict[str, str],
    image_size: tuple[int, int] | None = None,
    *,
    render_substeps: int,
) -> dict[str, np.ndarray]:
    env.renderer.set_physics_snapshot(observation["snapshot"])
    env.renderer.step(render_substeps, physics=False, render=True)
    result: dict[str, np.ndarray] = {}
    for key, prim_path in sensor_paths.items():
        value = env.renderer.get_sensor(prim_path).get_data()
        if value is None:
            raise RuntimeError(f"RGB sensor returned None: {key}")
        image = np.asarray(value)
        if image.dtype != np.uint8:
            is_unit_float = (
                np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0
            )
            scale = 255.0 if is_unit_float else 1.0
            image = np.clip(image * scale, 0, 255).astype(np.uint8)
        image = np.ascontiguousarray(image[..., :3])
        if image_size is not None and image.shape[:2] != image_size:
            height, width = image_size
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        result[key] = np.ascontiguousarray(image)
    return result


def _validate_source_episode_runtime_contract(
    episodes: list[MomanipDatasetEpisode] | None,
    metadata: dict[str, Any],
    *,
    render_profile: _RenderProfile,
    kinematic_chassis_pose: bool,
    dataset_vln_ghost_navigation: bool,
) -> None:
    """Fail before rollout when a train-exact source and runtime differ."""
    if episodes is None:
        return
    for episode in episodes:
        has_vln_transition = episode.episode_init.get("vln_transition_xy") is not None
        if has_vln_transition != dataset_vln_ghost_navigation:
            raise ValueError(
                "Training/evaluation VLN collision-protocol mismatch for "
                f"{episode.episode_name}: source_has_vln_transition="
                f"{has_vln_transition}, runtime_dataset_vln_ghost_navigation="
                f"{dataset_vln_ghost_navigation}"
            )
        if has_vln_transition:
            action_protocol = episode.training_action_protocol()
            model_control_dt = float(metadata["control_dt"])
            if (
                not kinematic_chassis_pose
                or not np.isclose(
                    float(action_protocol["observation_record_dt_s"]),
                    model_control_dt,
                    rtol=0.0,
                    atol=1e-9,
                )
            ):
                raise ValueError(
                    "Training/evaluation v1.2.5 action-protocol mismatch for "
                    f"{episode.episode_name}: source={action_protocol!r}, "
                    f"runtime_kinematic_chassis_pose={kinematic_chassis_pose}, "
                    f"model_control_dt={model_control_dt}"
                )
        recorded_control = episode.metadata.get("planner_commands") or {}
        if recorded_control:
            recorded_observation_dt = float(
                recorded_control.get("observation_record_dt_s", float("nan"))
            )
            model_control_dt = float(metadata["control_dt"])
            if not np.isclose(
                recorded_observation_dt,
                model_control_dt,
                rtol=0.0,
                atol=1e-9,
            ):
                raise ValueError(
                    "Training/evaluation observation-rate mismatch for "
                    f"{episode.episode_name}: recorded={recorded_control!r}, "
                    f"model_control_dt={model_control_dt}"
                )
        protocol = episode.training_render_protocol
        if getattr(episode, "evaluation_contract_format", None) == "momanip_v06_source_first_non_settle_v1":
            # v0.6 deliberately reuses the historical evaluator's rendering,
            # rather than replaying the source RGB camera/lighting randomization.
            protocol = episode.evaluation_contract.get("evaluation_render_protocol")
        source_urdf_sha256 = episode.source_state_urdf_sha256
        expected_render = render_profile.training_protocol()
        if protocol is None and source_urdf_sha256 is None:
            continue
        if expected_render is not None and (
            protocol is None or source_urdf_sha256 is None
        ):
            raise ValueError(
                "v125_exact found an incomplete frozen training render/state "
                "contract for "
                f"{episode.episode_name}"
            )
        if expected_render is not None and protocol != expected_render:
            raise ValueError(
                "Training/evaluation render protocol mismatch for "
                f"{episode.episode_name}: source={protocol!r}, "
                f"runtime={expected_render!r}"
            )
        if source_urdf_sha256 is None:
            continue
        runtime_urdf_sha256 = str(metadata.get("runtime_urdf_sha256", ""))
        if runtime_urdf_sha256.lower() != source_urdf_sha256:
            raise ValueError(
                "Training/evaluation state URDF mismatch for "
                f"{episode.episode_name}: source={source_urdf_sha256!r}, "
                f"policy={runtime_urdf_sha256!r}"
            )


_CAMERA_CONFIG_FIELDS = (
    "frequency",
    "width",
    "height",
    "fx",
    "fy",
    "cx",
    "cy",
    "distortion_model",
    "distortion_coefficients",
    "pixel_size",
    "f_stop",
    "focus_distance",
    "projection_type",
    "clipping_range",
    "horizontal_fov",
    "vertical_fov",
    "diagonal_fov",
)


def _object_field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _json_contract_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_contract_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_contract_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _camera_contract(sensor: Any) -> dict[str, Any]:
    config = _object_field(sensor, "sensor_config")
    info = _object_field(sensor, "info") or {}
    return {
        "name": str(_object_field(sensor, "name")),
        "prim_path": str(_object_field(sensor, "prim_path")),
        "translation": _json_contract_value(_object_field(sensor, "translation")),
        "rotation": _json_contract_value(_object_field(sensor, "rotation")),
        "camera_axes": _object_field(sensor, "camera_axes"),
        "native_projection": {key: _json_contract_value(info.get(key)) for key in (
            "momanip_native_camera_projection", "momanip_native_output", "momanip_raster_resize")},
        "sensor_config": {
            name: _json_contract_value(_object_field(config, name))
            for name in _CAMERA_CONFIG_FIELDS
        },
    }


def _validate_dataset_camera_contract(
    episodes: list[MomanipDatasetEpisode] | None,
    env: MomanipSceneEnv,
    image_keys: list[str],
) -> dict[str, Any] | None:
    """Require source and runtime policy-camera extrinsics/intrinsics to match."""
    if episodes is None:
        return None
    runtime_by_name = {
        str(sensor.name): _camera_contract(sensor)
        for sensor in env.scene_config.sensors
        if str(sensor.type) == "rgb_camera"
    }
    policy_camera_names = [key.removeprefix("observation.rgbs.") for key in image_keys]
    episode_hashes: dict[str, str] = {}
    runtime_hashes: dict[str, str] = {}
    for episode in episodes:
        extra = episode.metadata.get("episode_extra_info") or {}
        render = extra.get("render_config") or episode.metadata.get("render_config")
        scene = render.get("scene_config") if isinstance(render, dict) else None
        source_sensors = scene.get("sensors") if isinstance(scene, dict) else None
        if not isinstance(source_sensors, list):
            raise ValueError(
                "Dataset episode has no frozen render camera contract: "
                f"{episode.episode_name}"
            )
        source_by_name = {
            str(_object_field(sensor, "name")): _camera_contract(sensor)
            for sensor in source_sensors
            if str(_object_field(sensor, "type")) == "rgb_camera"
        }
        selected_source: dict[str, Any] = {}
        selected_runtime: dict[str, Any] = {}
        for name in policy_camera_names:
            if name not in source_by_name or name not in runtime_by_name:
                raise ValueError(
                    "Training/evaluation policy camera is missing: "
                    f"episode={episode.episode_name}, camera={name!r}, "
                    f"source={sorted(source_by_name)}, runtime={sorted(runtime_by_name)}"
                )
            source_contract = source_by_name[name]
            runtime_contract = runtime_by_name[name]
            if source_contract != runtime_contract:
                raise ValueError(
                    "Training/evaluation camera contract mismatch: "
                    f"episode={episode.episode_name}, camera={name!r}, "
                    f"source={source_contract!r}, runtime={runtime_contract!r}"
                )
            selected_source[name] = source_contract
            selected_runtime[name] = runtime_contract
        source_payload = json.dumps(
            selected_source, sort_keys=True, separators=(",", ":")
        ).encode()
        runtime_payload = json.dumps(
            selected_runtime, sort_keys=True, separators=(",", ":")
        ).encode()
        episode_hashes[episode.episode_name] = hashlib.sha256(source_payload).hexdigest()
        for name, contract in selected_runtime.items():
            payload = json.dumps(
                contract, sort_keys=True, separators=(",", ":")
            ).encode()
            runtime_hashes[name] = hashlib.sha256(payload).hexdigest()
    return {
        "status": "passed",
        "policy_camera_names": policy_camera_names,
        "source_episode_contract_sha256": episode_hashes,
        "runtime_camera_contract_sha256": runtime_hashes,
    }


def _replay_training_render_warmup(
    env: MomanipSceneEnv,
    observation: dict[str, Any],
    episode: MomanipDatasetEpisode | None,
    *,
    source_start_frame: int | None,
    profile: _RenderProfile,
) -> None:
    """Reproduce offline export's episode-local histogram exposure history."""
    if profile.episode_warmup_render_steps == 0:
        return
    if (
        profile.replay_source_prefix
        and episode is not None
        and source_start_frame is not None
        and source_start_frame > 0
    ):
        frame_zero = episode.load_snapshot(0)
        env.renderer.set_physics_snapshot(frame_zero)
        env.renderer.step(
            profile.episode_warmup_render_steps,
            physics=False,
            render=True,
        )
        # Offline export renders frame zero once after its warmup, followed by
        # each source frame once. The main loop will render source_start_frame.
        for frame_index in range(source_start_frame):
            env.renderer.set_physics_snapshot(episode.load_snapshot(frame_index))
            env.renderer.step(
                profile.render_substeps,
                physics=False,
                render=True,
            )
        return

    # Evaluation without a source episode has no render prefix. Still use the same local
    # convergence rule at its selected initial state instead of inheriting the
    # previous episode's renderer state.
    env.renderer.set_physics_snapshot(observation["snapshot"])
    env.renderer.step(
        profile.episode_warmup_render_steps,
        physics=False,
        render=True,
    )


def _align_initial_source_state(
    state: np.ndarray,
    episode: MomanipDatasetEpisode | None,
    metadata: dict[str, Any],
    *,
    source_start_frame: int | None,
    zero_first_non_settle_base_velocity: bool = False,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Align the first policy state with its archived training boundary rule."""
    if episode is None:
        return state, None
    expected_wire = episode.source_model_state("joint22")
    if expected_wire is None:
        if source_start_frame is None:
            return state, None
        source_velocity = episode.source_base_velocity(source_start_frame)
        expected_velocity = (
            np.zeros(3, dtype=np.float32)
            if zero_first_non_settle_base_velocity
            else source_velocity
        )
        actual = np.asarray(state, dtype=np.float32)
        aligned = actual.copy()
        aligned[:3] = expected_velocity
        # Without an archived model state, joint22 still has an exact wire reference.
        joint22 = metadata["model_state_schema"] == "joint22"
        if joint22 and (aligned.shape != (22,) or not np.isfinite(aligned).all()):
            raise ValueError("Expected 22 finite joint22 values")
        expected = aligned if joint22 else expected_velocity
        return aligned, {
            "audit_scope": "joint22_observation" if joint22 else "base_velocity",
            "status": "wire_aligned_model_pending",
            "source": "source_parquet_finite_difference",
            "model_state_schema": str(metadata["model_state_schema"]),
            "wire_state_names": list(metadata["state_names"]),
            "runtime_velocity_before_alignment": actual[:3].tolist(),
            "source_velocity": source_velocity.tolist(),
            "effective_source_velocity": expected_velocity.tolist(),
            "zero_first_non_settle_base_velocity": bool(
                zero_first_non_settle_base_velocity
            ),
            "max_non_velocity_abs_error": None,
            "atol": _SOURCE_STATE_ALIGNMENT_ATOL,
            "expected_model_state_indices": list(range(len(expected))),
            "expected_model_state_values": expected.tolist(),
        }
    actual = np.asarray(state, dtype=np.float32)
    if expected_wire.shape != actual.shape:
        raise ValueError(
            f"Source joint22 shape mismatch for {episode.episode_name}: "
            f"source={expected_wire.shape}, runtime={actual.shape}"
        )
    # A reset observation has no previous pose, so its finite-difference base
    # velocity is necessarily zero. Every other component must already match
    # the training frame restored by the source snapshot.
    non_velocity_abs_error = np.abs(actual[3:] - expected_wire[3:])
    max_non_velocity_abs_error = float(np.max(non_velocity_abs_error))
    if max_non_velocity_abs_error > _SOURCE_STATE_ALIGNMENT_ATOL:
        mismatch_index = int(np.argmax(non_velocity_abs_error)) + 3
        raise RuntimeError(
            "Training/evaluation initial joint22 mismatch for "
            f"{episode.episode_name}: field={metadata['state_names'][mismatch_index]!r}, "
            f"source={float(expected_wire[mismatch_index])}, "
            f"runtime={float(actual[mismatch_index])}, "
            f"abs_error={max_non_velocity_abs_error}"
        )
    aligned = actual.copy()
    expected_velocity = (
        np.zeros(3, dtype=np.float32)
        if zero_first_non_settle_base_velocity
        else expected_wire[:3]
    )
    aligned[:3] = expected_velocity
    model_schema = str(metadata["model_state_schema"])
    expected_model = episode.source_model_state(model_schema)
    if expected_model is None:
        raise ValueError(
            f"Capsule has no {model_schema} model state: {episode.episode_name}"
        )
    effective_expected_model = expected_model.copy()
    if zero_first_non_settle_base_velocity:
        effective_expected_model[:3] = 0.0
    return aligned, {
        "status": "wire_aligned_model_pending",
        "source": episode.evaluation_contract_format,
        "audit_scope": "source_model_state",
        "model_state_schema": model_schema,
        "wire_state_names": list(metadata["state_names"]),
        "runtime_velocity_before_alignment": actual[:3].tolist(),
        "source_velocity": expected_wire[:3].tolist(),
        "effective_source_velocity": expected_velocity.tolist(),
        "zero_first_non_settle_base_velocity": bool(
            zero_first_non_settle_base_velocity
        ),
        "max_non_velocity_abs_error": max_non_velocity_abs_error,
        "atol": _SOURCE_STATE_ALIGNMENT_ATOL,
        "expected_model_state_indices": list(range(len(expected_model))),
        "expected_model_state_values": effective_expected_model.tolist(),
    }


def _update_state_audits(
    state_audit: "_StateAuditAccumulator | None",
    response: dict[str, Any],
    source_alignment: dict[str, Any] | None,
) -> None:
    payload = response.get("state_audit")
    if state_audit is not None:
        state_audit.update(payload)
    if source_alignment is None or source_alignment["status"] == "passed":
        return
    if not isinstance(payload, dict):
        raise ValueError(
            "Policy inference response is missing the source model-state audit"
        )
    schema = source_alignment["model_state_schema"]
    if payload.get("schema") != schema:
        raise ValueError(f"Expected state_audit schema {schema}")
    try:
        actual_all = np.asarray(payload.get("values"), dtype=np.float32)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Invalid source model-state audit values") from exc
    if schema == "joint22" and actual_all.shape != (22,):
        raise ValueError("Expected 22 joint22 audit values")
    indices = np.asarray(
        source_alignment.pop("expected_model_state_indices"), dtype=np.int64
    )
    expected = np.asarray(
        source_alignment.pop("expected_model_state_values"), dtype=np.float32
    )
    if (
        actual_all.ndim != 1
        or indices.shape != expected.shape
        or len(indices) == 0
        or int(indices.min()) < 0
        or int(indices.max()) >= len(actual_all)
        or not np.isfinite(actual_all).all()
    ):
        raise ValueError(
            "Invalid source model-state audit values: "
            f"actual={actual_all.shape}, indices={indices.shape}, "
            f"expected={expected.shape}"
        )
    actual = actual_all[indices]
    error = np.abs(actual - expected)
    max_abs_error = float(np.max(error))
    source_alignment["max_model_state_abs_error"] = max_abs_error
    if max_abs_error > float(source_alignment["atol"]):
        source_alignment["status"] = "failed"
        raise RuntimeError(
            "Training/evaluation initial model-state mismatch: "
            f"max_abs_error={max_abs_error}, atol={source_alignment['atol']}"
        )
    source_alignment["status"] = "passed"


def _history_sampling_owner(metadata: dict[str, Any]) -> str:
    """History is stored and sampled exclusively by the model server."""
    enabled = (int(metadata.get("max_history_head_images", 0)) > 0
               or int(metadata.get("action_history_horizon", 0)) > 0)
    expected = "policy_server" if enabled else "none"
    configured = metadata.get("history_sampling_owner", "none")
    if configured != expected:
        raise ValueError(
            f"history_sampling_owner must be {expected!r}, got {configured!r}; "
            "history-enabled policies must explicitly declare policy_server")
    return expected


def _state_audit_enabled(metadata: dict[str, Any]) -> bool:
    return metadata.get("state_audit_enabled") is True


def _state_audit_metadata_mismatches(
    metadata: dict[str, Any],
) -> dict[str, tuple[Any, Any]]:
    mismatches: dict[str, tuple[Any, Any]] = {}
    declared = metadata.get("state_audit_enabled")
    advanced_action_protocol = bool(
        int(metadata.get("action_history_horizon", 0))
        or int(metadata.get("action_prefix_horizon", 0))
        or metadata.get("supports_inference_time_rtc")
    )
    if declared is not None and declared is not True:
        mismatches["state_audit_enabled"] = (declared, True)
    if advanced_action_protocol and not _state_audit_enabled(metadata):
        mismatches["state_audit_enabled"] = (
            declared,
            "True for policies that use advanced action protocols",
        )
    if not _state_audit_enabled(metadata):
        return mismatches

    model_state_schema = str(metadata.get("model_state_schema", ""))
    model_state_names = metadata.get("model_state_names")
    state_q01 = np.asarray(metadata.get("state_q01"), dtype=np.float32)
    state_q99 = np.asarray(metadata.get("state_q99"), dtype=np.float32)
    if metadata.get("state_stats_schema") != model_state_schema:
        mismatches["state_stats_schema"] = (
            metadata.get("state_stats_schema"),
            model_state_schema,
        )
    if not isinstance(model_state_names, list) or not model_state_names:
        mismatches["model_state_names"] = (model_state_names, "a non-empty list")
    else:
        expected_state_shape = (len(model_state_names),)
        if (
            state_q01.shape != expected_state_shape
            or state_q99.shape != expected_state_shape
            or not np.isfinite(state_q01).all()
            or not np.isfinite(state_q99).all()
            or np.any(state_q99 <= state_q01)
        ):
            mismatches["state_q01/state_q99"] = (
                (state_q01.shape, state_q99.shape),
                f"finite increasing arrays with shape {expected_state_shape}",
            )
    from long_horizon_vla.runtime.policy_client import valid_urdf_digest

    runtime_urdf_sha256 = metadata.get("runtime_urdf_sha256")
    if not valid_urdf_digest(runtime_urdf_sha256):
        mismatches["runtime_urdf_sha256"] = (
            runtime_urdf_sha256,
            "a SHA256 hex digest",
        )
    inactive_left_width = metadata.get("inactive_left_gripper_width")
    if (
        not isinstance(inactive_left_width, int | float)
        or not np.isfinite(float(inactive_left_width))
        or not np.isclose(float(inactive_left_width), 0.0, atol=1e-9, rtol=0.0)
    ):
        mismatches["inactive_left_gripper_width"] = (
            inactive_left_width,
            0.0,
        )
    return mismatches


def _validate_metadata(metadata: dict[str, Any], replan_steps: int) -> None:
    observation_schema = metadata.get("observation_schema")
    if observation_schema == MOMANIP_COMPACT_OBSERVATION_SCHEMA:
        state_names = STATE_NAMES
        valid_gripper_modes = ("binary", "zero")
    elif observation_schema == MOMANIP_OPENPI_OBSERVATION_SCHEMA:
        state_names = OPENPI_STATE_NAMES
        valid_gripper_modes = ("width",)
    else:
        state_names = ()
        valid_gripper_modes = ()
    expected = {
        "protocol_version": 1,
        "action_schema": MOMANIP_DELTA_EEF_ACTION_SCHEMA,
        "output_action_dim": len(ACTION_NAMES),
        "state_dim": len(state_names),
        "action_names": list(ACTION_NAMES),
        "state_names": list(state_names),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if not state_names:
        mismatches["observation_schema"] = (
            observation_schema,
            f"{MOMANIP_COMPACT_OBSERVATION_SCHEMA} or "
            f"{MOMANIP_OPENPI_OBSERVATION_SCHEMA}",
        )
    gripper_state_mode = metadata.get("gripper_state_mode", "binary")
    if gripper_state_mode not in valid_gripper_modes:
        mismatches["gripper_state_mode"] = (
            gripper_state_mode,
            " or ".join(valid_gripper_modes),
        )
    horizon = int(metadata.get("action_horizon", 0))
    if horizon < replan_steps:
        mismatches["action_horizon"] = (horizon, f">={replan_steps}")
    image_keys = metadata.get("image_keys")
    if not isinstance(image_keys, list) or not image_keys:
        mismatches["image_keys"] = (image_keys, "a non-empty list")
    history_key = metadata.get("history_head_image_key")
    if (
        history_key is not None
        and isinstance(image_keys, list)
        and history_key not in image_keys
    ):
        mismatches["history_head_image_key"] = (history_key, "one of image_keys")
    max_history_images = int(metadata.get("max_history_head_images", 0))
    if max_history_images < 0:
        mismatches["max_history_head_images"] = (max_history_images, ">= 0")
    action_history_horizon = int(metadata.get("action_history_horizon", 0))
    if action_history_horizon < 0:
        mismatches["action_history_horizon"] = (action_history_horizon, ">= 0")
    action_prefix_horizon = int(metadata.get("action_prefix_horizon", 0))
    if action_prefix_horizon < 0:
        mismatches["action_prefix_horizon"] = (action_prefix_horizon, ">= 0")
    if action_prefix_horizon and action_history_horizon:
        mismatches["action_conditioning"] = (
            (action_history_horizon, action_prefix_horizon),
            "at most one of action_history_horizon/action_prefix_horizon is non-zero",
        )
    if action_prefix_horizon and replan_steps <= action_prefix_horizon:
        mismatches["replan_steps"] = (replan_steps, f"> {action_prefix_horizon}")
    model_action_horizon = int(
        metadata.get(
            "model_action_horizon",
            horizon + action_history_horizon + action_prefix_horizon,
        )
    )
    expected_model_horizon = horizon + action_history_horizon + action_prefix_horizon
    if model_action_horizon != expected_model_horizon:
        mismatches["model_action_horizon"] = (
            model_action_horizon,
            expected_model_horizon,
        )
    history_sampling_owner = _history_sampling_owner(metadata)
    if history_sampling_owner == "policy_server":
        if int(metadata.get("history_stream_protocol_version", 0)) != 1:
            mismatches["history_stream_protocol_version"] = (
                metadata.get("history_stream_protocol_version"),
                1,
            )
        if not bool(metadata.get("history_stream_requires_end", False)):
            mismatches["history_stream_requires_end"] = (
                metadata.get("history_stream_requires_end"),
                True,
            )
    mismatches.update(_state_audit_metadata_mismatches(metadata))
    if mismatches:
        raise ValueError(f"Policy server metadata mismatch: {mismatches}")


def _validate_actions(value: Any, metadata: dict[str, Any]) -> np.ndarray:
    actions = np.asarray(value, dtype=np.float32)
    expected = (int(metadata["action_horizon"]), len(ACTION_NAMES))
    if actions.shape != expected:
        raise ValueError(f"Expected action chunk {expected}, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Policy returned non-finite actions")
    return actions


def _safe_hold_action(state: np.ndarray, metadata: dict[str, Any]) -> np.ndarray:
    """No base/EEF motion while preserving measured torso and gripper state."""
    state_names = [str(value) for value in metadata["state_names"]]
    required = ("torso_lift", "right_gripper_width")
    missing = [name for name in required if name not in state_names]
    if missing:
        raise ValueError(
            f"Queued-prefix bootstrap requires OpenPI state fields: {missing}"
        )
    value = np.zeros(len(ACTION_NAMES), dtype=np.float32)
    value[ACTION_NAMES.index("torso_lift_target")] = float(
        state[state_names.index("torso_lift")]
    )
    value[ACTION_NAMES.index("right_gripper_closed")] = float(
        state[state_names.index("right_gripper_width")] <= 0.0625
    )
    return value


class _StateAuditAccumulator:
    def __init__(
        self,
        metadata: dict[str, Any],
        *,
        warmup_samples: int,
        max_outside_fraction_per_dim: float,
    ) -> None:
        self.schema = str(metadata["model_state_schema"])
        self.names = tuple(str(value) for value in metadata["model_state_names"])
        # The policy server computes and serializes this audit in float32.  Keep
        # the verifier in the same numeric domain: recomputing the threshold in
        # float64 can flip the mask for values on a q01/q99 +/- tolerance
        # rounding boundary.
        self.q01 = np.asarray(metadata["state_q01"], dtype=np.float32)
        self.q99 = np.asarray(metadata["state_q99"], dtype=np.float32)
        self.abs_tolerance = float(metadata["state_audit_abs_tolerance"])
        self.warmup_samples = int(warmup_samples)
        self.max_outside_fraction_per_dim = float(max_outside_fraction_per_dim)
        self.samples = 0
        self.minimum = np.full(len(self.names), np.inf, dtype=np.float64)
        self.maximum = np.full(len(self.names), -np.inf, dtype=np.float64)
        self.outside_counts = np.zeros(len(self.names), dtype=np.int64)

    def update(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("Policy inference response is missing state_audit")
        if payload.get("schema") != self.schema:
            raise ValueError(
                "State audit schema mismatch: "
                f"{payload.get('schema')!r} != {self.schema!r}"
            )
        values = np.asarray(payload.get("values"), dtype=np.float32)
        outside = np.asarray(payload.get("outside_q01_q99"), dtype=bool)
        expected = (len(self.names),)
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(
                f"State audit values must be finite with shape {expected}, "
                f"got {values.shape}"
            )
        if outside.shape != expected:
            raise ValueError(
                f"State audit clipping mask must have shape {expected}, "
                f"got {outside.shape}"
            )
        expected_outside = (values < self.q01 - self.abs_tolerance) | (
            values > self.q99 + self.abs_tolerance
        )
        if not np.array_equal(outside, expected_outside):
            raise ValueError(
                "Policy state audit clipping mask does not match published q01/q99"
            )
        self.samples += 1
        self.minimum = np.minimum(self.minimum, values)
        self.maximum = np.maximum(self.maximum, values)
        self.outside_counts += outside.astype(np.int64)

    def violating_dimensions(self) -> list[dict[str, Any]]:
        if self.samples < self.warmup_samples:
            return []
        fractions = self.outside_counts / self.samples
        return [
            {
                "index": index,
                "name": self.names[index],
                "outside_fraction": float(fractions[index]),
                "observed_min": float(self.minimum[index]),
                "observed_max": float(self.maximum[index]),
                "training_q01": float(self.q01[index]),
                "training_q99": float(self.q99[index]),
            }
            for index in range(len(self.names))
            if fractions[index] > self.max_outside_fraction_per_dim
        ]

    def enforce(self) -> None:
        violations = self.violating_dimensions()
        if violations:
            raise RuntimeError(
                "Systematic train/eval model-state mismatch detected: "
                + json.dumps(violations, ensure_ascii=False)
            )

    def summary(self) -> dict[str, Any]:
        violations = self.violating_dimensions()
        if self.samples == 0:
            status = "missing"
            minimum = maximum = outside_fractions = None
        else:
            status = (
                "insufficient"
                if self.samples < self.warmup_samples
                else ("failed" if violations else "passed")
            )
            minimum = self.minimum.tolist()
            maximum = self.maximum.tolist()
            outside_fractions = (self.outside_counts / self.samples).tolist()
        return {
            "status": status,
            "schema": self.schema,
            "state_names": list(self.names),
            "samples": self.samples,
            "training_q01": self.q01.tolist(),
            "training_q99": self.q99.tolist(),
            "observed_min": minimum,
            "observed_max": maximum,
            "outside_counts": self.outside_counts.tolist(),
            "outside_fractions": outside_fractions,
            "warmup_samples": self.warmup_samples,
            "max_outside_fraction_per_dim": self.max_outside_fraction_per_dim,
            "abs_tolerance": self.abs_tolerance,
            "violating_dimensions": violations,
        }


def _audit_initial_grippers(
    env: MomanipSceneEnv,
    observation: dict[str, Any],
    info: dict[str, Any],
    *,
    target_left_width: float,
    dataset_start_mode: str = "first_non_settle",
    initial_right_gripper_width: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    simulator = env._require_simulator()
    robot = simulator.get_robot(info["robot_prim_path"])
    left_width = float(robot.get_gripper_width("left_gripper"))
    right_width = float(robot.get_gripper_width("right_gripper"))
    if not np.isfinite([left_width, right_width]).all():
        raise RuntimeError(
            "Initial gripper widths must be finite: "
            f"left={left_width}, right={right_width}"
        )
    if dataset_start_mode not in {"fixed", "first_non_settle"}:
        raise ValueError(f"Unsupported dataset_start_mode={dataset_start_mode!r}")
    right_width_before = right_width
    if initial_right_gripper_width is not None:
        if not np.isfinite(initial_right_gripper_width) or not (
            0.0 <= initial_right_gripper_width <= 0.12
        ):
            raise ValueError("initial_right_gripper_width must be finite and in [0, 0.12] meters")
        # Update both the physical joints and their drive targets, without a
        # physics step that would move the rest of the restored scene. The next
        # renderer sync reads this same state; get_obs refreshes proprioception.
        robot.set_gripper_width(
            "right_gripper", initial_right_gripper_width, immediate=True
        )
        # get_obs() reads BaseSimEnv's cached snapshot. A direct joint write
        # does not invalidate it: without this refresh, state reads the closed
        # live gripper while the first policy RGB still renders the open source.
        env._latest_snapshot = simulator.get_physics_snapshot()
        observation = env.get_obs()
        right_width = float(robot.get_gripper_width("right_gripper"))
        if (
            not np.isfinite(right_width)
            or abs(right_width - initial_right_gripper_width) > _SOURCE_STATE_ALIGNMENT_ATOL
        ):
            raise RuntimeError(
                f"Initial right gripper override failed: requested={initial_right_gripper_width}, "
                f"actual={right_width}"
            )
    if dataset_start_mode == "first_non_settle":
        # Preserve the complete source snapshot. Phase-filtered training removes
        # settle samples but does not synthesize a fixed right-open gripper; the
        # first valid vln_nav frame may legitimately have either gripper state.
        # The checkpoint-matched state audit below remains responsible for
        # detecting out-of-distribution state values.
        audit_mode = "audit_restored_snapshot"
    else:
        # A fixed start preserves the complete selected snapshot. Its gripper
        # widths are part of that source state and must not be replaced by the
        # post-settle left-closed/right-open protocol.
        audit_mode = "audit_restored_fixed_snapshot"
    if initial_right_gripper_width is not None:
        audit_mode = "override_restored_right_gripper"
    return observation, {
        "mode": audit_mode,
        "dataset_start_mode": dataset_start_mode,
        "target_width": None,
        "before_width": left_width,
        "after_width": left_width,
        "left_width": left_width,
        "right_width": right_width,
        "left_width_atol": None,
        "right_width_before": right_width_before,
        "initial_right_gripper_protocol": (
            _INITIAL_RIGHT_GRIPPER_PROTOCOL if initial_right_gripper_width is not None else None
        ),
        "target_right_width": initial_right_gripper_width,
        "right_width_atol": (
            _SOURCE_STATE_ALIGNMENT_ATOL if initial_right_gripper_width is not None else None
        ),
    }


def _update_run_manifest_audits(
    path: Path,
    *,
    state_audit: _StateAuditAccumulator | None,
    left_gripper_alignments: list[dict[str, Any]],
    source_initial_state_alignments: list[dict[str, Any]],
    dataset_vln_ghost_audits: list[dict[str, Any]],
) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["state_audit"] = state_audit.summary() if state_audit is not None else None
    payload["initial_gripper_audit"] = left_gripper_alignments
    payload["initial_source_state_audit"] = source_initial_state_alignments
    payload["dataset_vln_ghost_audit"] = dataset_vln_ghost_audits
    # Retain the original key so existing report readers remain compatible.
    payload["left_gripper_alignment"] = left_gripper_alignments
    _write_json(path, payload)


def _write_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary_path.replace(path)


def _open_video_writer(
    path: Path,
    *,
    image_size: tuple[int, int],
    camera_count: int,
    fps: float,
    status_panel_height: int = 0,
) -> cv2.VideoWriter:
    height, width = image_size
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * camera_count, height + int(status_panel_height)),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to open evaluation video writer: {path}")
    return writer


def _write_video_frame(
    writer: cv2.VideoWriter,
    images: dict[str, np.ndarray],
    image_keys: list[str],
    image_size: tuple[int, int] | None = None,
    status: dict[str, Any] | None = None,
    status_panel_height: int = 0,
) -> None:
    video_images = []
    for key in image_keys:
        image = images[key]
        if image_size is not None and image.shape[:2] != image_size:
            height, width = image_size
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        video_images.append(image)
    rgb_mosaic = np.concatenate(video_images, axis=1)
    if status_panel_height:
        panel = _render_video_status_panel(
            width=rgb_mosaic.shape[1],
            height=int(status_panel_height),
            status=status or {},
        )
        rgb_mosaic = np.concatenate([rgb_mosaic, panel], axis=0)
    writer.write(cv2.cvtColor(rgb_mosaic, cv2.COLOR_RGB2BGR))


def _status_text(value: Any) -> str:
    return "PASS" if bool(value) else "FAIL"


def _video_instruction_lines(instruction: str, width: int) -> list[str]:
    """Wrap the exact policy prompt to the available video width."""
    if not instruction.strip():
        return []
    lines = []
    line = ""
    for word in ("Instruction: " + " ".join(instruction.split())).split(" "):
        candidate = f"{line} {word}" if line else word
        if line and cv2.getTextSize(candidate, _VIDEO_TEXT_FONT, 0.42, 1)[0][0] > width - 16:
            lines.append(line)
            line = ""
        # Also handle a single long identifier without clipping it.
        for char in ((" " if line else "") + word):
            if line and cv2.getTextSize(line + char, _VIDEO_TEXT_FONT, 0.42, 1)[0][0] > width - 16:
                lines.append(line)
                line = ""
            line += char
    if line:
        lines.append(line)
    return lines


def _video_panel_height(instruction: str, width: int) -> int:
    return _VIDEO_STATUS_PANEL_HEIGHT + 20 * len(_video_instruction_lines(instruction, width))


def _put_video_tokens(
    image: np.ndarray,
    *,
    y: int,
    tokens: list[tuple[str, tuple[int, int, int]]],
    x: int = 8,
) -> None:
    for text, color in tokens:
        cv2.putText(
            image,
            text,
            (x, y),
            _VIDEO_TEXT_FONT,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
        text_width = cv2.getTextSize(text, _VIDEO_TEXT_FONT, 0.42, 1)[0][0]
        x += text_width + 8


def _render_video_status_panel(
    *,
    width: int,
    height: int,
    status: dict[str, Any],
) -> np.ndarray:
    """Render the per-frame task decision state below the RGB mosaic."""
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    green = (80, 230, 110)
    red = (245, 90, 90)
    white = (235, 235, 235)
    yellow = (250, 205, 70)

    step = int(status.get("step", 0))
    max_steps = int(status.get("max_steps", 0))
    phase = str(status.get("phase") or "unknown")
    failure_reason = status.get("failure_reason")
    _put_video_tokens(
        panel,
        y=18,
        tokens=[
            (f"step {step:04d}/{max_steps:04d}", white),
            (f"phase={phase}", white),
            (
                f"task_success={_status_text(status.get('success'))}",
                green if status.get("success") else red,
            ),
            (f"failure={failure_reason or '-'}", red if failure_reason else white),
        ],
    )

    condition_tokens: list[tuple[str, tuple[int, int, int]]] = []
    for label, key in (
        ("grasped", "grasped"),
        ("eef_rest", "eef_at_rest"),
        ("joint_reset", "right_arm_at_reset"),
    ):
        passed = bool(status.get(key, False))
        condition_tokens.append(
            (f"{label}={_status_text(passed)}", green if passed else red)
        )
    hold = int(status.get("within_tolerance_steps") or 0)
    hold_target = int(status.get("success_hold_steps") or 0)
    condition_tokens.append((f"hold={hold}/{hold_target}", yellow))
    condition_tokens.append(
        (
            f"lifted_once={int(bool(status.get('lifted_once', False)))}",
            yellow,
        )
    )
    _put_video_tokens(panel, y=45, tokens=condition_tokens)

    obj_to_tcp = status.get("obj_to_tcp")
    joint_error = status.get("right_arm_reset_joint_error")
    gripper_width = status.get("measured_right_gripper_width")
    eef_distance = status.get("eef_dist_to_rest")
    eef_tolerance = status.get("right_eef_base_pos_tolerance")
    joint_tolerance = status.get("right_arm_reset_joint_tolerance")
    reset_tokens = [
        (
            "EEF reset: "
            + (
                f"{float(eef_distance):.3f}m"
                if isinstance(eef_distance, (int, float))
                else "-"
            )
            + " <= "
            + (
                f"{float(eef_tolerance):.3f}m"
                if isinstance(eef_tolerance, (int, float))
                else "-"
            ),
            green if status.get("eef_at_rest") else red,
        ),
        (
            "Joint reset: "
            + (
                f"{float(joint_error):.3f}rad"
                if isinstance(joint_error, (int, float))
                else "-"
            )
            + " <= "
            + (
                f"{float(joint_tolerance):.3f}rad"
                if isinstance(joint_tolerance, (int, float))
                else "-"
            ),
            green if status.get("right_arm_at_reset") else red,
        ),
    ]
    _put_video_tokens(panel, y=72, tokens=reset_tokens)

    diagnostic_tokens = [
        (
            f"obj_tcp={float(obj_to_tcp):.3f}m"
            if isinstance(obj_to_tcp, (int, float))
            else "obj_tcp=-",
            white,
        ),
        (
            f"gripper={float(gripper_width):.3f}m"
            if isinstance(gripper_width, (int, float))
            else "gripper=-",
            white,
        ),
        (
            "contacts(L/R)="
            f"{int(bool(status.get('left_finger_target_contact', False)))}/"
            f"{int(bool(status.get('right_finger_target_contact', False)))}",
            yellow,
        ),
    ]
    _put_video_tokens(panel, y=99, tokens=diagnostic_tokens)
    for index, line in enumerate(_video_instruction_lines(str(status.get("language_instruction") or ""), width)):
        _put_video_tokens(panel, y=_VIDEO_STATUS_PANEL_HEIGHT + 15 + 20 * index, tokens=[(line, white)])
    return panel


def _finalize_video(raw_path: Path, output_path: Path) -> None:
    encoded_path = output_path.with_name(f".{output_path.stem}.encoded.mp4")
    encoded_path.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_path),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(encoded_path),
            ],
            check=True,
        )
        encoded_path.replace(output_path)
        raw_path.unlink()
    except Exception:
        encoded_path.unlink(missing_ok=True)
        raise


def main() -> None:
    # Isaac/NumPy can spend a long time in native code where SIGINT does not
    # produce a useful Python traceback.  SIGUSR1 provides an on-demand dump of
    # every Python thread without terminating a long-running evaluation.
    faulthandler.enable(file=sys.stderr, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(
            signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False
        )

    args = _parse_args()
    from long_horizon_vla.utils.momanip_eval_assets import (
        require_asset_binding, resolve_eef_rest_target_profile,
    )
    asset_binding = require_asset_binding(args.scene_config, args.navmesh_path, args.scene_obstacles)
    bound_robot = asset_binding.get("galbot_asset_profile", "legacy")
    args.closed_loop_eef_base_pos_target_profile = resolve_eef_rest_target_profile(
        bound_robot, args.closed_loop_eef_base_pos_target_profile
    )
    render_profile = _RENDER_PROFILES[args.render_profile]
    if (args.dataset_root is None) != (args.episodes is None):
        raise ValueError("--dataset-root and --episodes must be provided together")
    instruction_override_values = (
        args.language_instruction_override,
        args.language_instruction_episode_uuid,
        args.language_instruction_source,
        args.language_instruction_sha256,
    )
    if any(value is not None for value in instruction_override_values) and not all(
        value is not None for value in instruction_override_values
    ):
        raise ValueError(
            "Language instruction override requires instruction, episode UUID, "
            "source, and SHA-256 together"
        )
    if args.language_instruction_override is not None and (
        args.dataset_root is None or args.episodes is None or len(args.episodes) != 1
    ):
        raise ValueError(
            "Language instruction override requires exactly one dataset episode"
        )
    if args.dataset_start_frame < 0:
        raise ValueError("--dataset-start-frame must be non-negative")
    if args.dataset_start_mode != "fixed" and args.dataset_root is None:
        raise ValueError(
            "--dataset-start-mode=first_non_settle requires --dataset-root "
            "and --episodes"
        )
    dataset_episodes = (
        load_dataset_episodes(args.dataset_root, args.episodes)
        if args.dataset_root is not None and args.episodes is not None
        else None
    )
    if args.initial_right_gripper_width is not None:
        if not np.isfinite(args.initial_right_gripper_width) or not (
            0.0 <= args.initial_right_gripper_width <= 0.12
        ):
            raise ValueError("--initial-right-gripper-width must be finite and in [0, 0.12] meters")
        if dataset_episodes is None or any(
            episode.source_model_state("joint22") is not None
            for episode in dataset_episodes
        ):
            raise ValueError(
                "--initial-right-gripper-width requires legacy dataset snapshots "
                "without a frozen source-model-state contract"
            )
    if (
        args.zero_first_non_settle_base_velocity
        and args.dataset_start_mode != "first_non_settle"
        and not is_v06(dataset_episodes)
    ):
        raise ValueError(
            "--zero-first-non-settle-base-velocity requires "
            "--dataset-start-mode=first_non_settle"
        )
    validate_capsules(dataset_episodes, args)
    if dataset_episodes is not None:
        validate_dataset_scene_config(dataset_episodes, args.scene_config)
    episode_count = (
        len(dataset_episodes) if dataset_episodes is not None else args.num_episodes
    )
    if (
        episode_count <= 0
        or args.max_steps <= 0
        or (args.control_dt is not None and args.control_dt <= 0.0)
    ):
        raise ValueError("num-episodes, max-steps, and control-dt must be positive")
    if (
        not np.isfinite(args.closed_loop_eef_base_pos_tolerance)
        or args.closed_loop_eef_base_pos_tolerance <= 0.0
    ):
        raise ValueError(
            "closed-loop-eef-base-pos-tolerance must be positive and finite"
        )
    if args.state_audit_warmup_samples <= 0:
        raise ValueError("state-audit-warmup-samples must be positive")
    if not 0.0 < args.state_audit_max_outside_fraction_per_dim <= 1.0:
        raise ValueError(
            "state-audit-max-outside-fraction-per-dim must be in (0, 1]"
        )
    if args.gripper_close_lookahead <= 0 or args.commit_max_obj_to_tcp <= 0.0:
        raise ValueError(
            "gripper-close-lookahead and commit-max-obj-to-tcp must be positive"
        )
    if args.commit_gripper_close_lead_steps < 0:
        raise ValueError("commit-gripper-close-lead-steps must be non-negative")
    if args.commit_eef_position_scale <= 0.0 or args.commit_eef_rotation_scale <= 0.0:
        raise ValueError("commit EEF scales must be positive")
    for name in (
        "eef_reanchor_position_threshold",
        "eef_reanchor_rotation_threshold",
    ):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0.0):
            raise ValueError(f"{name.replace('_', '-')} must be positive and finite")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    heartbeat("startup")
    episode_path = args.output_dir / "episodes.jsonl"
    episode_path.unlink(missing_ok=True)
    (args.output_dir / "summary.json").unlink(missing_ok=True)

    client = WebsocketPolicyClient(args.host, args.port)
    metadata = client.metadata
    from long_horizon_vla.utils.momanip_eval_assets import validate_policy_assets
    validate_policy_assets(metadata, asset_binding)
    replan_steps = (
        args.replan_steps
        if args.replan_steps is not None
        else int(metadata.get("recommended_replan_steps", 1))
    )
    if replan_steps <= 0:
        raise ValueError("replan-steps must be positive")
    _validate_metadata(metadata, replan_steps)
    if dataset_episodes is not None and not bool(
        metadata.get("accepts_native_image_size", False)
    ):
        raise ValueError(
            "Dataset evaluation requires accepts_native_image_size=true so the "
            "policy applies the same aspect-preserving ResizeImages transform "
            "used during training"
        )
    _validate_source_episode_runtime_contract(
        dataset_episodes,
        metadata,
        render_profile=render_profile,
        kinematic_chassis_pose=args.kinematic_chassis_pose,
        dataset_vln_ghost_navigation=args.dataset_vln_ghost_navigation,
    )
    control_dt = float(
        args.control_dt
        if args.control_dt is not None
        else metadata.get("control_dt", 0.1)
    )
    if control_dt <= 0.0 or not np.isfinite(control_dt):
        raise ValueError(
            f"Resolved control_dt must be positive and finite, got {control_dt}"
        )
    if "sample_hz" in metadata:
        sample_hz = float(metadata["sample_hz"])
        expected_sample_hz = 1.0 / control_dt
        if not np.isfinite(sample_hz) or not np.isclose(
            sample_hz, expected_sample_hz, rtol=0.0, atol=1e-6
        ):
            raise ValueError(
                f"Policy sample_hz={sample_hz} does not match "
                f"resolved control_dt={control_dt} ({expected_sample_hz} Hz)"
            )
    image_keys = [str(key) for key in metadata["image_keys"]]
    image_size = tuple(int(value) for value in metadata["image_size"])
    if len(image_size) != 2:
        raise ValueError(f"Invalid policy image_size: {image_size}")
    history_head_image_key = str(
        metadata.get("history_head_image_key", image_keys[0])
    )
    history_sampling_owner = _history_sampling_owner(metadata)
    model_side_history = history_sampling_owner == "policy_server"
    temporal_history_enabled = (
        int(metadata.get("max_history_head_images", 0)) > 0
        or int(metadata.get("action_history_horizon", 0)) > 0
    )
    action_prefix_horizon = int(metadata.get("action_prefix_horizon", 0))
    simulated_response_delay_steps = int(
        args.simulated_response_delay_steps
        if args.simulated_response_delay_steps is not None
        else (
            _DEFAULT_RESPONSE_AVAILABLE_AFTER_STEPS
            if action_prefix_horizon
            else 0
        )
    )
    if simulated_response_delay_steps < 0:
        raise ValueError("simulated-response-delay-steps must be non-negative")
    if not action_prefix_horizon and simulated_response_delay_steps:
        raise ValueError("simulated response delay requires an action-prefix policy")
    if action_prefix_horizon:
        if temporal_history_enabled:
            raise ValueError(
                "Asynchronous queued-prefix evaluation cannot share one websocket "
                "with temporal history updates"
            )
        if args.commit_on_gripper_close:
            raise ValueError(
                "commit-on-gripper-close is not supported by queued-prefix scheduling"
            )
        if simulated_response_delay_steps >= replan_steps:
            raise ValueError(
                "simulated-response-delay-steps must be shorter than replan_steps: "
                f"{simulated_response_delay_steps} >= {replan_steps}"
            )
        required_old_plan_steps = replan_steps + max(
            0, simulated_response_delay_steps - action_prefix_horizon
        )
        prediction_horizon = int(metadata["action_horizon"])
        if required_old_plan_steps > prediction_horizon:
            raise ValueError(
                "Policy output has no old-plan tail for the configured late response: "
                f"required={required_old_plan_steps}, available={prediction_horizon}"
            )
    history_session_id = str(args.output_dir.resolve())
    eef_reference_mode = args.eef_reference_mode or args.action_reference_mode
    base_reference_mode = args.base_reference_mode or args.action_reference_mode
    galbot_asset_profile = get_momanip_galbot_asset_profile().name
    run_manifest_path = args.output_dir / "run_manifest.json"
    manifest_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    manifest_args["episode_warmup_render_steps"] = (
        render_profile.episode_warmup_render_steps
    )
    manifest_args["render_substeps"] = render_profile.render_substeps
    manifest_args["dataset_vln_handoff_policy"] = (
        _dataset_vln_handoff_policy_contract()
        if args.dataset_vln_ghost_navigation
        else None
    )
    if args.language_instruction_override is not None:
        manifest_args["language_instruction_override"] = None
    if args.closed_loop_success_mode == "legacy_joint_reset":
        # Preserve pre-existing evaluator manifests unless the caller explicitly
        # opts into the formal-only success protocol.
        manifest_args.pop("closed_loop_success_mode", None)
        manifest_args.pop("closed_loop_eef_base_pos_target_profile", None)
        manifest_args.pop("closed_loop_eef_base_pos_tolerance", None)
    _write_json(
        run_manifest_path,
        {
            "args": manifest_args,
            "whole_body_controller": {"backend": "original"},
            "policy_metadata": metadata,
            "simulator_evaluator_source": str(Path(__file__).resolve()),
            "galbot_asset_profile": galbot_asset_profile,
            "resolved_replan_steps": replan_steps,
            "resolved_simulated_response_delay_steps": simulated_response_delay_steps,
            "resolved_control_dt": control_dt,
            "resolved_render_profile": render_profile.name,
            "initial_right_gripper_protocol": (
                _INITIAL_RIGHT_GRIPPER_PROTOCOL if args.initial_right_gripper_width is not None else None
            ),
            "fail_on_distractor_contact": False if is_v06(dataset_episodes) else None,
            "fail_on_distractor_displacement": False if is_v06(dataset_episodes) else None,
            "closed_loop_grasp_protocol": (
                "stable_reference_refresh_2mm_v2"
                if args.closed_loop_success_mode == "eef_stable_hold" else None
            ),
            "evaluation_assets": asset_binding,
            "video_instruction_overlay": True,
            "resolved_closed_loop_eef_base_pos_target_profile": (
                args.closed_loop_eef_base_pos_target_profile
                if args.closed_loop_success_mode == "eef_stable_hold"
                else None
            ),
            "resolved_closed_loop_eef_base_pos_target_m": (
                list(
                    CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES[
                        args.closed_loop_eef_base_pos_target_profile
                    ]
                )
                if args.closed_loop_success_mode == "eef_stable_hold"
                else None
            ),
            "resolved_closed_loop_eef_base_pos_tolerance_m": (
                args.closed_loop_eef_base_pos_tolerance
                if args.closed_loop_success_mode == "eef_stable_hold"
                else None
            ),
            "resolved_eef_reference_mode": eef_reference_mode,
            "resolved_base_reference_mode": base_reference_mode,
            "resolved_kinematic_chassis_pose": bool(
                args.kinematic_chassis_pose
            ),
            "resolved_kinematic_chassis_execution_policy": (
                _DATASET_VLN_CHASSIS_EXECUTION_POLICY
                if args.kinematic_chassis_pose
                and args.dataset_vln_ghost_navigation
                else (
                    "always_kinematic"
                    if args.kinematic_chassis_pose
                    else "always_dynamic"
                )
            ),
            "resolved_dataset_vln_ghost_navigation": bool(
                args.dataset_vln_ghost_navigation
            ),
            "resolved_dataset_vln_handoff_policy": (
                _dataset_vln_handoff_policy_contract()
                if args.dataset_vln_ghost_navigation
                else None
            ),
            "resolved_ik_validation_profile": args.ik_validation_profile,
            "resolved_instruction_source": args.language_instruction_source,
            "resolved_instruction_sha256": args.language_instruction_sha256,
            "resolved_instruction_episode_uuid": (
                args.language_instruction_episode_uuid
            ),
        },
    )

    # Formal labels can contain base/EEF deltas above the controller's old
    # 0.08 m per-step guard. Clipping them changes the learned action contract.
    controller = MomanipDeltaEefController(
        MomanipDeltaEefControllerConfig(
            clip_action=False,
            ik_validation_profile=args.ik_validation_profile,
            ik_position_tolerance=(
                0.05 if args.ik_validation_profile == "legacy" else 0.02
            ),
            integrate_eef_reference=eef_reference_mode != "measured",
            integrate_base_reference=base_reference_mode != "measured",
            kinematic_chassis_pose=args.kinematic_chassis_pose,
            eef_reanchor_position_threshold=args.eef_reanchor_position_threshold,
            eef_reanchor_rotation_threshold=args.eef_reanchor_rotation_threshold,
        )
    )
    state_builder = MomanipCompactObservationBuilder(
        gripper_state_mode=str(metadata.get("gripper_state_mode", "binary")),
        observation_schema=str(metadata["observation_schema"]),
    )
    task_type = MomanipPickV0_6Task if is_v06(dataset_episodes) else MomanipPickV0Task
    task = task_type(
        _build_task_config(args, dataset_episodes), agent=controller
    )
    render_config = _formal_render_config(render_profile)
    event_manager = None
    if args.render_event_config is not None:
        event_manager = EventManager(
            scope=EventScope.RENDER,
            events=load_events_from_config(
                args.render_event_config, scope=EventScope.RENDER
            ),
        )
    env = MomanipSceneEnv(
        config_path=args.scene_config,
        control_dt=control_dt,
        task=task,
        setup_pyroki_robot=True,
        fail_on_self_collision=args.fail_on_self_collision,
        monitor_self_collision=args.monitor_self_collision,
        add_teleop_sensor=True,
        add_third_person_sensor=(
            args.record_video and args.record_third_person_video
        ),
        render_dt=0.0,
        render_config=render_config,
        event_manager=event_manager,
        record_dt=None,
        headless=True,
    )
    camera_contract_audit = (
        _validate_dataset_camera_contract(dataset_episodes, env, image_keys)
        if render_profile.name == "v125_exact"
        else None
    )
    if camera_contract_audit is not None:
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        run_manifest["camera_contract_audit"] = camera_contract_audit
        _write_json(run_manifest_path, run_manifest)
    successes = 0
    final_grasped_episodes = 0
    max_steps_episodes = 0
    max_steps_final_grasped_episodes = 0
    navigation_entered_target_3m_episodes = 0
    total_action_prefix_deadline_misses = 0
    total_action_prefix_fallback_steps = 0
    started = time.monotonic()
    state_audit = (
        _StateAuditAccumulator(
            metadata,
            warmup_samples=args.state_audit_warmup_samples,
            max_outside_fraction_per_dim=(
                args.state_audit_max_outside_fraction_per_dim
            ),
        )
        if _state_audit_enabled(metadata)
        else None
    )
    left_gripper_alignments: list[dict[str, Any]] = []
    source_initial_state_alignments: list[dict[str, Any]] = []
    dataset_vln_ghost_audits: list[dict[str, Any]] = []
    video_writer: cv2.VideoWriter | None = None
    third_person_video_writer: cv2.VideoWriter | None = None
    evaluation_error: BaseException | None = None
    inference_executor = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="momanip-policy"
        )
        if action_prefix_horizon
        else None
    )
    try:
        sensor_paths: dict[str, str] | None = None
        render_sensor_paths: dict[str, str] | None = None
        for episode_ordinal in range(episode_count):
            episode_started = time.monotonic()
            heartbeat("episode_start", episode=episode_ordinal)
            source_episode = (
                dataset_episodes[episode_ordinal]
                if dataset_episodes is not None
                else None
            )
            logger.info(
                "episode_setup stage=env_reset_start ordinal=%s source_episode=%s",
                episode_ordinal,
                source_episode.episode_name if source_episode is not None else None,
            )
            reset_started = time.monotonic()
            initial_snapshot = None
            source_start_frame: int | None = None
            if source_episode is not None:
                source_start_frame = (
                    source_episode.first_non_settle_frame()
                    if args.dataset_start_mode == "first_non_settle"
                    else args.dataset_start_frame
                )
                initial_snapshot = source_episode.load_snapshot(source_start_frame)
                prepare_dataset_episode(task, source_episode)
            observation, info = env.reset(
                seed=args.seed + episode_ordinal,
                snapshot=initial_snapshot,
            )
            logger.info(
                "episode_setup stage=env_reset_done ordinal=%s elapsed_s=%.3f",
                episode_ordinal,
                time.monotonic() - reset_started,
            )
            if source_episode is not None:
                logger.info(
                    "episode_setup stage=dataset_restore_start ordinal=%s "
                    "source_episode=%s snapshot_index=%s",
                    episode_ordinal,
                    source_episode.episode_name,
                    source_start_frame,
                )
                restore_started = time.monotonic()
                observation, info = restore_dataset_episode(
                    task,
                    env,
                    source_episode,
                    snapshot_index=source_start_frame,
                    initial_snapshot=initial_snapshot,
                    apply_snapshot=False,
                )
                logger.info(
                    "episode_setup stage=dataset_restore_done ordinal=%s "
                    "elapsed_s=%.3f",
                    episode_ordinal,
                    time.monotonic() - restore_started,
                )
            episode_instruction_source, episode_instruction_sha256 = (
                _apply_language_instruction_override(
                    task.task_info,
                    source_episode_uuid=(
                        source_episode.episode_uuid
                        if source_episode is not None
                        else None
                    ),
                    instruction=args.language_instruction_override,
                    expected_episode_uuid=(
                        args.language_instruction_episode_uuid
                    ),
                    instruction_source=args.language_instruction_source,
                    expected_sha256=args.language_instruction_sha256,
                )
            )
            left_gripper_alignment: dict[str, Any] | None = None
            if (
                "inactive_left_gripper_width" in metadata
                or args.initial_right_gripper_width is not None
            ):
                observation, left_gripper_alignment = _audit_initial_grippers(
                    env,
                    observation,
                    info,
                    target_left_width=float(
                        metadata.get("inactive_left_gripper_width", 0.0)
                    ),
                    dataset_start_mode=args.dataset_start_mode,
                    initial_right_gripper_width=args.initial_right_gripper_width,
                )
                left_gripper_alignments.append(
                    {
                        "episode_ordinal": episode_ordinal,
                        "source_start_frame": source_start_frame,
                        **left_gripper_alignment,
                    }
                )
                logger.info(
                    "episode_setup stage=initial_grippers_audited ordinal=%s "
                    "mode=%s left=%.6f right=%.6f expected_left=%s",
                    episode_ordinal,
                    args.dataset_start_mode,
                    left_gripper_alignment["left_width"],
                    left_gripper_alignment["right_width"],
                    left_gripper_alignment["target_width"],
                )
            controller.reset()
            state_builder.reset()
            if sensor_paths is None:
                sensor_paths = _sensor_paths(env, image_keys)
                render_sensor_paths = dict(sensor_paths)
                if args.record_video and args.record_third_person_video:
                    render_sensor_paths.update(
                        _sensor_paths(env, [_THIRD_PERSON_IMAGE_KEY])
                    )
                # Renderer creation is triggered by render_dt during the first reset.
                # Subsequent frames are synchronized explicitly below so RGB and the
                # policy state use the same post-physics snapshot.
                env.render_dt = None
            render_warmup_started = time.monotonic()
            _replay_training_render_warmup(
                env,
                observation,
                source_episode,
                source_start_frame=source_start_frame,
                profile=render_profile,
            )
            logger.info(
                "episode_setup stage=renderer_warmup_done ordinal=%s "
                "profile=%s source_prefix_frames=%s render_steps=%s elapsed_s=%.3f",
                episode_ordinal,
                render_profile.name,
                source_start_frame if source_episode is not None else None,
                render_profile.episode_warmup_render_steps,
                time.monotonic() - render_warmup_started,
            )
            dataset_vln_ghost = None
            if args.dataset_vln_ghost_navigation:
                if source_episode is None:
                    raise RuntimeError(
                        "Dataset VLN ghost navigation requires a source episode"
                    )
                dataset_vln_ghost = _DatasetVlnGhostController.from_episode(
                    source_episode
                )
                dataset_vln_ghost.start(
                    env,
                    find_joint_state(observation["snapshot"], info["robot_prim_path"]),
                )
                logger.info(
                    "episode_setup stage=dataset_vln_ghost_enabled ordinal=%s "
                    "target_xy=%s arm_intent_distance_m=%.3f "
                    "unconditional_unlock_distance_m=%s",
                    episode_ordinal,
                    dataset_vln_ghost.target_xy.tolist(),
                    dataset_vln_ghost.arm_intent_distance_m,
                    dataset_vln_ghost.arm_unlock_distance_m,
                )
            action_plan: collections.deque[np.ndarray] = collections.deque()
            prefix_scheduler = (
                ActionPrefixScheduler(
                    action_prefix_horizon=action_prefix_horizon,
                    replan_steps=replan_steps,
                    prediction_horizon=int(metadata["action_horizon"]),
                    action_dim=len(ACTION_NAMES),
                    response_delay_steps=simulated_response_delay_steps,
                )
                if action_prefix_horizon
                else None
            )
            pending_inference: concurrent.futures.Future[dict[str, Any]] | None = None
            pending_inference_request_step: int | None = None
            pending_inference_available_step: int | None = None
            action_prefix_deadline_misses = 0
            action_prefix_late_by_max = 0
            action_prefix_fallback_steps = 0
            action_prefix_bootstrap_steps = 0
            action_prefix_bootstrap_hold: np.ndarray | None = None
            terminated = truncated = False
            reward = 0.0
            inference_count = 0
            ik_failures = 0
            grasped_steps = 0
            final_grasped_steps = 0
            ever_lifted = False
            ever_eef_at_rest = False
            episode_steps = 0
            trace_stem = (
                source_episode.episode_name
                if source_episode is not None
                else f"episode_{episode_ordinal:04d}"
            )
            trace_path = args.output_dir / f"{trace_stem}.trace.jsonl"
            if args.save_rollout_trace:
                trace_path.unlink(missing_ok=True)
            video_path: Path | None = None
            raw_video_path: Path | None = None
            third_person_video_path: Path | None = None
            raw_third_person_video_path: Path | None = None
            episode_step_limit = args.max_steps
            source_remaining_steps: int | None = None
            if source_episode is not None:
                source_length = int(source_episode.metadata.get("length", 0))
                if source_start_frame is None:
                    raise RuntimeError("Dataset source start frame was not resolved")
                if source_length > source_start_frame:
                    source_remaining_steps = source_length - source_start_frame
            instruction = str(task.task_info.get("language_instruction") or "").strip()
            video_panel_height = _video_panel_height(instruction, image_size[1] * len(image_keys))
            if args.record_video:
                video_stem = (
                    source_episode.episode_name
                    if source_episode is not None
                    else f"episode_{episode_ordinal:04d}"
                )
                video_path = args.output_dir / f"{video_stem}.mp4"
                raw_video_path = args.output_dir / f"{video_stem}.raw.mp4"
                video_path.unlink(missing_ok=True)
                raw_video_path.unlink(missing_ok=True)
                if args.record_third_person_video:
                    third_person_video_path = (
                        args.output_dir / f"{video_stem}.third_person.mp4"
                    )
                    raw_third_person_video_path = (
                        args.output_dir / f"{video_stem}.third_person.raw.mp4"
                    )
                    third_person_video_path.unlink(missing_ok=True)
                    raw_third_person_video_path.unlink(missing_ok=True)
                video_writer = _open_video_writer(
                    raw_video_path,
                    image_size=image_size,
                    camera_count=len(image_keys),
                    fps=1.0 / control_dt,
                    status_panel_height=video_panel_height,
                )
            if metadata.get("requires_prompt", False) and not instruction:
                raise ValueError(
                    "Policy requires a prompt, but the task has no language_instruction"
                )
            episode_key = str(
                source_episode.episode_uuid
                if source_episode is not None
                else f"seed-{args.seed + episode_ordinal}"
            )
            source_initial_state_alignment: dict[str, Any] | None = None
            while not (terminated or truncated) and episode_steps < episode_step_limit:
                state = state_builder.build(observation, info)
                if episode_steps == 0:
                    state, source_initial_state_alignment = (
                        _align_initial_source_state(
                            state,
                            source_episode,
                            metadata,
                            source_start_frame=source_start_frame,
                            zero_first_non_settle_base_velocity=(
                                args.zero_first_non_settle_base_velocity
                            ),
                        )
                    )
                    if source_initial_state_alignment is not None:
                        source_initial_state_alignment.update(
                            {
                                "episode_ordinal": episode_ordinal,
                                "source_start_frame": source_start_frame,
                            }
                        )
                        source_initial_state_alignments.append(
                            source_initial_state_alignment
                        )
                policy_image_size = (
                    None
                    if metadata.get("accepts_native_image_size", False)
                    else image_size
                )
                if render_sensor_paths is None:
                    raise RuntimeError(
                        "Evaluation RGB sensor paths are not initialized"
                    )
                rendered_images = _sync_and_read_images(
                    env,
                    observation,
                    render_sensor_paths,
                    None,
                    render_substeps=render_profile.render_substeps,
                )
                images = {
                    key: np.ascontiguousarray(
                        rendered_images[key]
                        if policy_image_size is None
                        or rendered_images[key].shape[:2] == policy_image_size
                        else cv2.resize(
                            rendered_images[key],
                            (policy_image_size[1], policy_image_size[0]),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    )
                    for key in image_keys
                }
                if video_writer is not None:
                    video_status = dict(task.task_info)
                    video_status.update(info)
                    video_status.update(
                        {
                            "step": episode_steps,
                            "language_instruction": instruction,
                            "max_steps": episode_step_limit,
                            "success_hold_steps": int(
                                task.config.lift_success_hold_steps
                            ),
                            "within_tolerance_steps": int(
                                task.task_info.get("lift_success_steps", 0)
                            ),
                        }
                    )
                    _write_video_frame(
                        video_writer,
                        images,
                        image_keys,
                        image_size=image_size,
                        status=video_status,
                        status_panel_height=video_panel_height,
                    )
                    if args.record_third_person_video:
                        third_person_image = rendered_images[
                            _THIRD_PERSON_IMAGE_KEY
                        ]
                        if third_person_video_writer is None:
                            if raw_third_person_video_path is None:
                                raise RuntimeError(
                                    "Third-person video path is not initialized"
                                )
                            third_person_video_writer = _open_video_writer(
                                raw_third_person_video_path,
                                image_size=third_person_image.shape[:2],
                                camera_count=1,
                                fps=1.0 / control_dt,
                                status_panel_height=_video_panel_height(instruction, third_person_image.shape[1]),
                            )
                        _write_video_frame(
                            third_person_video_writer,
                            {_THIRD_PERSON_IMAGE_KEY: third_person_image},
                            [_THIRD_PERSON_IMAGE_KEY],
                            image_size=third_person_image.shape[:2],
                            status=video_status,
                            status_panel_height=_video_panel_height(instruction, third_person_image.shape[1]),
                        )
                inferred_actions: np.ndarray | None = None
                action_prefix_trace: dict[str, Any] | None = None
                if prefix_scheduler is not None:
                    if inference_executor is None:
                        raise RuntimeError(
                            "Queued-prefix inference executor is not initialized"
                        )
                    if action_prefix_bootstrap_hold is None:
                        action_prefix_bootstrap_hold = _safe_hold_action(
                            state, metadata
                        )

                    if (
                        pending_inference is not None
                        and pending_inference_available_step is not None
                        and episode_steps >= pending_inference_available_step
                        and pending_inference.done()
                    ):
                        response = pending_inference.result()
                        _update_state_audits(
                            state_audit,
                            response,
                            source_initial_state_alignment,
                        )
                        actions = _validate_actions(response.get("actions"), metadata)
                        if pending_inference_request_step is None:
                            raise RuntimeError(
                                "Asynchronous response has no request step"
                            )
                        prefix_scheduler.receive_response(
                            request_step=pending_inference_request_step,
                            actions=actions,
                        )
                        pending_inference = None
                        pending_inference_request_step = None
                        pending_inference_available_step = None

                    activation = prefix_scheduler.maybe_activate(episode_steps)
                    if activation is not None:
                        inferred_actions = activation.actions
                        action_prefix_late_by_max = max(
                            action_prefix_late_by_max, activation.late_by_steps
                        )
                        if eef_reference_mode == "replan":
                            controller.reset_eef_action_reference()
                        if base_reference_mode == "replan":
                            controller.reset_base_action_reference()
                        action_prefix_trace = {
                            "event": "activate",
                            "request_step": activation.request_step,
                            "prediction_start_step": activation.prediction_start_step,
                            "late_by_steps": activation.late_by_steps,
                        }

                    if prefix_scheduler.deadline_missed(episode_steps):
                        action_prefix_deadline_misses += 1
                        action_prefix_trace = {
                            "event": "deadline_miss",
                            "request_step": prefix_scheduler.pending_request_step,
                            "prediction_start_step": (
                                prefix_scheduler.pending_prediction_start_step
                            ),
                        }

                    if prefix_scheduler.request_due(episode_steps):
                        if pending_inference is not None:
                            raise RuntimeError(
                                "Policy inference from step "
                                f"{pending_inference_request_step} is still running "
                                "at the next "
                                f"request step {episode_steps}"
                            )
                        action_prefix = prefix_scheduler.prefix_for_request(
                            episode_steps, action_prefix_bootstrap_hold
                        )
                        prefix_sha256 = hashlib.sha256(
                            action_prefix.tobytes()
                        ).hexdigest()
                        request = {
                            "observation/state": state,
                            "observation/images": images,
                            "observation/action_prefix": action_prefix,
                            "prompt": instruction,
                            "episode_id": episode_key,
                            "step": episode_steps,
                            "action_prefix_request_id": (
                                f"{episode_key}:{episode_steps}"
                            ),
                            "action_prefix_activation_step": (
                                episode_steps + action_prefix_horizon
                            ),
                            "action_prefix_sha256": prefix_sha256,
                        }
                        prefix_scheduler.register_request(episode_steps)
                        pending_inference = inference_executor.submit(
                            client.infer, request
                        )
                        pending_inference_request_step = episode_steps
                        pending_inference_available_step = (
                            episode_steps + simulated_response_delay_steps
                        )
                        inference_count += 1
                        action_prefix_trace = {
                            "event": "request",
                            "request_step": episode_steps,
                            "prediction_start_step": (
                                episode_steps + action_prefix_horizon
                            ),
                            "response_available_step": pending_inference_available_step,
                            "prefix_sha256": prefix_sha256,
                        }

                    fallback_action = (
                        action_prefix_bootstrap_hold
                        if episode_steps < action_prefix_horizon
                        else _safe_hold_action(state, metadata)
                    )
                    executed_action, used_fallback = prefix_scheduler.action_for_step(
                        episode_steps, fallback_action
                    )
                    if used_fallback:
                        if episode_steps < action_prefix_horizon:
                            action_prefix_bootstrap_steps += 1
                        else:
                            action_prefix_fallback_steps += 1
                elif not action_plan:
                    request = {
                        "observation/state": state,
                        "observation/images": images,
                        "prompt": instruction,
                        "episode_id": episode_key,
                        "step": episode_steps,
                    }
                    if model_side_history:
                        request.update(
                            {
                                "history_session_id": history_session_id,
                                "history_reset": episode_steps == 0,
                            }
                        )
                    response = client.infer(request)
                    _update_state_audits(
                        state_audit,
                        response,
                        source_initial_state_alignment,
                    )
                    actions = _validate_actions(response.get("actions"), metadata)
                    inferred_actions = actions.copy()
                    if eef_reference_mode == "replan":
                        controller.reset_eef_action_reference()
                    if base_reference_mode == "replan":
                        controller.reset_base_action_reference()
                    planned_steps = replan_steps
                    if args.commit_on_gripper_close:
                        gripper_index = ACTION_NAMES.index("right_gripper_closed")
                        close_indices = np.flatnonzero(actions[:, gripper_index] >= 0.5)
                        if (
                            len(close_indices)
                            and int(close_indices[0]) < args.gripper_close_lookahead
                            and float(info.get("obj_to_tcp", float("inf")))
                            <= args.commit_max_obj_to_tcp
                        ):
                            planned_steps = len(actions)
                            actions = actions.copy()
                            actions[:, 4:7] *= args.commit_eef_position_scale
                            actions[:, 7:10] *= args.commit_eef_rotation_scale
                            lead = args.commit_gripper_close_lead_steps
                            if lead:
                                close_start = max(0, int(close_indices[0]) - lead)
                                actions[close_start:, gripper_index] = 1.0
                    action_plan.extend(actions[:planned_steps])
                    inference_count += 1
                elif model_side_history:
                    response = client.infer(
                        {
                            "observation/images": {
                                history_head_image_key: images[history_head_image_key]
                            },
                            "episode_id": episode_key,
                            "step": episode_steps,
                            "history_session_id": history_session_id,
                            "history_update_only": True,
                        }
                    )
                    if not bool(response.get("history_updated", False)):
                        raise RuntimeError(
                            f"Policy server rejected history update at step "
                            f"{episode_steps}: {response}"
                        )
                if prefix_scheduler is None:
                    executed_action = action_plan.popleft()
                if dataset_vln_ghost is not None:
                    unsafe_materialization_attempts_before = (
                        dataset_vln_ghost.unsafe_materialization_attempts
                    )
                    executed_action, ghost_materialized = (
                        dataset_vln_ghost.gate_action(
                            env,
                            info,
                            executed_action,
                            state,
                            metadata["state_names"],
                            episode_step=episode_steps,
                        )
                    )
                else:
                    ghost_materialized = False
                    unsafe_materialization_attempts_before = 0
                if (
                    dataset_vln_ghost is not None
                    and dataset_vln_ghost.unsafe_materialization_attempts
                    > unsafe_materialization_attempts_before
                ):
                    logger.warning(
                        "dataset_vln_ghost stage=materialization_blocked ordinal=%s "
                        "step=%s reason=%s collision_pair=%s; remaining in ghost mode",
                        episode_ordinal,
                        episode_steps,
                        dataset_vln_ghost.materialization_failure_reason,
                        dataset_vln_ghost.materialization_collision_pair,
                    )
                if ghost_materialized:
                    logger.info(
                        "dataset_vln_ghost stage=materialized ordinal=%s "
                        "step=%s reason=%s target_distance_m=%.6f "
                        "eef_translation_norm_m=%.6f "
                        "eef_rotation_norm_rad=%.6f",
                        episode_ordinal,
                        episode_steps,
                        dataset_vln_ghost.materialization_reason,
                        dataset_vln_ghost.materialization_target_distance_m,
                        dataset_vln_ghost.materialization_eef_translation_norm_m,
                        dataset_vln_ghost.materialization_eef_rotation_norm_rad,
                    )
                command = controller.convert(executed_action, observation, info)
                if dataset_vln_ghost is not None:
                    dataset_vln_ghost.apply_chassis_execution_policy(command)
                observation, reward, terminated, truncated, info = env.step(command)
                if not command.metadata["ik_ok"]:
                    ik_failures += 1
                step_grasped = bool(info.get("grasped", False))
                grasped_steps += int(step_grasped)
                final_grasped_steps = (
                    final_grasped_steps + 1
                    if bool(info.get("grasped", False))
                    else 0
                )
                ever_lifted = ever_lifted or bool(info.get("lifted_once", False))
                ever_eef_at_rest = ever_eef_at_rest or bool(
                    info.get("eef_at_rest", False)
                )
                if args.save_rollout_trace:
                    scalar_info = {
                        key: value
                        for key, value in info.items()
                        if key
                        in {
                            "simulation_time",
                            "success",
                            "failure_reason",
                            "self_collision_detected",
                            "fail_on_self_collision",
                            "phase",
                            "grasped",
                            "grasp_check_mode",
                            "proximity_grasp_candidate",
                            "measured_right_gripper_width",
                            "right_gripper_closed_for_grasp",
                            "left_finger_target_contact",
                            "right_finger_target_contact",
                            "bilateral_finger_target_contact",
                            "obj_to_tcp",
                            "target_lift_height",
                            "target_bottom_z",
                            "target_support_z",
                            "platform_support_check",
                            "active_platform_snapshot_found",
                            "lifted_once",
                            "eef_at_rest",
                            "eef_dist_to_rest",
                            "eef_rest_target_base",
                            "eef_rest_target_source",
                            "right_eef_position_base",
                            "eef_rest_tolerance_m",
                            "right_eef_base_pos_tolerance",
                            "right_arm_at_reset",
                            "right_arm_reset_joint_error",
                            "right_arm_reset_joint_tolerance",
                            "within_tolerance_steps",
                            "lift_success_steps",
                            "closed_loop_success_mode",
                            "proximity_grasped",
                            "final_grasp_stable",
                            "closed_loop_gripper_command_width",
                            "closed_loop_gripper_command_closed",
                            "closed_loop_grasp_near_tcp",
                            "object_tcp_rel_pos_window_spread",
                            "object_tcp_rel_rot_window_spread_rad",
                            "object_tcp_rel_pos_reference_error",
                            "closed_loop_grasp_latched",
                            "closed_loop_grasp_release_steps",
                            "closed_loop_grasp_reference_updated",
                            "distractor_displaced",
                            "lift_success_eef_at_rest",
                        }
                        and (
                            isinstance(value, (str, int, float, bool, type(None)))
                            or (key in {"eef_rest_target_base", "right_eef_position_base"}
                                and isinstance(value, (list, tuple)))
                        )
                    }
                    _write_jsonl(
                        trace_path,
                        {
                            "step": episode_steps,
                            "self_collision_safety": task.task_info.get("self_collision_safety"),
                            "state": state.tolist(),
                            "inference": inferred_actions is not None,
                            "action_chunk": (
                                inferred_actions.tolist()
                                if inferred_actions is not None
                                else None
                            ),
                            "action_prefix_scheduler": action_prefix_trace,
                            "executed_action": executed_action.tolist(),
                            "controller": command.metadata,
                            "dataset_vln_ghost_materialized": ghost_materialized,
                            "dataset_vln_ghost_active": (
                                dataset_vln_ghost.active
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_arm_unlocked": (
                                dataset_vln_ghost.materialized
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_target_distance_m": (
                                dataset_vln_ghost.last_target_distance_m
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_handoff_policy": (
                                _dataset_vln_handoff_policy_contract()
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_materialization_failure_reason": (
                                dataset_vln_ghost.materialization_failure_reason
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_materialization_collision_pair": (
                                dataset_vln_ghost.materialization_collision_pair
                                if dataset_vln_ghost is not None
                                else None
                            ),
                            "dataset_vln_unsafe_materialization_attempts": (
                                dataset_vln_ghost.unsafe_materialization_attempts
                                if dataset_vln_ghost is not None
                                else 0
                            ),
                            "info": {**scalar_info, **{
                                key: task.task_info.get(key) for key in (
                                    "distractor_collision", "distractor_collision_pair",
                                    "distractor_failure_prim_path", "distractor_support_platform_prim_path",
                                )
                            }},
                        },
                    )
                episode_steps += 1
                heartbeat("step", episode=episode_ordinal, step=episode_steps)

            heartbeat("finalize", episode=episode_ordinal, step=episode_steps)
            dataset_vln_ghost_audit = None
            if dataset_vln_ghost is not None:
                dataset_vln_ghost_audit = dataset_vln_ghost.finish(env)
                dataset_vln_ghost_audit.update(
                    {
                        "episode_ordinal": episode_ordinal,
                        "source_episode_index": source_episode.episode_index,
                        "source_episode_uuid": source_episode.episode_uuid,
                    }
                )
                dataset_vln_ghost_audits.append(dataset_vln_ghost_audit)
                navigation_entered_target_3m_episodes += int(
                    bool(
                        dataset_vln_ghost_audit.get(
                            "navigation_entered_target_3m", False
                        )
                    )
                )

            if pending_inference is not None:
                # Drain the single websocket request before reusing the connection
                # for the next episode or closing it. The rollout no longer needs
                # this response, so it must not activate a stale plan.
                pending_inference.result()
                pending_inference = None

            if model_side_history:
                response = client.infer(
                    {
                        "episode_id": episode_key,
                        "history_session_id": history_session_id,
                        "history_end": True,
                    }
                )
                if not bool(response.get("history_ended", False)):
                    raise RuntimeError(
                        f"Policy server rejected history stream end: {response}"
                    )

            if video_writer is not None:
                video_writer.release()
                video_writer = None
            if third_person_video_writer is not None:
                third_person_video_writer.release()
                third_person_video_writer = None
            if raw_video_path is not None and video_path is not None:
                _finalize_video(raw_video_path, video_path)
            if (
                raw_third_person_video_path is not None
                and third_person_video_path is not None
            ):
                _finalize_video(
                    raw_third_person_video_path,
                    third_person_video_path,
                )
            reached_source_horizon = bool(
                source_remaining_steps is not None
                and episode_steps >= source_remaining_steps
            )
            if (
                not (terminated or truncated)
                and episode_steps >= args.max_steps
            ):
                truncated = True

            success = bool(
                terminated and info.get("success", task.task_info.get("success"))
            )
            successes += int(success)
            final_grasped = bool(info.get("grasped", False))
            reached_max_steps = bool(
                episode_steps >= episode_step_limit and not terminated
            )
            final_grasped_episodes += int(final_grasped)
            max_steps_episodes += int(reached_max_steps)
            max_steps_final_grasped_episodes += int(
                reached_max_steps and final_grasped
            )
            total_action_prefix_deadline_misses += action_prefix_deadline_misses
            total_action_prefix_fallback_steps += action_prefix_fallback_steps
            result = {
                "episode_index": episode_ordinal,
                "seed": args.seed + episode_ordinal,
                "source_episode_index": (
                    source_episode.episode_index
                    if source_episode is not None
                    else None
                ),
                "source_episode_uuid": (
                    source_episode.episode_uuid
                    if source_episode is not None
                    else None
                ),
                "training_source_episode_index": (
                    source_episode.training_source_episode_index
                    if source_episode is not None
                    else None
                ),
                "instruction_source": episode_instruction_source,
                "language_instruction": instruction,
                "instruction_sha256": episode_instruction_sha256,
                "source_start_mode": (
                    args.dataset_start_mode if source_episode is not None else None
                ),
                "source_start_frame": source_start_frame,
                "initial_gripper_audit": left_gripper_alignment,
                "initial_source_state_audit": source_initial_state_alignment,
                "dataset_vln_ghost_audit": dataset_vln_ghost_audit,
                "navigation_entered_target_3m": (
                    bool(
                        dataset_vln_ghost_audit.get(
                            "navigation_entered_target_3m", False
                        )
                    )
                    if dataset_vln_ghost_audit is not None
                    else None
                ),
                "navigation_entered_target_3m_step": (
                    dataset_vln_ghost_audit.get(
                        "navigation_entered_target_3m_step"
                    )
                    if dataset_vln_ghost_audit is not None
                    else None
                ),
                "success": success,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "reward": float(reward),
                "steps": episode_steps,
                "episode_step_limit": episode_step_limit,
                "source_remaining_steps": source_remaining_steps,
                "reached_source_horizon": reached_source_horizon,
                "task_step_count": int(task.step_count),
                "inference_count": inference_count,
                "action_prefix_horizon": action_prefix_horizon,
                "simulated_response_delay_steps": simulated_response_delay_steps,
                "action_prefix_deadline_misses": action_prefix_deadline_misses,
                "action_prefix_late_by_max": action_prefix_late_by_max,
                "action_prefix_fallback_steps": action_prefix_fallback_steps,
                "action_prefix_bootstrap_steps": action_prefix_bootstrap_steps,
                "ik_failures": ik_failures,
                "fail_on_self_collision": args.fail_on_self_collision,
                "monitor_self_collision": env.monitor_self_collision,
                "self_collision_safety": task.task_info.get("self_collision_safety"),
                "grasped_steps": grasped_steps,
                "final_grasped_steps": final_grasped_steps,
                "ever_lifted": ever_lifted,
                "ever_eef_at_rest": ever_eef_at_rest,
                "final_grasped": final_grasped,
                "reached_max_steps": reached_max_steps,
                "final_eef_at_rest": bool(info.get("eef_at_rest", False)),
                "final_eef_dist_to_rest": info.get("eef_dist_to_rest"),
                "final_eef_position_base": info.get("right_eef_position_base"),
                "eef_rest_target_base": info.get("eef_rest_target_base"),
                "eef_rest_target_source": info.get("eef_rest_target_source"),
                "failure_reason": task.task_info.get("failure_reason")
                or ("max_steps" if truncated else None),
                "target_object_id": task.task_info.get("target_object_id"),
                "distractor_collision": bool(task.task_info.get("distractor_collision", False)),
                "distractor_displacement_events": task.task_info.get("distractor_displacement_events", {}),
                "distractor_collision_pair": task.task_info.get("distractor_collision_pair"),
                "distractor_failure_prim_path": task.task_info.get("distractor_failure_prim_path"),
                "platform_id": (
                    (task.task_info.get("active_platform") or {}).get("platform_id")
                ),
                "video_path": str(video_path) if video_path is not None else None,
                "third_person_video_path": (
                    str(third_person_video_path)
                    if third_person_video_path is not None
                    else None
                ),
                "elapsed_s": time.monotonic() - episode_started,
                "state_audit_samples_total": (
                    state_audit.samples if state_audit is not None else 0
                ),
            }
            _write_jsonl(episode_path, result)
            logger.info(
                "Episode %s/%s success=%s steps=%s SR=%.3f",
                episode_ordinal + 1,
                episode_count,
                success,
                episode_steps,
                successes / (episode_ordinal + 1),
            )

        summary = {
            "num_episodes": episode_count,
            "successes": successes,
            "success_rate": successes / episode_count,
            "navigation_entered_target_3m_episodes": (
                navigation_entered_target_3m_episodes
                if args.dataset_vln_ghost_navigation
                else None
            ),
            "navigation_entered_target_3m_rate": (
                navigation_entered_target_3m_episodes / episode_count
                if args.dataset_vln_ghost_navigation
                else None
            ),
            "final_grasped_episodes": final_grasped_episodes,
            "final_grasp_retention_rate": final_grasped_episodes / episode_count,
            "max_steps_episodes": max_steps_episodes,
            "max_steps_final_grasped_episodes": max_steps_final_grasped_episodes,
            "max_steps_final_grasp_retention_rate": (
                max_steps_final_grasped_episodes / max_steps_episodes
                if max_steps_episodes
                else None
            ),
            "seed": args.seed,
            "dataset_root": (
                str(args.dataset_root.resolve())
                if args.dataset_root is not None
                else None
            ),
            "source_episodes": (
                [episode.episode_index for episode in dataset_episodes]
                if dataset_episodes is not None
                else None
            ),
            "dataset_start_mode": (
                args.dataset_start_mode if dataset_episodes is not None else None
            ),
            "dataset_start_frame": (
                args.dataset_start_frame
                if dataset_episodes is not None and args.dataset_start_mode == "fixed"
                else None
            ),
            "scene_config": str(args.scene_config),
            "policy_server": f"{args.host}:{args.port}",
            "policy_metadata": metadata,
            "replan_steps": replan_steps,
            "action_prefix_horizon": action_prefix_horizon,
            "simulated_response_delay_steps": simulated_response_delay_steps,
            "action_prefix_deadline_misses": total_action_prefix_deadline_misses,
            "action_prefix_fallback_steps": total_action_prefix_fallback_steps,
            "action_reference_mode": args.action_reference_mode,
            "eef_reference_mode": eef_reference_mode,
            "base_reference_mode": base_reference_mode,
            "eef_reanchor_position_threshold": args.eef_reanchor_position_threshold,
            "eef_reanchor_rotation_threshold": args.eef_reanchor_rotation_threshold,
            "control_dt": control_dt,
            "render_profile": render_profile.name,
            "fail_on_self_collision": args.fail_on_self_collision,
            "monitor_self_collision": env.monitor_self_collision,
            "render_substeps": render_profile.render_substeps,
            "episode_warmup_render_steps": (
                render_profile.episode_warmup_render_steps
            ),
            "state_audit": (
                state_audit.summary() if state_audit is not None else None
            ),
            "initial_gripper_audit": left_gripper_alignments,
            "initial_source_state_audit": source_initial_state_alignments,
            "dataset_vln_ghost_audit": dataset_vln_ghost_audits,
            "dataset_vln_handoff_policy": (
                _dataset_vln_handoff_policy_contract()
                if args.dataset_vln_ghost_navigation
                else None
            ),
            "left_gripper_alignment": left_gripper_alignments,
            "elapsed_s": time.monotonic() - started,
        }
        _update_run_manifest_audits(
            run_manifest_path,
            state_audit=state_audit,
            left_gripper_alignments=left_gripper_alignments,
            source_initial_state_alignments=source_initial_state_alignments,
            dataset_vln_ghost_audits=dataset_vln_ghost_audits,
        )
        _write_json(args.output_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    except BaseException as exc:
        evaluation_error = exc
        with contextlib.suppress(Exception):
            _update_run_manifest_audits(
                run_manifest_path,
                state_audit=state_audit,
                left_gripper_alignments=left_gripper_alignments,
                source_initial_state_alignments=source_initial_state_alignments,
                dataset_vln_ghost_audits=dataset_vln_ghost_audits,
            )
        logger.exception(
            "Momanip evaluation failed before cleanup; preserving the original "
            "traceback while closing Isaac Sim"
        )
        raise
    finally:
        cleanup_callbacks = [
            (
                "primary video writer",
                video_writer.release if video_writer is not None else None,
            ),
            (
                "third-person video writer",
                (
                    third_person_video_writer.release
                    if third_person_video_writer is not None
                    else None
                ),
            ),
            (
                "policy inference executor",
                inference_executor.shutdown if inference_executor is not None else None,
            ),
            ("policy client", client.close),
            ("simulation environment", env.close),
        ]
        # Closing the environment closes Isaac, which ends the process with
        # status 0; an evaluation failure exits with its own status first.
        from long_horizon_vla.common.kit_exit import close_in_order
        cleanup_error = close_in_order(
            cleanup_callbacks, error=evaluation_error, kit="simulation environment",
            log=lambda name, exc: logger.exception("Failed to close %s", name),
        )
        # Isaac shutdown can raise SystemExit and used to replace the useful
        # controller/env traceback.  Preserve an in-flight evaluation failure;
        # only surface cleanup failure when evaluation itself succeeded.
        if evaluation_error is None and cleanup_error is not None:
            raise cleanup_error


if __name__ == "__main__":
    main()
