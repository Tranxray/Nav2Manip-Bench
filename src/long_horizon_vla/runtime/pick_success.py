"""Stable grasp and pose hold shared by the full task and standalone evaluator."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from long_horizon_vla.runtime.pick_geometry import PickSample
from long_horizon_vla.runtime.pick_support import PickSupport
from long_horizon_vla.utils.momanip_eef_rest import V149_COMPACT_TARGET, position_metrics


MAX_GRASP_ROTATION_RAD = float(np.deg2rad(15.0))
MAX_GRASP_TRANSLATION_M = 0.02
DISTRACTOR_LIFT_M = 0.06


def frozen_distractors(objects, snapshot) -> dict[str, list[float]]:
    """Copy distractor body positions from the restored frame before any action."""
    index = getattr(snapshot, "rigid_body_state_index", None)
    if index is not None:
        positions = dict(zip(index.prim_paths, index.positions, strict=True))
    else:
        positions = {body.prim_path: body.position for body in snapshot.rigid_body_states}
    result = {}
    for obj in objects:
        if obj.get("is_target"):
            continue
        path = obj["prim_path"]
        xyz = np.asarray(positions.get(path), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError(f"Missing or invalid frozen distractor position for {path}")
        result[path] = xyz.tolist()
    return result


@dataclass(frozen=True)
class PickThresholds:
    """Resolved G1 evaluation parameters, measured in metres and control steps."""

    lift_success_height: float = 0.08
    lift_success_hold_steps: int = 5
    closed_loop_grasp_stability_window_steps: int = 5
    closed_loop_grasp_relative_pos_tolerance: float = MAX_GRASP_TRANSLATION_M
    closed_loop_grasp_release_relative_pos_tolerance: float = 0.04
    closed_loop_grasp_reference_update_pos_tolerance: float = 0.002
    closed_loop_grasp_release_hold_steps: int = 3
    closed_loop_grasp_max_obj_to_tcp: float = 0.16
    closed_loop_gripper_command_closed_width_threshold: float = 0.06


class StableGrasp:
    """Mixin for tasks that supply config, task_info and a hold counter."""

    def _reset_closed_loop_grasp_tracking(self) -> None:
        window_steps = max(
            1, int(self.config.closed_loop_grasp_stability_window_steps)
        )
        self._closed_loop_grasp_samples = deque(maxlen=window_steps)
        self._closed_loop_grasp_latched = False
        self._closed_loop_grasp_reference_pos = None
        self._closed_loop_grasp_release_steps = 0

    @staticmethod
    def _rotation_spread_rad(rotations: list[np.ndarray]) -> float | None:
        if len(rotations) < 2:
            return None
        maximum = 0.0
        for left_index, left in enumerate(rotations[:-1]):
            for right in rotations[left_index + 1 :]:
                relative = np.asarray(left, dtype=float).T @ np.asarray(
                    right, dtype=float
                )
                cosine = np.clip(
                    (float(np.trace(relative)) - 1.0) * 0.5,
                    -1.0,
                    1.0,
                )
                maximum = max(maximum, float(np.arccos(cosine)))
        return maximum

    @staticmethod
    def _position_spread(positions: list[np.ndarray]) -> float | None:
        if len(positions) < 2:
            return None
        maximum = 0.0
        for left_index, left in enumerate(positions[:-1]):
            for right in positions[left_index + 1 :]:
                maximum = max(
                    maximum,
                    float(
                        np.linalg.norm(
                            np.asarray(left, dtype=float)
                            - np.asarray(right, dtype=float)
                        )
                    ),
                )
        return maximum

    @staticmethod
    def _right_gripper_command_width(action: Any) -> float | None:
        command = getattr(action, "command", None)
        if not hasattr(command, "get"):
            return None
        gripper_widths = command.get("gripper_widths")
        if not hasattr(gripper_widths, "get"):
            return None
        try:
            width = float(gripper_widths.get("right_gripper"))
        except (TypeError, ValueError):
            return None
        return width if np.isfinite(width) else None

    def _update_closed_loop_stable_grasp(
        self,
        *,
        relative_pose: tuple[np.ndarray, np.ndarray] | None,
        obj_to_tcp: float | None,
        gripper_command_width: float | None,
        lifted_once: bool,
        eef_at_rest: bool,
    ) -> tuple[bool, bool, int]:
        """Update the formal closed-loop held-object latch.

        Returns ``(held_now, just_acquired, acquisition_eef_tail_steps)``. The
        final value lets the reset hold reuse the same five-frame acquisition
        window instead of imposing two consecutive five-frame waits.
        """
        command_closed = bool(
            gripper_command_width is not None
            and gripper_command_width
            <= float(
                self.config.closed_loop_gripper_command_closed_width_threshold
            )
        )
        near_tcp = bool(
            obj_to_tcp is not None
            and np.isfinite(obj_to_tcp)
            and obj_to_tcp <= float(self.config.closed_loop_grasp_max_obj_to_tcp)
        )
        current_valid = bool(
            command_closed and lifted_once and near_tcp and relative_pose is not None
            and self.task_info.get("bilateral_gripper_target_contact", False)
            and np.isfinite(relative_pose[0]).all() and np.isfinite(relative_pose[1]).all()
        )
        relative_pos = relative_pose[0] if relative_pose is not None else None
        relative_rotation = relative_pose[1] if relative_pose is not None else None

        if current_valid:
            self._closed_loop_grasp_samples.append(
                (
                    np.asarray(relative_pos, dtype=float).copy(),
                    np.asarray(relative_rotation, dtype=float).copy(),
                    bool(eef_at_rest),
                )
            )
        else:
            self._closed_loop_grasp_samples.clear()

        positions = [sample[0] for sample in self._closed_loop_grasp_samples]
        rotations = [sample[1] for sample in self._closed_loop_grasp_samples]
        pos_spread = self._position_spread(positions)
        rot_spread = self._rotation_spread_rad(rotations)
        window_full = (
            len(self._closed_loop_grasp_samples)
            == int(self.config.closed_loop_grasp_stability_window_steps)
        )
        stable_window = bool(
            window_full
            and rot_spread is not None and rot_spread <= MAX_GRASP_ROTATION_RAD + 1e-12
            and pos_spread is not None
            and pos_spread
            <= float(self.config.closed_loop_grasp_relative_pos_tolerance) + 1e-12
        )

        just_acquired = False
        acquisition_eef_tail_steps = 0
        if stable_window and not self._closed_loop_grasp_latched:
            self._closed_loop_grasp_latched = True
            self._closed_loop_grasp_reference_pos = np.mean(
                np.stack(positions), axis=0
            )
            self._closed_loop_grasp_release_steps = 0
            just_acquired = True
            for sample in reversed(self._closed_loop_grasp_samples):
                if not sample[2]:
                    break
                acquisition_eef_tail_steps += 1

        reference_error = None
        if (
            relative_pos is not None
            and self._closed_loop_grasp_reference_pos is not None
        ):
            reference_error = float(
                np.linalg.norm(
                    np.asarray(relative_pos, dtype=float)
                    - self._closed_loop_grasp_reference_pos
                )
            )
        within_release_tolerance = bool(
            self._closed_loop_grasp_latched
            and current_valid
            and reference_error is not None
            and reference_error
            <= float(
                self.config.closed_loop_grasp_release_relative_pos_tolerance
            )
        )
        reference_updated = False
        held_now = False
        if self._closed_loop_grasp_latched:
            if within_release_tolerance:
                self._closed_loop_grasp_release_steps = 0
                held_now = True
                # A fixed acquisition reference mistakes slow, stable in-hand
                # settling for release. Refresh only AFTER checking the old
                # reference, a tighter stable window, and contact on both
                # fingers. Mere proximity must not refresh the reference.
                if (
                    stable_window
                    and bool(self.task_info.get("bilateral_finger_target_contact", False))
                    and pos_spread <= float(
                        self.config.closed_loop_grasp_reference_update_pos_tolerance
                    )
                ):
                    self._closed_loop_grasp_reference_pos = np.mean(
                        np.stack(positions), axis=0
                    )
                    reference_updated = True
            elif not command_closed:
                # An explicit open command is not sensor noise: release now.
                self._reset_closed_loop_grasp_tracking()
            else:
                self._closed_loop_grasp_release_steps += 1
                if self._closed_loop_grasp_release_steps >= max(
                    1, int(self.config.closed_loop_grasp_release_hold_steps)
                ):
                    self._closed_loop_grasp_latched = False
                    self._closed_loop_grasp_reference_pos = None
                    self._closed_loop_grasp_release_steps = 0
                else:
                    # Debounce pose/contact dropouts for the configured grace
                    # period. A real drop becomes false on the third bad frame.
                    held_now = True

        self.task_info["closed_loop_gripper_command_width"] = gripper_command_width
        self.task_info["closed_loop_gripper_command_closed"] = command_closed
        self.task_info["closed_loop_grasp_near_tcp"] = near_tcp
        self.task_info["object_tcp_rel_pos_window_spread"] = pos_spread
        self.task_info["object_tcp_rel_rot_window_spread_rad"] = rot_spread
        self.task_info["object_tcp_rel_pos_reference_error"] = reference_error
        self.task_info["closed_loop_grasp_reference_updated"] = reference_updated
        self.task_info["closed_loop_grasp_latched"] = bool(
            self._closed_loop_grasp_latched
        )
        self.task_info["closed_loop_grasp_release_steps"] = int(
            self._closed_loop_grasp_release_steps
        )
        # The latch tolerates brief losses for drop detection. A grace step
        # cannot start, extend or finish a consecutive rest hold.
        self.task_info["grasp_within_reference"] = within_release_tolerance
        self.task_info["final_grasp_stable"] = within_release_tolerance and stable_window
        return held_now, just_acquired, acquisition_eef_tail_steps

    def _update_lift_success_hold(
        self,
        *,
        lift_success: bool,
        window_stable: bool = True,
        just_acquired: bool = False,
        acquisition_eef_tail_steps: int = 0,
    ) -> bool:
        if lift_success:
            if just_acquired:
                self._lift_success_steps = max(
                    1, int(acquisition_eef_tail_steps)
                )
            else:
                self._lift_success_steps += 1
        else:
            self._lift_success_steps = 0
        required = int(self.config.lift_success_hold_steps)
        # Count consecutive eligible samples, but only finish on a stable
        # window. When an outlier rolls out, do not require a second window.
        if not window_stable:
            self._lift_success_steps = min(self._lift_success_steps, required - 1)
        return self._lift_success_steps >= required


class PickJudge(StableGrasp):
    """One restored pick episode. Consume one sample per executed action."""

    config = PickThresholds()

    def __init__(self, task_info: dict, initial_snapshot):
        self.support = PickSupport(task_info)
        frozen = frozen_distractors(task_info["objects"], initial_snapshot)
        self._distractors = {path: xyz[2] for path, xyz in frozen.items()}
        self.task_info = {}
        self._reset_closed_loop_grasp_tracking()
        self._lift_success_steps = 0
        self._exhausted_steps = 0
        self._max_lift = None
        self.steps = 0
        self.done = False

    def _clutter_failure(self, sample):
        for path, initial_z in self._distractors.items():
            obj = sample.objects.get(path)
            if obj is None:
                return "distractor_state_missing"
            if obj.pos[2] > initial_z + DISTRACTOR_LIFT_M:
                return "wrong_object_lifted"
        return None

    def step(self, sample: PickSample, action: Any) -> dict:
        if self.done:
            raise RuntimeError("Pick episode has already ended")
        self.steps += 1
        support_z = self.support.update(sample)
        lift = float(sample.target_bottom_z - support_z)
        active = action is not None
        if active or self._max_lift is not None:
            self._max_lift = lift if self._max_lift is None else max(lift, self._max_lift)
        started = self._max_lift is not None
        lifted_once = started and self._max_lift >= self.config.lift_success_height
        metrics = position_metrics(sample.eef_base_pos, V149_COMPACT_TARGET, 0.10,
                                   allow_planned_target=False)
        at_rest = metrics["eef_at_rest"]
        self.task_info = dict(
            metrics, phase="policy_rollout" if active else "settle",
            target_ready=self.support.ready, target_support_z=support_z,
            target_bottom_z=sample.target_bottom_z, lift_height=lift,
            lifted=started and lift >= self.config.lift_success_height,
            max_lift_height=self._max_lift, lifted_once=lifted_once, obj_to_tcp=sample.obj_to_tcp,
            bilateral_finger_target_contact=sample.bilateral_finger_target_contact,
            bilateral_gripper_target_contact=(
                sample.bilateral_gripper_target_contact or sample.bilateral_finger_target_contact
            ),
            right_gripper_target_contact=(
                sample.right_gripper_target_contact or sample.bilateral_gripper_target_contact
                or sample.bilateral_finger_target_contact
            ),
            closed_loop_success_mode="eef_stable_hold", quality_control_failure_reason=None,
        )
        held, acquired, tail = self._update_closed_loop_stable_grasp(
            relative_pose=sample.relative_pose, obj_to_tcp=sample.obj_to_tcp,
            gripper_command_width=self._right_gripper_command_width(action),
            lifted_once=lifted_once, eef_at_rest=at_rest,
        )
        success = self._update_lift_success_hold(
            lift_success=self.task_info["grasp_within_reference"] and at_rest and active,
            window_stable=self.task_info["final_grasp_stable"],
            just_acquired=acquired,
            acquisition_eef_tail_steps=tail,
        )
        failure = None if held else self.support.failure(sample, lifted_once)
        exhausted = not active and started and self.support.ready
        self._exhausted_steps = self._exhausted_steps + 1 if exhausted else 0
        if not failure and self._exhausted_steps >= 8:
            failure = "plan_exhausted:no_grasp_after_plan"
        # The v0.6 clutter task can veto success on the same control step.
        failure = self._clutter_failure(sample) or failure
        success = success and failure is None
        self.done = success or failure is not None
        self.task_info.update(grasped=held, lift_success_steps=self._lift_success_steps,
                              success=success, failure_reason=failure)
        return self.task_info
