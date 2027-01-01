"""Opt-in robot self-clearance precheck for interactive agent evaluation.

Only ``policy_eval.PolicySource`` uses this, and only when the evaluation is run
with ``--self-collision-precheck`` (a separate evaluation protocol). Before a
policy command executes, the joint path from the measured pose to the command's
targets is checked on the robot's own collision geometry by the environment's
``SelfCollisionChecker``. A rejected command is replaced by a hold at the
measured pose that keeps the previously commanded gripper widths, and the
policy is told which robot pair failed.

Feedback carries robot-self information only (robot body pair, distance,
required margin, checked path frames, held gripper targets); never the scene,
target, obstacles or any task judgement. This is a static path check, not a
dynamic tracking guarantee: the runtime self-collision monitor and the verdict
that uses it are unchanged, so a self-collision the precheck misses still fails
the problem.

The feedback is sent as the request key ``action_feedback``; whether the policy
server reads it is not checked. The model-side ``MomanipInputs`` keeps only its
whitelisted keys, so the momanip and pi05 servers never see it; only an agent
that reads it (rax_momanip) uses it. A server that keeps an action history also
still records the rejected step's predicted action as executed.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

PROTOCOL_SUFFIX = "_agent_precheck_feedback_v1"
REJECTION_REASON = "self_clearance_path_rejected"
HOLD_ACTION = "held_measured_pose_and_previous_gripper_command"
# Keys of the feedback sent to the policy (PolicySource adds rejected_at_step).
FEEDBACK_KEYS = frozenset({"accepted", "reason", "action", "pair", "distance_m",
                           "required_margin_m", "checked_frames", "gripper_targets"})


class PrecheckError(RuntimeError):
    """The precheck could not run or no safe hold exists; the problem cannot continue."""


def _robot_states(command, key: str, robot_prim: str):
    states = list(command.command.get(key, ()))
    if any(getattr(state, "prim_path", robot_prim) != robot_prim for state in states):
        raise PrecheckError(f"self_collision_precheck:unexpected_prim_in_{key}")
    return states


def _query(checker, command, robot_prim: str, stage: str) -> dict[str, Any]:
    try:
        check = checker.check_commands([command], robot_prim)
    except Exception as exc:
        raise PrecheckError(f"self_collision_precheck:{stage}_query_failed: "
                            f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(check, dict) or check.get("ok") not in (True, False):
        raise PrecheckError(f"self_collision_precheck:{stage}_invalid_result")
    return check


def checked_command(command, *, checker, joint_positions: dict[str, float],
                    base_pose, robot_prim: str,
                    previous_gripper_widths: dict[str, float]):
    """Return ``(command, None)`` if its path is clear, else ``(hold, feedback)``.

    ``joint_positions`` are the measured joints, ``base_pose`` the measured
    (position, xyzw) chassis pose. The hold keeps the previous *commanded*
    gripper widths, never a measured width: an object can hold closed fingers
    apart, and a hold read from the measurement would look like a release to
    the grasp latch. A gripper with no previous command (the first command of
    the episode) keeps this command's own width.
    """
    if checker is None or not hasattr(checker, "check_commands"):
        raise PrecheckError("self_collision_precheck:checker_missing")
    _robot_states(command, "joint_states", robot_prim)
    _robot_states(command, "rigid_body_states", robot_prim)
    check = _query(checker, command, robot_prim, "command")
    if check["ok"]:
        return command, None

    held = deepcopy(command)
    for state in _robot_states(held, "joint_states", robot_prim):
        try:
            positions = np.asarray([joint_positions[name] for name in state.names], dtype=float)
        except KeyError as exc:
            raise PrecheckError("self_collision_precheck:missing_measured_joint") from exc
        if not np.all(np.isfinite(positions)):
            raise PrecheckError("self_collision_precheck:invalid_measured_joint")
        state.positions = positions
    position, orientation = (np.asarray(value, dtype=float).copy() for value in base_pose)
    if (position.shape != (3,) or orientation.shape != (4,)
            or not np.all(np.isfinite(position)) or not np.all(np.isfinite(orientation))):
        raise PrecheckError("self_collision_precheck:invalid_measured_base_pose")
    for state in _robot_states(held, "rigid_body_states", robot_prim):
        state.position = position.copy()
        state.orientation = orientation.copy()
    widths = {name: float(previous_gripper_widths.get(name, width))
              for name, width in command.command.get("gripper_widths", {}).items()}
    if not all(np.isfinite(width) for width in widths.values()):
        raise PrecheckError("self_collision_precheck:invalid_previous_gripper_command")
    if "gripper_widths" in held.command:
        held.command["gripper_widths"] = widths
    if not _query(checker, held, robot_prim, "hold")["ok"]:
        raise PrecheckError("self_collision_precheck:no_safe_measured_hold")

    violation = check.get("violation") or {}
    pair = violation.get("pair", check.get("pair"))
    feedback = {
        "accepted": False,
        "reason": REJECTION_REASON,
        "action": HOLD_ACTION,
        "pair": [str(name) for name in pair] if pair is not None else None,
        "distance_m": float(violation.get("distance", check.get("min_distance", 0.0))),
        "required_margin_m": float(violation.get("required_margin", check.get("hard_margin", 0.0))),
        "checked_frames": int(check.get("checked_frames", 0)),
        "gripper_targets": widths,
    }
    assert set(feedback) == FEEDBACK_KEYS
    held.metadata = dict(held.metadata or {}, self_collision_precheck_rejected=True)
    return held, feedback
