"""Evaluate a WebSocket policy in the live simulator.

Restore the initial state and check it against the package before making
predictions. Each action advances control_dt / physics_dt simulation steps.
The policy shares the chassis and violation checks with recorded replay.
See docs/reproduction.md for the scope of the online validation.
"""
from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from nav2manip_score import cli as scoring, records
from nav2manip_score.protocol import (
    BENCHMARK_METRICS_VERSION, EVALUATION_PROTOCOL, TIME_LIMITS_S, _current_metrics,
    DISTRACTOR_LIFT_REFERENCE, GRASP_CONTACT, GRASP_STEPS,
    check_paper_cameras, check_v5_rules, evaluation_reference, paper_spl, spl_metrics,
)

from long_horizon_vla.benchmark import config as bconfig
from long_horizon_vla.utils.momanip_eval_watchdog import PROGRESS_ENV

VALIDATION_STATUS = "Online paper score equivalence remains unverified. See docs/reproduction.md."
# Step-counted task thresholds keep their values; at 20 Hz they
# span twice the certificate's (40 Hz) time.
STEP_COUNTED = tuple(GRASP_STEPS)
PHYSICS_DT = 0.0005
# policy_stats keys recording the initial gripper width behind the cylinder hold.
INITIAL_GRIPPER_DIAGNOSTICS = ("initial_measured_gripper_width", "initial_direct_gripper_width",
                               "initial_hold_gripper_widths", "first_command_gripper_widths")


def evaluation_protocol(self_collision_precheck: bool = False) -> str:
    """The default protocol, or its opt-in agent variant with the self-clearance precheck.

    The variant is a different protocol: its results never resume or summarize together
    with the default one.
    """
    if not self_collision_precheck:
        return EVALUATION_PROTOCOL
    from long_horizon_vla.benchmark.agent_precheck import PROTOCOL_SUFFIX
    return EVALUATION_PROTOCOL + PROTOCOL_SUFFIX


PROGRESS_INTERVAL_S = 5.0
_last_progress = [0.0]
# A hang leaves no traceback (Kit keeps the process alive and prints "zenity: not found").
# faulthandler's own C thread (no GIL needed) writes every Python thread's stack to
# "<progress>.stacks.txt" when progress stops for this long, and again every interval after.
STACK_DUMP_AFTER_S = 120.0
_stack_handle = [None]


def report_progress(stage: str, step: int | None = None, *, force: bool = False) -> None:
    """Liveness for the evaluation worker's stall watchdog.

    Written from the evaluation's own control flow (never a background thread), so a hung
    simulator stops updating it. The stage changes to ``rollout`` during control.
    Writes are atomic and throttled to ``PROGRESS_INTERVAL_S`` unless forced.
    A write failure leaves the episode running.
    """
    path = os.environ.get(PROGRESS_ENV)
    now = time.time()
    if not path or (not force and now - _last_progress[0] < PROGRESS_INTERVAL_S):
        return
    _last_progress[0] = now
    try:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump({"stage": stage, "step": step, "time": now, "pid": os.getpid()}, handle)
        os.replace(tmp, path)
    except OSError:
        return
    _arm_stack_dump(f"{path}.stacks.txt")


def _arm_stack_dump(stack_path: str) -> None:
    """(Re)start the no-progress stack dump; each progress report pushes it back."""
    import faulthandler

    try:
        if _stack_handle[0] is None or _stack_handle[0].name != stack_path:
            _stack_handle[0] = open(stack_path, "a", encoding="utf-8")
        faulthandler.dump_traceback_later(STACK_DUMP_AFTER_S, repeat=True, file=_stack_handle[0])
    except (OSError, ValueError, RuntimeError):
        pass


def policy_verdict(execution, self_collision_safety):
    """A latched self-clearance violation invalidates pass, not task completion.

    The environment's checker continues at physics substeps with termination
    disabled. Its first failure stays latched even if later poses are clear.
    """
    if not isinstance(self_collision_safety, dict) or "failure" not in self_collision_safety:
        raise ValueError("Self-collision monitoring evidence is missing")
    detected = self_collision_safety.get("failure") is not None
    violations = dict(execution.violations, self_collision_detected=detected,
                      self_collision_safety=self_collision_safety)
    violations["violated"] = bool(violations.get("violated") or detected)
    return {"task_success": bool(execution.success),
            "pass": bool(execution.success) and not violations["violated"], "violations": violations}


class AuxiliaryMetrics:
    """Diagnostic only: fixed initial target XY, measured base XY, final stable grasp.

    Observe S0 and every post-action state, including the terminal step. Entering
    the 3 m circle once stays true even if the robot subsequently leaves it.
    """

    def __init__(self, target_position):
        self.target_xy = np.asarray(target_position, dtype=float)[:2].copy()
        if self.target_xy.shape != (2,) or not np.isfinite(self.target_xy).all():
            raise ValueError("Invalid initial target position for navigation metric")
        self.first_step = None
        self.first_distance = None
        self.minimum_distance = None
        # Measured base path for SPL: every observed state, S0 included.
        self.last_xy = None
        self.path_length_m = 0.0

    def observe(self, step, info):
        xy = np.asarray(info["robot_world_pose"][0], dtype=float)[:2]
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Invalid measured base position for navigation metric")
        if self.last_xy is not None:
            self.path_length_m += float(np.linalg.norm(xy - self.last_xy))
        self.last_xy = xy.copy()
        distance = float(np.linalg.norm(xy - self.target_xy))
        self.minimum_distance = distance if self.minimum_distance is None else min(self.minimum_distance, distance)
        if self.first_step is None and distance <= 3.0:
            self.first_step, self.first_distance = int(step), distance

    def result(self, final_info):
        grasped = final_info.get("final_grasp_stable", final_info.get("grasped"))
        return {
            "navigation_entered_target_3m": self.first_step is not None,
            "navigation_entered_target_3m_step": self.first_step,
            "navigation_entered_target_3m_distance_m": self.first_distance,
            "navigation_minimum_target_distance_m": self.minimum_distance,
            "navigation_target_world_xy": self.target_xy.tolist(),
            "navigation_metric_protocol": "initial_target_xy_measured_base_xy_inclusive3m_v1",
            "final_grasped": bool(grasped) if grasped is not None else None,
        }


def auxiliary_summary(items):
    """Keep all selected problems in the denominator; expose missing evidence."""
    n = len(items)
    def measured(key):
        return [r[key] for r in items if r.get("status") == "completed" and isinstance(r.get(key), bool)]
    navigation, grasped = measured("navigation_entered_target_3m"), measured("final_grasped")
    return dict(navigation_entered_target_3m_episodes=sum(navigation),
                navigation_entered_target_3m_rate=sum(navigation) / n if n else None,
                final_grasped_episodes=sum(grasped),
                final_grasp_retention_rate=sum(grasped) / n if n else None,
                auxiliary_metrics_missing={"navigation_entered_target_3m": n - len(navigation),
                                           "final_grasped": n - len(grasped)})


# Each collision kind the benchmark reports, in report order.
COLLISION_KINDS = ("self_collision", "cylinder_movable_overlap", "cylinder_switch_overlap",
                   "pushed_object", "scene_contact", "scene_contact_over_threshold")


def _first_step_at(simulation_time, start_time: float, control_dt: float) -> int | None:
    """The control step (1-based, as ``steps``) whose interval holds ``simulation_time``."""
    if simulation_time is None:
        return None
    return max(int(math.ceil((float(simulation_time) - float(start_time)) / control_dt - 1e-9)), 0)


def collision_metrics(violations: dict[str, Any], cylinder: dict[str, Any] | None,
                      self_collision: dict[str, Any] | None, *, start_time: float,
                      control_dt: float) -> dict[str, Any]:
    """Every collision kind on its own; recorded, never a stop by itself.

    ``violations`` is the run's ``ViolationMonitor.summary`` (exact geometry only:
    robot contacts are off while the chassis runs as the cylinder), ``cylinder``
    the prefix stats, ``self_collision`` the latched checker summary.
    """
    # Offstage platforms are excluded only from displacement checks.
    watched = set(violations.get("watched") or ())
    watched.update(violations.get("offstage_platforms") or ())
    contacts = violations.get("robot_contacts") or {}
    over = set(violations.get("robot_contact_violations") or ())
    by_other: dict[str, dict[str, Any]] = {}
    for key, entry in contacts.items():
        other = key.split("|", 1)[1] if "|" in key else key
        row = by_other.setdefault(other, {"steps": 0, "first_step": None, "max_penetration_m": 0.0,
                                          "over_threshold": False,
                                          "kind": ("object_or_platform"
                                                   if any(other == w or other.startswith(w + "/") for w in watched)
                                                   else "static_scene")})
        row["steps"] = max(row["steps"], int(entry.get("steps") or 0))
        first = entry.get("first_step")
        if first is not None:  # the monitor's command index; +1 is the step count after it
            first = int(first) + 1
            row["first_step"] = first if row["first_step"] is None else min(row["first_step"], first)
        row["max_penetration_m"] = max(row["max_penetration_m"], float(entry.get("max_penetration_m") or 0.0))
        row["over_threshold"] = row["over_threshold"] or key in over
    translation = violations.get("max_translation_m") or {}
    rotation = violations.get("max_rotation_deg") or {}
    thresholds = violations.get("thresholds") or {}
    moved = list(violations.get("moved") or ())
    failure = (self_collision or {}).get("failure")
    movable = dict((cylinder or {}).get("movable_overlaps") or {})
    switch = list((cylinder or {}).get("switch_overlaps") or ())
    first_contact = [r["first_step"] for r in by_other.values() if r["first_step"] is not None]
    kinds = {
        "self_collision": failure is not None,
        "cylinder_movable_overlap": bool(movable),
        "cylinder_switch_overlap": bool(switch),
        "pushed_object": bool(moved),
        "scene_contact": bool(by_other),
        "scene_contact_over_threshold": any(r["over_threshold"] for r in by_other.values()),
    }
    return {
        "any": any(kinds.values()),
        "kinds": kinds,
        "self_collision": {"detected": failure is not None,
                           "first_step": (_first_step_at(failure.get("simulation_time"), start_time, control_dt)
                                          if failure else None),
                           "phase": (failure or {}).get("phase"),
                           "reason": (failure or {}).get("reason")},
        "cylinder_movable_overlap": {"prims": movable, "steps": int(sum(movable.values()))},
        "cylinder_switch_overlap": {"pairs": switch},
        "pushed_object": {"prims": moved, "count": len(moved),
                          "max_translation_m": max((float(translation.get(p, 0.0)) for p in moved), default=0.0),
                          "max_rotation_deg": max((float(rotation.get(p, 0.0)) for p in moved), default=0.0),
                          "thresholds": {k: thresholds.get(k) for k in ("max_translation_m", "max_rotation_deg")}},
        "scene_contact": {"bodies": by_other, "count": len(by_other),
                          "over_threshold_count": sum(r["over_threshold"] for r in by_other.values()),
                          "static_scene_count": sum(r["kind"] == "static_scene" for r in by_other.values()),
                          "object_or_platform_count": sum(r["kind"] != "static_scene" for r in by_other.values()),
                          "first_step": min(first_contact) if first_contact else None,
                          "max_penetration_m": max((r["max_penetration_m"] for r in by_other.values()), default=0.0),
                          "penetration_threshold_m": thresholds.get("robot_contact_max_penetration_m")},
    }


def completion_metrics(execution, control_dt: float) -> dict[str, Any]:
    """Steps and time to finish the task; None when it was not finished.

    ``execute`` stops at the success step, so ``execution.steps`` is the step the
    task ended successfully. Simulated time; the rollout's wall time is separate.
    """
    done = bool(execution.success)
    return {"task_success": done,
            "steps": int(execution.steps) if done else None,
            "time_s": float(execution.steps * control_dt) if done else None,
            "physics_time_s": float(execution.trace_time[-1] - execution.trace_time[0]) if done else None,
            "rollout_wall_s": float(execution.wall_s)}


def certificate_path_length(certificate: dict[str, Any]) -> float | None:
    """The certified expert's planar base path (``base_path``: every 4th 40 Hz state, then the last)."""
    path = certificate.get("base_path") or {}
    rows = [row[:2] for row in path.get("x_y_yaw") or []]
    if path.get("final") is not None:
        rows.append(path["final"][:2])
    if len(rows) < 2:
        return None
    xy = np.asarray(rows, dtype=float)
    if not np.isfinite(xy).all():
        return None
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def reference_length(problem_dir: Path, problem: dict[str, Any]) -> float | None:
    length = evaluation_reference(problem)
    if length is not None:
        return length
    return certificate_path_length(bconfig.read_json(problem_dir / "certificate" / "certify.json"))


def stuck_metrics(cylinder: dict[str, Any] | None, control_dt: float) -> dict[str, Any]:
    """Navigation stuck: while the chassis runs as the cylinder, the
    steps it could not move at all (held) and the steps it slid along an obstacle."""
    steps = int((cylinder or {}).get("steps") or 0)
    held, slid = int((cylinder or {}).get("held_steps") or 0), int((cylinder or {}).get("slid_steps") or 0)
    return {"cylinder_steps": steps, "held_steps": held, "slid_steps": slid,
            "held_ratio": held / steps if steps else None, "slid_ratio": slid / steps if steps else None,
            "held_s": held * control_dt, "switched_at": (cylinder or {}).get("switched_at")}


def benchmark_metrics(execution, self_collision: dict[str, Any] | None, control_dt: float, *,
                      path_length_m: float | None = None,
                      reference_path_m: float | None = None) -> dict[str, Any]:
    return {"version": BENCHMARK_METRICS_VERSION,
            "collisions": collision_metrics(execution.violations or {}, execution.cylinder, self_collision,
                                            start_time=float(execution.trace_time[0]), control_dt=control_dt),
            "completion": completion_metrics(execution, control_dt),
            "spl": spl_metrics(bool(execution.success), path_length_m, reference_path_m),
            "navigation_stuck": stuck_metrics(execution.cylinder, control_dt)}


def outcome_reason(row: dict[str, Any]) -> str:
    """Why a problem did not pass (a report, not a metric): the failure reason, or the
    violation kinds when the task itself was done."""
    if row.get("pass"):
        return "pass"
    if row.get("status") != "completed":
        return str(row.get("status") or "no_verdict")
    if row.get("task_success"):
        metrics = _current_metrics(row)
        kinds = [k for k, v in ((metrics or {}).get("collisions") or {}).get("kinds", {}).items() if v]
        return "task_success_with_violation:" + ("+".join(kinds) if kinds else "other")
    return str(row.get("failure_reason") or "task_failed_unspecified")


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    array = np.asarray(values, dtype=float)
    return {"n": int(array.size), "mean": float(array.mean()), "median": float(np.median(array)),
            "p90": float(np.percentile(array, 90)), "max": float(array.max())}


def metrics_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    """All selected problems stay in the denominator; a completed problem without
    current ``benchmark_metrics`` (an older result) is counted as missing, not as clean."""
    n = len(items)
    measured = [m for r in items if r.get("status") == "completed" and (m := _current_metrics(r))]
    collisions = [m["collisions"] for m in measured]

    def rate(count: int):
        return count / n if n else None

    kinds = {}
    for kind in COLLISION_KINDS:
        count = sum(bool(c["kinds"].get(kind)) for c in collisions)
        kinds[kind] = {"episodes": count, "rate": rate(count)}
    done = [m["completion"] for m in measured if m["completion"].get("task_success")]
    passed = [m["completion"] for r in items if r.get("pass") and (m := _current_metrics(r))]
    collided = sum(bool(c["any"]) for c in collisions)
    spl = [m["spl"]["spl"] for m in measured if (m.get("spl") or {}).get("spl") is not None]
    stuck = [m["navigation_stuck"] for m in measured if (m.get("navigation_stuck") or {}).get("cylinder_steps")]
    return {"metrics_version": BENCHMARK_METRICS_VERSION,
            # Over every selected problem: a problem without a measured SPL counts 0.
            "spl": sum(spl) / n if n else None,
            "paper_spl": sum(paper_spl(r) or 0.0 for r in items) / n if n else None,
            "spl_missing": n - len(spl),
            "navigation_held_ratio_mean": float(np.mean([s["held_ratio"] for s in stuck])) if stuck else None,
            "navigation_slid_ratio_mean": float(np.mean([s["slid_ratio"] for s in stuck])) if stuck else None,
            "navigation_held_s": _stats([s["held_s"] for s in stuck]),
            "metrics_measured": len(measured),
            "metrics_missing": n - len(measured),
            "collision_any_episodes": collided,
            "collision_any_rate": rate(collided),
            "collision_kinds": kinds,
            "pushed_objects_total": sum(int(c["pushed_object"]["count"]) for c in collisions),
            "completion_steps_task_success": _stats([c["steps"] for c in done]),
            "completion_time_s_task_success": _stats([c["time_s"] for c in done]),
            "completion_steps_pass": _stats([c["steps"] for c in passed if c.get("steps") is not None]),
            "completion_time_s_pass": _stats([c["time_s"] for c in passed if c.get("time_s") is not None])}


def time_limit_s(track: str) -> float:
    try:
        return TIME_LIMITS_S[track]
    except KeyError as exc:
        raise ValueError(f"unknown benchmark track: {track!r}") from exc


def step_budget(track: str, control_dt: float) -> int:
    """Only complete control steps that fit inside the track's simulated-time cap."""
    if not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("control_dt must be positive and finite")
    steps = math.floor(time_limit_s(track) / control_dt + 1e-9)
    if steps < 1:
        raise ValueError("control_dt exceeds the track time limit")
    return steps


def execution_timing(execution, max_steps: int, control_dt: float) -> dict[str, Any]:
    """Report exhaustion of the policy budget even if the task itself has no timeout.

    A collision can end the last control interval at a physics substep; preserve
    that actual duration separately from the nominal control-step budget.
    """
    exhausted = (execution.steps >= max_steps and not execution.success
                 and not execution.terminated and not execution.truncated)
    return {
        "duration_s": execution.steps * control_dt,
        "physics_duration_s": float(execution.trace_time[-1] - execution.trace_time[0]),
        "time_limit_reached": bool(exhausted),
        "truncated": bool(execution.truncated or exhausted),
        "failure_reason": execution.failure_reason or ("time_limit" if exhausted else None),
    }


def _uses_paper_instructions(prompt):
    from nav2manip_score.instructions import is_paper_version

    return is_paper_version(prompt.get("instruction_source", {}).get("version"))


def check_resume_protocol(out: Path, problem_ids: list[str], *, instructions=None,
                          package_root: Path | None = None, policy_identity: dict | None = None,
                          opaque_episode_id: bool | None = None,
                          protocol: str = EVALUATION_PROTOCOL, replan_steps: int | None = None,
                          render_profile: str | None = None, ik_validation_profile: str | None = None) -> dict:
    """Return the exact records checked before scheduling work or combining scores."""
    cached = {}
    identity = None if policy_identity is None else records.policy_identity({"policy_identity": policy_identity})
    digest = None
    settings = {"replan_steps": replan_steps, "render_profile": render_profile,
                "ik_validation_profile": ik_validation_profile, "control_dt": None}
    for pid in problem_ids:
        path = Path(out) / "problems" / pid / "result.json"
        if not path.is_file():
            continue
        row = bconfig.read_json(path)
        if (not isinstance(row, dict) or row.get("status") not in ("completed", "policy_error", "no_verdict")):
            raise ValueError(f"Invalid episode result in {path}")
        saved_identity = records.policy_identity(row)
        if identity is not None and saved_identity != identity:
            raise ValueError(f"{path}: policy identity differs. Use a new --out directory.")
        identity = saved_identity
        cached[pid] = row
        if row.get("problem_id") != pid:
            raise ValueError(f"Invalid episode result in {path}: problem ID differs from directory name")
        if (row.get("evaluation_protocol") != protocol
                or row.get("track") not in TIME_LIMITS_S
                or row.get("time_limit_s") != TIME_LIMITS_S.get(row.get("track"))):
            raise ValueError(f"{path}: evaluation protocol differs; use a new --out directory")
        mode = row.get("opaque_episode_id", False)
        if type(mode) is not bool or (opaque_episode_id is not None and mode != opaque_episode_id):
            raise ValueError(f"{path}: episode ID mode differs; use a new --out directory")
        opaque_episode_id = mode
        # Errors can occur before the worker receives the policy metadata.
        if row.get("status") == "completed":
            spec = row.get("protocol")
            if not isinstance(spec, dict) or spec.get("evaluation_protocol") != protocol:
                raise ValueError(f"{path}: invalid saved protocol")
            for name, expected_value in settings.items():
                actual = spec.get(name)
                if actual is None or (expected_value is not None and actual != expected_value):
                    raise ValueError(f"{path}: {name} differs (saved {actual!r}, expected {expected_value!r}). "
                                     "Use a new --out directory.")
                # Server defaults must also agree across completed episodes.
                settings[name] = actual
            saved = row.get("policy_metadata_sha256")
            records.check_policy_digest(pid, saved)
            if digest is not None and digest != saved:
                raise ValueError(f"{path}: mixed policy metadata. Use a new --out directory.")
            digest = saved
            try:
                if type(row.get("steps")) is not int or row["steps"] < 0:
                    raise ValueError("invalid step count")
                start = None
                prompt = instructions[pid] if instructions is not None else row
                split, track, length = row["split"], row["track"], None
                if package_root is not None:
                    problem_dir = Path(package_root) / "problems" / pid
                    problem = bconfig.read_json(problem_dir / "problem.json")
                    split, track = problem.get("split"), problem["track"]
                    length = reference_length(problem_dir, problem)
                    start = scoring.navigation_start(package_root, pid)
                paper = _uses_paper_instructions(prompt)
                if paper and spec["control_dt"] != 0.05:
                    raise ValueError("Fine and Coarse scoring requires 20 Hz")
                if (protocol == EVALUATION_PROTOCOL and spec["render_profile"] == "v125_exact"
                        and spec["ik_validation_profile"] == "legacy" and spec["control_dt"] == 0.05):
                    scoring.validate_result(row, pid, split, track, prompt, reference_m=length,
                                            require_paper_cameras=paper)
                else:
                    start = None
                    # Diagnostic configurations have their own control rate and camera set.
                    if protocol == EVALUATION_PROTOCOL:
                        check_v5_rules(spec, pid)
                    records.check_outcome(pid, row)
                    if (spec["max_steps"] != step_budget(track, spec["control_dt"])
                            or row["steps"] > spec["max_steps"] or row["initial"]["ok"] is not True
                            or row["camera_contract_audit"]["status"] != "passed"):
                        raise ValueError("invalid diagnostic budget, initial state or camera audit")
                records.verify_trace(path, pid, row.get("trace_sha256"), row["steps"], row=row, start=start)
            except records.INPUT_ERRORS as exc:
                raise ValueError(f"{path}: {exc}. Restore the saved files or use a new --out directory.") from exc
        if instructions is not None:
            expected = instructions[pid]
            actual_source = row.get('instruction_source', {'source': 'package', 'version': 'sealed_problem_v1'})
            if (row.get('instruction') != expected['instruction']
                    or row.get('instruction_sha256') != expected['instruction_sha256']
                    or actual_source != expected['instruction_source']):
                raise ValueError(f'{path}: instruction identity differs; use a new --out directory')
    return cached


class PolicyError(RuntimeError):
    """The policy broke the interface: bad metadata or actions, a timeout, a lost connection."""


def resolve_control_dt(metadata: dict[str, Any]) -> float:
    """The old evaluator's control_dt and sample_hz checks; the benchmark has no override."""
    if "control_dt" not in metadata:
        raise PolicyError("policy metadata has no control_dt")
    control_dt = float(metadata["control_dt"])
    if not math.isfinite(control_dt) or control_dt <= 0.0:
        raise PolicyError(f"control_dt must be positive and finite, got {control_dt}")
    if "sample_hz" in metadata:
        sample_hz = float(metadata["sample_hz"])
        if not math.isfinite(sample_hz) or abs(sample_hz - 1.0 / control_dt) > 1e-6:
            raise PolicyError(f"sample_hz={sample_hz} does not match control_dt={control_dt}")
    substeps = control_dt / PHYSICS_DT
    if abs(substeps - round(substeps)) > 1e-9:
        raise PolicyError(f"control_dt={control_dt} is not a multiple of the physics step {PHYSICS_DT}")
    return control_dt


def check_metadata(metadata: dict[str, Any], replan_steps: int, *, paper: bool = True) -> None:
    from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import _validate_metadata
    from long_horizon_vla.runtime.policy_client import validate_reference_metadata

    try:
        if type(replan_steps) is not int or replan_steps <= 0:
            raise ValueError("replan_steps must be a positive integer")
        if metadata.get("observation_schema") == "momanip_openpi_state22_v1":
            validate_reference_metadata(metadata, replan_steps)
        _validate_metadata(metadata, replan_steps)
        if paper:
            check_paper_cameras(metadata.get("image_keys"))
    except (ValueError, TypeError, OverflowError) as exc:
        raise PolicyError(str(exc)) from exc
    unsupported = {k: metadata.get(k) for k in ("action_prefix_horizon", "action_history_horizon")
                   if int(metadata.get(k, 0) or 0)}
    if unsupported:
        raise PolicyError(f"not supported by the benchmark evaluator (sync inference only): {unsupported}")


def _joint_qpos(model, data, name: str) -> float:
    import mujoco

    for j in range(model.njnt):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if joint == name or joint.endswith("/" + name):
            return float(data.qpos[model.jnt_qposadr[j]])
    raise KeyError(f"joint {name} not in the model")


class PolicySource:
    """A websocket policy as an ``evalworld.execute`` command source (``CommandList``'s interface).

    Every command carries the ``ROBOT_CONTACTS_OFF`` stamp, so each problem starts
    as the cylinder and ``execute`` alone decides the one-way switch. The
    cylinder rule measures against the initial pose, and a command running as the
    cylinder has its non-chassis targets written back to that pose and the
    certificate prefix's kinematic flags.
    """

    def __init__(self, world, client, metadata: dict[str, Any], *, observation: dict[str, Any],
                 info: dict[str, Any], instruction: str, episode_id: str, max_steps: int,
                 replan_steps: int, render_profile, sensor_paths: dict[str, str],
                 inference_timeout_s: float, control_dt: float,
                 self_collision_precheck: bool = False) -> None:
        from long_horizon_vla.agent.momanip_delta_eef import MomanipCompactObservationBuilder
        from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import _history_sampling_owner

        self.world, self.client, self.metadata = world, client, metadata
        self.initial = (observation, info)
        self.instruction, self.episode_id = instruction, episode_id
        self.max_steps, self.replan_steps = int(max_steps), int(replan_steps)
        self.render_profile, self.sensor_paths = render_profile, sensor_paths
        self.inference_timeout_s, self.control_dt = float(inference_timeout_s), float(control_dt)
        self.image_keys = [str(k) for k in metadata["image_keys"]]
        self.image_size = (None if metadata.get("accepts_native_image_size", False)
                           else tuple(int(v) for v in metadata["image_size"]))
        self.history_key = str(metadata.get("history_head_image_key", self.image_keys[0]))
        self.history_owner = _history_sampling_owner(metadata)
        self.server_history = self.history_owner == "policy_server"
        self.history_session_id = uuid.uuid4().hex
        self.history_started = False
        self.history_end_attempted = False
        self.transport_failed = False
        self.state_builder = MomanipCompactObservationBuilder(
            gripper_state_mode=str(metadata.get("gripper_state_mode", "binary")),
            observation_schema=str(metadata["observation_schema"]))
        self.state_builder.reset()
        self.plan: collections.deque = collections.deque()
        self.prefix = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.stats = {"inferences": 0, "inference_s": [], "ik_failures": 0, "render_s": [], "steps": 0,
                      "history_updates": 0, "history_cleanup": "not_started"}
        from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import _StateAuditAccumulator
        self.state_audit = (_StateAuditAccumulator(metadata, warmup_samples=5,
                                                  max_outside_fraction_per_dim=0.5)
                            if metadata.get("state_audit_enabled") is True else None)
        self.initial_state_audit = None
        self.camera_audit = {}
        self.diagnostic_dir = None
        self.diagnostics = None
        # Opt-in agent protocol only; with it off nothing below is added to the
        # requests, commands or stats.
        self.self_collision_precheck = bool(self_collision_precheck)
        self.action_feedback = None
        self.last_gripper_widths: dict[str, float] = {}
        if self.self_collision_precheck:
            self.stats.update(self_collision_precheck_checked_commands=0,
                              self_collision_precheck_rejections=0,
                              self_collision_precheck_skipped_in_cylinder=0,
                              self_collision_precheck_events=[])

    def __len__(self) -> int:
        return self.max_steps

    def may_use_cylinder(self) -> bool:
        return True

    def start(self, prefix) -> None:
        self.prefix = prefix

    def _images(self, observation) -> dict[str, np.ndarray]:
        import cv2

        from long_horizon_vla.app.render.momanip.camera_projection import remap_sensor_data

        started = time.monotonic()
        env = self.world.env
        env.renderer.set_physics_snapshot(observation["snapshot"])
        env.renderer.step(self.render_profile.render_substeps, physics=False, render=True)
        configs = {s.prim_path: s for s in env.scene_config.sensors}
        rendered = {}
        for key, path in self.sensor_paths.items():
            sensor = env.renderer.get_sensor(path)
            data = sensor.get_data()
            if data is None:
                raise RuntimeError(f"RGB sensor returned None: {key}")
            config = configs[path]
            native = (config.info or {}).get("momanip_native_camera_projection")
            if native and getattr(sensor, "_momanip_native_camera_map", None) is None:
                raise RuntimeError(f"Native camera mapping missing: {key}")
            pixels = np.asarray(remap_sensor_data(sensor, data))[..., :3]
            if native:
                target = config.info["momanip_native_output"]
                if pixels.shape[:2] != (target["height"], target["width"]):
                    raise RuntimeError(f"Native camera dimensions differ: {key}: {pixels.shape}")
            if pixels.dtype != np.uint8:
                scale = 255 if np.issubdtype(pixels.dtype, np.floating) and pixels.max() <= 1 else 1
                pixels = np.clip(pixels * scale, 0, 255).astype(np.uint8)
            rendered[key] = pixels
            self.camera_audit[key] = {"shape": list(pixels.shape), "projection": native,
                                      "native_projection_runtime_verified": bool(native)}
        self.stats["render_s"].append(time.monotonic() - started)
        size = self.image_size
        return {key: np.ascontiguousarray(
            rendered[key] if size is None or rendered[key].shape[:2] == size
            else cv2.resize(rendered[key], (size[1], size[0]), interpolation=cv2.INTER_LINEAR))
            for key in self.image_keys}

    def _infer(self, request: dict[str, Any], *, inference: bool = True) -> dict[str, Any]:
        started = time.monotonic()
        future = self.executor.submit(self.client.infer, request)
        try:
            response = future.result(timeout=self.inference_timeout_s)
        except concurrent.futures.TimeoutError as exc:
            self.transport_failed = True
            raise PolicyError(f"inference timed out after {self.inference_timeout_s} s") from exc
        except Exception as exc:  # connection closed, server error string
            self.transport_failed = True
            raise PolicyError(f"inference failed: {type(exc).__name__}: {exc}") from exc
        if inference:
            self.stats["inference_s"].append(time.monotonic() - started)
            self.stats["inferences"] += 1
        return response

    def command(self, index: int, observation, info: dict[str, Any]):
        from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import (
            _validate_actions, _align_initial_source_state, _update_state_audits,
        )
        from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF

        report_progress("rollout", index)
        if observation is None:
            observation, info = self.initial
        controller = self.world.controller
        state = self.state_builder.build(observation, info)
        if index == 0 and self.metadata.get("observation_schema") == "momanip_openpi_state22_v1":
            state, self.initial_state_audit = _align_initial_source_state(
                state, self.world.episode, self.metadata, source_start_frame=0,
                zero_first_non_settle_base_velocity=True)
        images = self._images(observation)
        if index == 0 and self.diagnostic_dir is not None:
            import cv2
            self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.diagnostic_dir / "wire_state.npy", state, allow_pickle=False)
            for key, pixels in images.items():
                if not cv2.imwrite(str(self.diagnostic_dir / (key.rsplit(".", 1)[-1] + ".png")),
                                   pixels[..., ::-1]):
                    raise RuntimeError(f"Cannot save first policy camera: {key}")
        if not self.plan:
            request = {"observation/state": state, "observation/images": images,
                       "prompt": self.instruction, "episode_id": self.episode_id, "step": index}
            if self.server_history:
                request.update(history_session_id=self.history_session_id, history_reset=index == 0)
                self.history_started = True
            if self.self_collision_precheck and self.action_feedback is not None:
                request["action_feedback"] = self.action_feedback
            if self.diagnostics is not None:
                self.diagnostics.request(request, self.prefix)
            response = self._infer(request)
            self.action_feedback = None
            try:
                _update_state_audits(self.state_audit, response, self.initial_state_audit)
                actions = _validate_actions(response.get("actions"), self.metadata)
            except (ValueError, RuntimeError) as exc:
                raise PolicyError(str(exc)) from exc
            if self.diagnostics is not None:
                self.diagnostics.response(actions)
            # eef_reference_mode=replan: each chunk re-anchors the TCP reference.
            controller.reset_eef_action_reference()
            self.plan.extend(actions[:self.replan_steps])
        elif self.server_history:
            response = self._infer({
                "observation/images": {self.history_key: images[self.history_key]},
                "episode_id": self.episode_id, "step": index,
                "history_session_id": self.history_session_id, "history_update_only": True,
            }, inference=False)
            if response.get("history_updated") is not True:
                raise PolicyError(f"policy server rejected history update at step {index}: {response}")
            self.stats["history_updates"] += 1
        command = controller.convert(self.plan.popleft(), observation, info)
        if not command.metadata["ik_ok"]:
            self.stats["ik_failures"] += 1
        command.metadata = {**(command.metadata or {}), ROBOT_CONTACTS_OFF: True}
        if self.prefix is not None and self.prefix.held_targets is None:
            self._hold_initial_pose(command)
        if self.self_collision_precheck:
            # After the initial hold: in the cylinder phase the check needs the held pose.
            command = self._precheck(index, command, observation, info)
        if self.diagnostics is not None:
            self.diagnostics.command(index, command, self.prefix)
        self.stats["steps"] += 1
        return command

    def _precheck(self, index: int, command, observation, info: dict[str, Any]):
        """Agent protocol: replace a self-colliding command by a measured hold and tell the policy.

        The held step still runs as one control step of the budget. The rest of the
        chunk is dropped, so the next step asks the policy again with the feedback.

        In the cylinder phase a command under the motion thresholds does not move the
        arm (evalworld executes ``prefix.hold_other_parts(command)`` with the robot's
        contacts off), so there is no motion to reject: it is not checked, only counted.
        An initial pose already inside the hard margin is then left to the runtime
        monitor instead of failing the problem here. A command that ends the phase runs
        as commanded and is checked as it is; with exact geometry the check fails closed.
        """
        from long_horizon_vla.benchmark.agent_precheck import PrecheckError, checked_command
        from long_horizon_vla.utils.snapshot_accessors import find_joint_state, joint_position_map

        robot_prim = info["robot_prim_path"]
        prefix = self.prefix
        in_cylinder_phase = bool(prefix is not None and prefix.switched_at is None
                                 and prefix.held_targets is not None
                                 and not prefix.moves_other_parts(command))
        if in_cylinder_phase:
            self.stats["self_collision_precheck_skipped_in_cylinder"] += 1
            self.last_gripper_widths.update(
                {name: float(width) for name, width in command.command.get("gripper_widths", {}).items()})
            return command
        try:
            checked, feedback = checked_command(
                command, checker=getattr(self.world.env, "self_collision_checker", None),
                joint_positions=joint_position_map(find_joint_state(observation["snapshot"], robot_prim)),
                base_pose=info["robot_world_pose"], robot_prim=robot_prim,
                previous_gripper_widths=self.last_gripper_widths)
        except PrecheckError as exc:
            raise PolicyError(str(exc)) from exc
        self.stats["self_collision_precheck_checked_commands"] += 1
        if feedback is not None:
            command = checked
            feedback = dict(feedback, rejected_at_step=int(index))
            self.stats["self_collision_precheck_rejections"] += 1
            # The phase goes to the stats only (always False while the cylinder phase is
            # skipped); the policy's feedback stays robot-only.
            self.stats["self_collision_precheck_events"].append(
                dict(feedback, in_cylinder_phase=in_cylinder_phase))
            self.action_feedback = feedback
            self.plan.clear()
            self.world.controller.reset_eef_action_reference()
        self.last_gripper_widths.update(
            {name: float(width) for name, width in command.command.get("gripper_widths", {}).items()})
        return command

    def _hold_initial_pose(self, command) -> None:
        """Plan §5.3: the rule measures against the initial pose, not the first (noisy) command."""
        from long_horizon_vla.utils.momanip_chassis_cylinder import _targets, _widths

        env = self.world.env
        model, data = env._require_simulator().model._model, env._require_simulator().data._data
        controller = self.world.controller
        targets = {name: _joint_qpos(model, data, name) for name in _targets(command)}
        # Why a policy loses the cylinder at once: its first command against the initial pose.
        self.stats["first_command_deviation"] = {
            name: float(value - targets[name]) for name, value in _targets(command).items()}
        self.stats["first_command_metadata"] = {k: v for k, v in (command.metadata or {}).items()
                                                if isinstance(v, (bool, int, float, str)) or v is None}
        closed, opened = controller.config.gripper_closed_width, controller.config.gripper_open_width
        measured = self.initial[1].get("measured_right_gripper_width")
        widths = {}
        for key in _widths(command):
            # The action's binary gripper at the initial width (_safe_hold_action's rule).
            widths[key] = closed if measured is None or float(measured) <= 0.5 * (closed + opened) else opened
        # Diagnostics only: does a missing info width close the hold
        # while the gripper is open? Nothing here changes the hold.
        self.stats["initial_measured_gripper_width"] = None if measured is None else float(measured)
        self.stats["initial_direct_gripper_width"] = self._direct_right_gripper_width()
        self.stats["initial_hold_gripper_widths"] = {str(k): float(v) for k, v in widths.items()}
        self.stats["first_command_gripper_widths"] = {
            str(k): float(v) for k, v in _widths(command).items()}
        self.prefix.hold(targets, widths)

    def _direct_right_gripper_width(self) -> float | None:
        """The compact observation's source of the right gripper width; None if unreadable."""
        try:
            robot = self.world.env._require_simulator().get_robot(self.initial[1]["robot_prim_path"])
            width = float(robot.get_gripper_width("right_gripper"))
        except Exception:
            return None
        return width if math.isfinite(width) else None

    def in_cylinder(self, command, prefix):
        held = prefix.hold_other_parts(command)
        held.metadata = {**(held.metadata or {}), "kinematic_chassis_pose": True, "lock_non_chassis_joints": True}
        return held

    def finish_history(self) -> None:
        """Release the server stream, including episodes that terminate between replans."""
        if not self.history_started or self.history_end_attempted:
            return
        if self.transport_failed:
            # Never queue another request behind a timed-out recv on this websocket.
            self.stats["history_cleanup"] = "unconfirmed_transport_error"
            return
        self.history_end_attempted = True
        self.stats["history_cleanup"] = "end_unconfirmed"
        response = self._infer({"episode_id": self.episode_id,
                                "history_session_id": self.history_session_id,
                                "history_end": True}, inference=False)
        if response.get("history_ended") is not True:
            raise PolicyError(f"policy server rejected history stream end: {response}")
        self.stats["history_cleanup"] = "ended"

    def close(self) -> None:
        try:
            self.finish_history()
        except Exception as exc:
            # Preserve the original rollout error and still write its result.
            self.stats["history_cleanup"] = f"error: {type(exc).__name__}: {exc}"
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)


def _benchmark_config(problem_dir: Path, track: str, overrides: dict[str, Path]) -> dict[str, Any]:
    packaged = problem_dir / "certificate" / "benchmark.json"
    if packaged.is_file():
        return bconfig.read_json(packaged)
    if track in overrides:
        return bconfig.read_json(overrides[track])["benchmark"]
    raise ValueError(f"{problem_dir.name}: the package has no certificate/benchmark.json; "
                     "give --benchmark-config TRACK=collection.json")


def _initial_matches(world, problem_dir: Path, problem: dict[str, Any]) -> dict[str, Any]:
    from long_horizon_vla.benchmark import certify, state_io

    initial = certify._initial_record(world)
    stored_state, stored_model, _, _ = state_io.load_state(problem_dir)
    result = {
        "initial_state_sha256_match": initial["state_sha256"] == problem["certificate"]["initial_state_sha256"],
        "initial_state_bitwise": bool(initial["state"].shape == stored_state.shape
                                      and np.array_equal(initial["state"], stored_state)),
        "model_state_match": all(np.array_equal(initial["model_state"][k], v) for k, v in stored_model.items()),
    }
    result["ok"] = all(result.values())
    return result


def evaluate_problem(package_root: Path, problem_id: str, *, bundle: Path, out: Path, host: str,
                     port: int | None, replan_steps: int | None, render_profile_name: str,
                     inference_timeout_s: float, connect_timeout_s: float,
                     benchmark_configs: dict[str, Path], ik_validation_profile: str = "legacy",
                     instruction_manifest=None, instruction_field='instruction', instruction_version=None,
                     instruction_manifest_sha256=None, opaque_episode_id: bool = False,
                     self_collision_precheck: bool = False,
                     policy_identity: dict | None = None, expected_policy_digest: str | None = None) -> dict[str, Any]:
    """One problem in this process; writes ``out/problems/<pid>/result.json`` (and trace.npz).

    ``self_collision_precheck`` selects the opt-in agent protocol (``agent_precheck``).
    """
    from long_horizon_vla.benchmark import evalworld, state_io

    protocol = evaluation_protocol(self_collision_precheck)
    started = time.monotonic()
    report_progress("start", force=True)
    problem_dir = Path(package_root) / "problems" / problem_id
    directory = Path(out) / "problems" / problem_id
    directory.mkdir(parents=True, exist_ok=True)
    problem = bconfig.read_json(problem_dir / "problem.json")
    result: dict[str, Any] = {
        "problem_id": problem_id, "track": problem["track"], "split": problem.get("split"),
        "case_labels": list((problem.get("case_labels") or {}).get("labels") or []),
        "time_limit_s": time_limit_s(problem["track"]),
        "opaque_episode_id": opaque_episode_id,
        "packaged_time_limit_s": problem.get("time_limit_s"),
        "evaluation_protocol": protocol, "validation": VALIDATION_STATUS, "environment": bconfig.runtime_versions(),
        "status": "no_verdict", "pass": False, "task_success": False}
    from long_horizon_vla.benchmark.instructions import InstructionSource
    instruction_source = InstructionSource(instruction_manifest, field=instruction_field,
        version=instruction_version, expected_sha256=instruction_manifest_sha256)
    result["policy_identity"] = policy_identity or {}
    selected_instruction = instruction_source.resolve(package_root, problem_id)
    cached = check_resume_protocol(
        out, [problem_id], instructions={problem_id: selected_instruction},
        policy_identity=result["policy_identity"], package_root=package_root,
        opaque_episode_id=opaque_episode_id, protocol=protocol, replan_steps=replan_steps,
        render_profile=render_profile_name, ik_validation_profile=ik_validation_profile)
    if problem_id in cached:
        return cached[problem_id]
    result.update(selected_instruction)
    source = client = None
    try:
        from long_horizon_vla.agent.policy import WebsocketPolicyClient

        try:
            client = WebsocketPolicyClient(host, port, connect_timeout_s=connect_timeout_s,
                                           inference_timeout_s=inference_timeout_s)
        except Exception as exc:
            raise PolicyError(f"cannot connect: {type(exc).__name__}: {exc}") from exc
        metadata = client.metadata
        result["policy_metadata_sha256"] = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, default=str).encode()).hexdigest()
        if expected_policy_digest is not None and result["policy_metadata_sha256"] != expected_policy_digest:
            raise PolicyError("Server metadata differs from saved episodes. Use a new --out directory.")
        steps_per_chunk = (replan_steps if replan_steps is not None
                           else metadata.get("recommended_replan_steps", 5))
        from nav2manip_score.instructions import is_paper_version
        paper = is_paper_version(instruction_source.identity["version"])
        check_metadata(metadata, steps_per_chunk, paper=paper)
        control_dt = resolve_control_dt(metadata)
        if paper and control_dt != 0.05:
            raise PolicyError("Fine and Coarse scoring requires 20 Hz (control_dt=0.05)")
        bench = _benchmark_config(problem_dir, problem["track"], benchmark_configs)
        max_steps = step_budget(problem["track"], control_dt)
        dataset_root = (problem_dir / problem["dataset"]["root"]).resolve()
        binding = evalworld.bind(dataset_root, bundle=Path(bundle),
                                 runtime=directory / "runtime" / uuid.uuid4().hex[:12],
                                 scene=problem["scene"]["registry_key"], split=problem.get("split"))
        if "runtime_urdf_sha256" in metadata or "runtime_urdf_path" in metadata:
            from long_horizon_vla.utils.momanip_eval_assets import validate_policy_assets
            try:
                validate_policy_assets(metadata, binding)
            except ValueError as exc:
                raise PolicyError(str(exc)) from exc
        from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import (
            _RENDER_PROFILES, _formal_render_config, _history_sampling_owner,
            _replay_training_render_warmup, _sensor_paths, _validate_dataset_camera_contract,
        )
        from long_horizon_vla.utils import momanip_chassis_cylinder as cylinder

        profile = _RENDER_PROFILES[render_profile_name]
        world = evalworld.build(binding, dataset_root, seed=problem["seed"], max_steps=max_steps,
                                control_dt=control_dt, render_config=_formal_render_config(profile),
                                fail_on_self_collision=False)
        report_progress("world_built", force=True)
        if ik_validation_profile != "legacy":
            # Diagnostic only: the formal evaluator's manifest passes legacy (run_momanip_model_eval.py).
            from long_horizon_vla.agent.momanip_delta_eef import MomanipDeltaEefController
            world.controller.config = dataclasses.replace(world.controller.config,
                                                          ik_validation_profile=ik_validation_profile,
                                                          ik_position_tolerance=0.02)
            assert isinstance(world.controller, MomanipDeltaEefController)
        observation, info, _ = evalworld.restore(world, seed=problem["seed"])
        report_progress("restored", force=True)
        world.env.render_dt = None  # the renderer exists now; frames are synchronized explicitly
        result["initial"] = _initial_matches(world, problem_dir, problem)
        if not result["initial"]["ok"]:
            result["failure_reason"] = "initial_state_mismatch"
            raise RuntimeError("the restored initial state differs from the packaged one")
        result["camera_contract_audit"] = _validate_dataset_camera_contract(
            [world.episode], world.env, metadata["image_keys"])
        from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state
        target_state = find_rigid_body_state(observation["snapshot"], problem["target"]["prim_path"])
        if target_state is None:
            raise ValueError("Missing initial target state for navigation metric")
        auxiliary = AuxiliaryMetrics(target_state.position)
        auxiliary.observe(0, info)
        _replay_training_render_warmup(world.env, observation, None, source_start_frame=None, profile=profile)
        packaged_instruction = str(world.task.task_info.get("language_instruction") or "").strip()
        if packaged_instruction != str(problem["target"]["language_instruction"]).strip() or not packaged_instruction:
            raise ValueError("Runtime instruction differs from the packaged problem")
        instruction = selected_instruction['instruction']
        rules = cylinder.closed_loop_rules(evalworld.cylinder_rules(bench), control_dt)
        from long_horizon_vla.runtime.pick_success import MAX_GRASP_ROTATION_RAD
        task_config = world.task.config
        result["protocol"] = {
            "evaluation_protocol": protocol,
            "time_limit_source": "fixed_track", "time_limit_s": result["time_limit_s"],
            "grasp_contact": GRASP_CONTACT,
            "max_grasp_translation_m": task_config.closed_loop_grasp_relative_pos_tolerance,
            "max_grasp_rotation_rad": MAX_GRASP_ROTATION_RAD,
            "distractor_lift_reference": DISTRACTOR_LIFT_REFERENCE,
            "distractor_lift_m": task_config.clutter_lift_tolerance,
            "control_dt": control_dt, "physics_steps_per_action": int(round(control_dt / PHYSICS_DT)),
            "judgement_hz": 1.0 / control_dt, "max_steps": max_steps, "replan_steps": steps_per_chunk,
            "render_profile": render_profile_name, "ik_validation_profile": ik_validation_profile,
            "history_sampling_owner": _history_sampling_owner(metadata),
            "self_collision_policy": "record_violation_continue",
            "fail_on_self_collision": False, "monitor_self_collision": True,
            "jax_platforms": __import__("os").environ.get("JAX_PLATFORMS"),
            "step_counted_thresholds": {k: getattr(task_config, k, None) for k in STEP_COUNTED},
            "step_counted_note": "values unchanged from the old evaluator; at 20 Hz they span twice the "
                                 "certificate's 40 Hz time",
            "cylinder_rules": dataclasses.asdict(rules)}
        if self_collision_precheck:
            result["protocol"]["self_collision_precheck"] = {
                "enabled": True, "check": "measured_to_command_joint_path_robot_self_geometry",
                "on_reject": "hold_measured_pose_previous_gripper_command_and_replan_with_feedback",
                "cylinder_phase": "commands under the motion thresholds are not checked (the arm is held)",
                "runtime_self_collision_monitor": "unchanged",
                "policy_feedback": "sent as request key action_feedback; whether the policy server "
                                   "reads it is not checked"}
        # Keep one identifier across all replans, history updates and the end message.
        session_id = uuid.uuid4().hex if opaque_episode_id else problem_id
        result["policy_episode_id"] = session_id
        source = PolicySource(world, client, metadata, observation=observation, info=info,
                              instruction=instruction, episode_id=session_id, max_steps=max_steps,
                              replan_steps=steps_per_chunk, render_profile=profile,
                              sensor_paths=_sensor_paths(world.env, [str(k) for k in metadata["image_keys"]]),
                              inference_timeout_s=inference_timeout_s, control_dt=control_dt,
                              self_collision_precheck=self_collision_precheck)
        source.diagnostic_dir = directory / "first_observation"
        if os.environ.get("MOMANIP_POLICY_DIAGNOSTICS") == "1":
            from long_horizon_vla.benchmark.policy_diagnostics import PolicyDiagnostics

            source.diagnostics = PolicyDiagnostics()
        execution = evalworld.execute(world, source, violation_thresholds=bench["violations"],
                                      cylinder_rules=rules, on_step=auxiliary.observe)
        report_progress("finishing", len(execution.trace_qpos), force=True)
        source.finish_history()
        verdict = policy_verdict(execution, world.env.self_collision_checker.summary())
        result["trace_sha256"] = state_io.save_trace(directory / "trace.npz", qpos=execution.trace_qpos,
                                                     qvel=execution.trace_qvel, time=execution.trace_time)
        result.update(status="completed", **verdict,
                      **auxiliary.result(execution.final_info or {}),
                      **execution_timing(execution, max_steps, control_dt),
                      steps=execution.steps,
                      cylinder=execution.cylinder,
                      benchmark_metrics=benchmark_metrics(
                          execution, world.env.self_collision_checker.summary(), control_dt,
                          path_length_m=auxiliary.path_length_m,
                          reference_path_m=reference_length(problem_dir, problem)),
                      final_info={k: v for k, v in (execution.final_info or {}).items()
                                  if isinstance(v, (bool, int, float, str, list)) and k != "env"})
    except PolicyError as exc:
        result.update(status="policy_error", failure_reason="policy_error", error=str(exc))
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
    finally:
        if source is not None:
            source.close()
            if source.diagnostics is not None:
                result["policy_diagnostics"] = source.diagnostics.save(directory, source.prefix)
            result["state_audit"] = source.state_audit.summary() if source.state_audit else None
            result["initial_state_audit"] = source.initial_state_audit
            result["camera_runtime_audit"] = source.camera_audit
            result["policy_stats"] = {
                "inferences": source.stats["inferences"], "ik_failures": source.stats["ik_failures"],
                "steps": source.stats["steps"],
                "inference_s_median": float(np.median(source.stats["inference_s"])) if source.stats["inference_s"] else None,
                "render_s_median": float(np.median(source.stats["render_s"])) if source.stats["render_s"] else None,
                "first_command_deviation": source.stats.get("first_command_deviation"),
                "first_command_metadata": source.stats.get("first_command_metadata"),
                **{key: source.stats.get(key) for key in INITIAL_GRIPPER_DIAGNOSTICS},
                "history_updates": source.stats["history_updates"],
                "history_cleanup": source.stats["history_cleanup"]}
            if source.self_collision_precheck:
                result["policy_stats"].update({key: source.stats[key] for key in (
                    "self_collision_precheck_checked_commands", "self_collision_precheck_rejections",
                    "self_collision_precheck_skipped_in_cylinder", "self_collision_precheck_events")})
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    result["wall_s"] = time.monotonic() - started
    # Written before the process exits: the Kit exit crash (plan §9) cannot lose the verdict.
    bconfig.write_json(directory / "result.json", result)
    print(json.dumps({k: result.get(k) for k in ("problem_id", "status", "pass", "task_success",
                                                 "failure_reason", "steps", "wall_s")}), flush=True)
    return result


def summarize(out: Path, problem_ids: list[str], *, self_collision_precheck: bool = False) -> dict[str, Any]:
    """Denominator: every selected problem. A problem without result.json is no_verdict.

    Results of the opt-in agent protocol summarize only with ``self_collision_precheck``.
    """
    protocol = evaluation_protocol(self_collision_precheck)
    cached = check_resume_protocol(out, problem_ids, protocol=protocol)
    instruction_sources = {}
    for row in cached.values():
        if row["status"] == "completed":
            source = row.get("instruction_source", {"source": "package", "version": "sealed_problem_v1"})
            instruction_sources[json.dumps(source, sort_keys=True)] = source
    if len(instruction_sources) > 1:
        raise ValueError("Cannot summarize mixed instruction versions/sources")
    rows = [cached.get(pid, {"problem_id": pid, "status": "no_verdict", "pass": False,
                             "task_success": False, "error": "no result.json"}) for pid in problem_ids]

    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        durations = [r["duration_s"] for r in items if r.get("status") == "completed"]
        return {"problems": n,
                **auxiliary_summary(items),
                **metrics_summary(items),
                "pass_rate": sum(bool(r.get("pass")) for r in items) / n if n else None,
                "task_success_rate": sum(bool(r.get("task_success")) for r in items) / n if n else None,
                "violation_rate": sum(bool((r.get("violations") or {}).get("violated")) for r in items) / n if n else None,
                "status": dict(collections.Counter(r.get("status") for r in items)),
                "failure_reasons": dict(collections.Counter(str(r.get("failure_reason")) for r in items
                                                            if not r.get("pass"))),
                "outcome_reasons": dict(collections.Counter(outcome_reason(r) for r in items)),
                "duration_s_median": float(np.median(durations)) if durations else None}

    cells: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        for case in r.get("case_labels") or ["base"]:
            cells[f"{case}/{r.get('track')}/{r.get('split')}"].append(r)
    summary = {"validation": VALIDATION_STATUS, "evaluation_protocol": protocol,
               "policy_identity": next((row.get("policy_identity", {}) for row in cached.values()), {}),
               "instruction_source": next(iter(instruction_sources.values()), None),
               "time_limits_s": dict(TIME_LIMITS_S),
               "complete": bool(rows) and all(r.get("status") == "completed" for r in rows),
               "policy_errors": [r["problem_id"] for r in rows if r.get("status") == "policy_error"],
               "overall": block(rows), "by_track": {t: block([r for r in rows if r.get("track") == t])
                                                    for t in sorted({str(r.get("track")) for r in rows})},
               "by_cell": {k: block(v) for k, v in sorted(cells.items())},
               "no_verdict": [r["problem_id"] for r in rows if r.get("status") == "no_verdict"]}
    title = "# Closed-loop evaluation summary"
    if self_collision_precheck:
        steps = next((r["protocol"]["replan_steps"] for r in rows if r.get("status") == "completed"), None)
        summary.update(self_collision_precheck=True, replan_steps=steps)
        title += (f" (agent protocol: self-collision precheck ON, replan_steps={summary['replan_steps']};"
                  " not comparable with the default protocol)")
    bconfig.write_json(Path(out) / "summary.json", summary)
    lines = [title, "", f"**{VALIDATION_STATUS}**", "",
             f"Evaluation protocol `{protocol}`", "",
             f"complete: {summary['complete']}", "",
             "| cell | n | SR (pass) | CR (task_success) | SPL (paper) | violations | navigation_3m | final_grasp | collision_any "
             "| self_collision | cylinder_movable | cylinder_switch_overlap | pushed_object | scene_contact | scene_contact>thr "
             "| success_time_s median | success_steps median | nav_held_ratio mean | metrics_missing |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, b in [("overall", summary["overall"]), *summary["by_track"].items(), *summary["by_cell"].items()]:
        fmt = (lambda v: "-" if v is None else f"{v:.3f}")
        kinds = b["collision_kinds"]
        lines.append(f"| {name} | {b['problems']} | {fmt(b['pass_rate'])} | {fmt(b['task_success_rate'])} "
                     f"| {fmt(b['paper_spl'])} | {fmt(b['violation_rate'])} | {fmt(b['navigation_entered_target_3m_rate'])} "
                     f"| {fmt(b['final_grasp_retention_rate'])} | {fmt(b['collision_any_rate'])} "
                     f"| {fmt(kinds['self_collision']['rate'])} | {fmt(kinds['cylinder_movable_overlap']['rate'])} "
                     f"| {fmt(kinds['cylinder_switch_overlap']['rate'])} "
                     f"| {fmt(kinds['pushed_object']['rate'])} | {fmt(kinds['scene_contact']['rate'])} "
                     f"| {fmt(kinds['scene_contact_over_threshold']['rate'])} "
                     f"| {fmt(b['completion_time_s_task_success']['median'])} "
                     f"| {fmt(b['completion_steps_task_success']['median'])} "
                     f"| {fmt(b['navigation_held_ratio_mean'])} | {b['metrics_missing']} |")
    # Not a metric: why problems did not pass.
    lines += ["", "## Outcome reasons (report, not a metric)", "", "| cell | reason | problems |", "|---|---|---|"]
    for name, b in [("overall", summary["overall"]), *summary["by_track"].items()]:
        for reason, count in sorted(b["outcome_reasons"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| {name} | {reason} | {count} |")
    (Path(out) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
