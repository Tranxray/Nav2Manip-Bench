"""Metric definitions shared by the evaluator and offline scorer."""
import math
from typing import Any

EVALUATION_PROTOCOL = "momanip_policy_eval_server_history_short60_long120_selfcollision_record_bilateral_grasp_v5"
BENCHMARK_METRICS_VERSION = "momanip_benchmark_metrics_v1"
TIME_LIMITS_S = {"short": 60.0, "long": 120.0}
CONTROL_HZ = 20
HOLD_STEPS = 5
LIFT_HEIGHT_M = 0.08
MAX_GRASP_TRANSLATION_M = 0.02
MAX_GRASP_ROTATION_RAD = math.radians(15)
GRASP_CONTACT = "both_sides_finger_or_knuckle"
DISTRACTOR_LIFT_REFERENCE = "frozen_initial_state"
DISTRACTOR_LIFT_M = 0.06
GRASP_STEPS = {
    "lift_success_hold_steps": HOLD_STEPS,
    "closed_loop_grasp_stability_window_steps": HOLD_STEPS,
    "closed_loop_grasp_release_hold_steps": 3,
}
REST_TOLERANCE_M = 0.10
PAPER_CAMERAS = (
    "observation.rgbs.camera_front_head_left_rgb",
    "observation.rgbs.camera_left_wrist",
    "observation.rgbs.camera_right_wrist",
)


def check_v5_rules(spec, pid):
    """Check the declared rules even for timeouts and other failed picks."""
    expected = {
        "grasp_contact": GRASP_CONTACT,
        "max_grasp_translation_m": MAX_GRASP_TRANSLATION_M,
        "max_grasp_rotation_rad": MAX_GRASP_ROTATION_RAD,
        "distractor_lift_reference": DISTRACTOR_LIFT_REFERENCE,
        "distractor_lift_m": DISTRACTOR_LIFT_M,
        "monitor_self_collision": True,
        "fail_on_self_collision": False,
        "self_collision_policy": "record_violation_continue",
    }
    for key, value in expected.items():
        actual = spec.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{pid}: mismatched protocol.{key}")
    steps = spec.get("step_counted_thresholds")
    if not isinstance(steps, dict):
        raise ValueError(f"{pid}: missing or invalid protocol.step_counted_thresholds")
    for key, count in GRASP_STEPS.items():
        if type(steps.get(key)) is not int or steps[key] != count:
            raise ValueError(f"{pid}: mismatched protocol.step_counted_thresholds.{key}")


def evaluation_success():
    """Public metadata for the reference policy, with counts in control steps."""
    return dict(mode="eef_stable_hold", lift_height_m=LIFT_HEIGHT_M, hold_steps=HOLD_STEPS,
                hold_seconds=HOLD_STEPS / CONTROL_HZ, eef_rest_tolerance_m=REST_TOLERANCE_M,
                require_arm_return="evaluation_protocol", require_right_gripper_contact=True)


def check_paper_cameras(keys):
    """Use the same three views at handshake, evaluation and offline scoring."""
    if (not isinstance(keys, (list, tuple)) or len(keys) != len(PAPER_CAMERAS)
            or not all(camera in keys for camera in PAPER_CAMERAS)):
        raise ValueError("The benchmark protocol requires exactly the left head and both wrist RGB cameras")


def policy_episode_id(record):
    """Recover the on-wire identifier, including older problem-keyed runs."""
    pid = record["problem_id"]
    opaque = record.get("opaque_episode_id", False)
    session = record.get("policy_episode_id", pid)
    if (type(opaque) is not bool or not isinstance(session, str) or not session
            or opaque != (session != pid)):
        raise ValueError(f"{pid}: inconsistent policy episode ID")
    return session


def evaluation_reference(problem: dict[str, Any]) -> float | None:
    """Public tasks disclose one SPL length. Legacy packages carry full paths."""
    cert = problem.get("certificate", {})
    if cert.get("certification_type") != "evaluation_only":
        return None
    length = cert.get("reference_path_m")
    if type(length) not in (int, float) or not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid evaluation reference_path_m")
    return float(length)


def spl_metrics(success: bool, path_length_m: float | None, reference_path_m: float | None) -> dict[str, Any]:
    """Success weighted by path length (Anderson et al. 2018) against the certificate's path:
    S * L_ref / max(L, L_ref). Uses task success, as the benchmark's own success."""
    value = None
    if path_length_m is not None and reference_path_m is not None and reference_path_m > 0:
        value = float(success) * reference_path_m / max(float(path_length_m), reference_path_m)
    return {"spl": value, "success": bool(success), "path_length_m": path_length_m,
            "reference_path_m": reference_path_m, "reference": "certificate_base_path"}


def _current_metrics(row: dict[str, Any]) -> dict[str, Any] | None:
    metrics = row.get("benchmark_metrics")
    return metrics if isinstance(metrics, dict) and metrics.get("version") == BENCHMARK_METRICS_VERSION else None


def paper_spl(row: dict[str, Any]) -> float | None:
    """Nav2Manip Table 10 weights path efficiency by violation-free success.

    The v1 result already weights efficiency by task completion. Keep the stored
    value and exclude completed episodes with violations from the numerator.
    """
    metrics = _current_metrics(row)
    if row.get("status") != "completed" or metrics is None:
        return None
    value = (metrics.get("spl") or {}).get("spl")
    if value is None:
        return None
    return value if row["pass"] else 0.0
