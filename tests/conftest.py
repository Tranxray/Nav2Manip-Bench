"""Run the tests against this tree, installed or not."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def v5_rules():
    return dict(grasp_contact="both_sides_finger_or_knuckle",
                max_grasp_translation_m=0.02, max_grasp_rotation_rad=0.2617993877991494,
                distractor_lift_reference="frozen_initial_state", distractor_lift_m=0.06,
                monitor_self_collision=True, fail_on_self_collision=False,
                self_collision_policy="record_violation_continue",
                step_counted_thresholds=dict(lift_success_hold_steps=5,
                                             closed_loop_grasp_stability_window_steps=5,
                                             closed_loop_grasp_release_hold_steps=3))


@pytest.fixture
def example(v5_rules):
    """Build a completed episode, with an optional violation."""
    from nav2manip_score import protocol, records

    def _example(passed):
        kinds = dict.fromkeys(records.VIOLATION_KINDS, False)
        kinds["self_collision"] = not passed
        return {"status": "completed", "problem_id": "p", "split": "seen", "track": "long",
                "camera_contract_audit": {
                    "status": "passed",
                    "policy_camera_names": [k.removeprefix("observation.rgbs.") for k in protocol.PAPER_CAMERAS]},
                "initial": {"ok": True}, "final_grasped": True,
                "cylinder": {"steps": 0, "switched_at": 0}, "navigation_entered_target_3m_distance_m": 1.5,
                "navigation_entered_target_3m": True, "navigation_entered_target_3m_step": 0,
                "navigation_minimum_target_distance_m": 1.5,
                "policy_metadata_sha256": "b" * 64,
                "final_info": dict(success=True, grasped=True, final_grasp_stable=True,
                                   right_gripper_target_contact=True, lifted_once=True, eef_at_rest=True,
                                   bilateral_gripper_target_contact=True, bilateral_finger_target_contact=False,
                                   object_tcp_rel_pos_window_spread=0.01, object_tcp_rel_rot_window_spread_rad=0.1,
                                   closed_loop_grasp_release_steps=0, lift_success_steps=5),
                "protocol": dict(**copy.deepcopy(v5_rules),
                                 evaluation_protocol=protocol.EVALUATION_PROTOCOL, control_dt=0.05,
                                 physics_steps_per_action=100, render_profile="v125_exact",
                                 ik_validation_profile="legacy", max_steps=2400, replan_steps=5),
                "evaluation_protocol": protocol.EVALUATION_PROTOCOL, "instruction": "Pick up the cup",
                "instruction_sha256": "digest", "time_limit_s": 120, "pass": passed, "task_success": True,
                "violations": {"violated": not passed}, "steps": 42, "trace_sha256": "a" * 64,
                "benchmark_metrics": {"version": protocol.BENCHMARK_METRICS_VERSION,
                                      "spl": protocol.spl_metrics(True, 5, 4),
                                      "completion": {"task_success": True, "steps": 42, "time_s": 2.1},
                                      "collisions": {"any": not passed, "kinds": kinds, "pushed_object": {"count": 0}}}}
    return _example


@pytest.fixture
def write_result():
    import hashlib
    import json
    import numpy as np

    def save(path, row):
        path.parent.mkdir(parents=True, exist_ok=True)
        trace = path.with_name("trace.npz")
        row.setdefault("duration_s", row["steps"] * row["protocol"]["control_dt"])
        n = row["steps"] + 1
        np.savez_compressed(trace, time=np.arange(n) / 20, qpos=np.zeros((n, 3)), qvel=np.zeros((n, 3)))
        row["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        path.write_text(json.dumps(row))

    return save
