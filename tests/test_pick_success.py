"""Closed-loop pick verdicts at control boundaries, using synthetic poses."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.runtime.commands import AgentCommand
from long_horizon_vla.runtime.pick_geometry import ObjectPose, PickSample
from long_horizon_vla.runtime.pick_success import PickJudge, frozen_distractors


@pytest.fixture
def judge():
    return PickJudge({
        "target_prim_path": "/cup", "target_placement_mode": "floor", "target_support_z": 0.0,
        "objects": [
            {"prim_path": "/cup", "is_target": True, "initial_position": [0, 0, 0.03]},
            {"prim_path": "/box", "is_target": False, "initial_position": [1, 0, 0.19]},
        ],
    }, NS(rigid_body_state_index=NS(prim_paths=["/box"], positions=[[1, 0, 0.25]])))


def step(judge, *, x=0.0, bottom=0.35, eef_shift=0.0, width=0.0, bilateral=False, contact=True,
         other_z=0.25, idle=False, sides=True, angle=0.):
    """Move the cup by x relative to the TCP and move the TCP relative to its rest pose."""
    q = np.array([0., 0., 0., 1.])
    tcp = np.array([0., 0., bottom + 0.03])
    eef = np.array([0.37299433832135653 + eef_shift, -0.1991243067893256, 0.379744357901305])
    cup = tcp + [x, 0., 0.]
    objects = {"/cup": ObjectPose(cup, q, cup, bottom)}
    if other_z is not None:
        box = np.array([1., 0., other_z])
        objects["/box"] = ObjectPose(box, q, box, other_z - 0.25)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    sample = PickSample(
        tcp_pos=tcp, tcp_quat_xyzw=q, base_pos=tcp - eef, base_quat_xyzw=q,
        eef_base_pos=eef, target_pos=cup, target_quat_xyzw=q, target_center=cup,
        target_bottom_z=bottom, obj_to_tcp=abs(x), relative_pose=(cup - tcp, rotation),
        objects=objects, bilateral_finger_target_contact=bilateral,
        right_gripper_target_contact=contact,
        bilateral_gripper_target_contact=contact and sides,
    )
    if idle:
        return judge.step(sample, None)
    action = AgentCommand(metadata={"phase": "policy_rollout"})
    if width is not None:
        action.command["gripper_widths"] = {"right_gripper": width}
    return judge.step(sample, action)


def test_acquisition_reuses_all_five_rest_frames(judge):
    for i in range(5):
        info = step(judge, bottom=0.08, x=0.16, width=0.06, eef_shift=-0.099)
        assert bool(info["grasped"]) == (i == 4)
        assert info["lift_success_steps"] == (5 if i == 4 else 0)
        assert bool(info["success"]) == judge.done == (i == 4)
    with pytest.raises(RuntimeError):
        step(judge)


def test_only_consecutive_rest_tail_counts_and_late_departure_resets_it(judge):
    for shift in (0, 0, -0.101, 0, 0):
        info = step(judge, eef_shift=shift)
    assert info["grasped"] and info["lift_success_steps"] == 2
    assert step(judge, eef_shift=-0.101)["lift_success_steps"] == 0
    for n in range(1, 6):
        info = step(judge)
        assert info["lift_success_steps"] == n
        assert judge.done == (n == 5)


@pytest.mark.parametrize("width", [0.0601, None, float("nan")])
def test_open_or_invalid_command_releases_immediately_and_clears_window(judge, width):
    for _ in range(5):
        info = step(judge, eef_shift=0.2)
    assert info["grasped"]
    assert not step(judge, width=width)["grasped"]
    for _ in range(4):
        assert not step(judge)["grasped"]
    assert step(judge)["success"]


def test_lift_uses_bottom_and_remembers_prior_lift(judge):
    for _ in range(6):
        assert not step(judge, bottom=0.079)["grasped"]
    step(judge, bottom=0.08)
    for _ in range(4):
        info = step(judge, bottom=0.05)
    assert info["success"]


def test_acquisition_checks_whole_window_and_tcp_distance(judge):
    for _ in range(5):
        assert not step(judge, x=0.161)["grasped"]
    # Every adjacent pair is close enough, but the endpoints are 24 mm apart.
    for i in range(5):
        assert not step(judge, x=i * 0.006)["grasped"]
    assert step(judge, x=0.024)["success"]


def test_two_bad_frames_are_tolerated_and_recovery_resets_release_count(judge):
    for _ in range(5):
        step(judge, eef_shift=0.2)
    for x in (0.041, 0.041, 0.04, 0.041, 0.041):
        assert step(judge, x=x, eef_shift=0.2)["grasped"]
    assert not step(judge, x=0.041, eef_shift=0.2)["grasped"]


@pytest.mark.parametrize("bilateral,spread,held", [(True, 0.001, True), (False, 0.001, False),
                                                   (True, 0.003, False)])
def test_only_bilateral_tight_window_refreshes_reference(judge, bilateral, spread, held):
    for _ in range(5):
        step(judge, eef_shift=0.2)
    for x in (0.03, 0.03, 0.03, 0.03, 0.03 + spread):
        assert step(judge, x=x, eef_shift=0.2, bilateral=bilateral)["grasped"]
    # 60 mm from the original grasp, but only 30 mm from a refreshed reference.
    for _ in range(3):
        info = step(judge, x=0.06, eef_shift=0.2)
    assert bool(info["grasped"]) == held


def test_wrong_object_lift_overrides_success_on_same_step(judge):
    for _ in range(4):
        step(judge, other_z=0.31)
    info = step(judge, other_z=0.311)
    assert info["lift_success_steps"] == 5
    assert judge.done and not info["success"]
    assert info["failure_reason"] == "wrong_object_lifted"


def test_missing_distractor_is_a_terminal_failure(judge):
    info = step(judge, other_z=None)
    assert judge.done and not info["success"]
    assert info["failure_reason"] == "distractor_state_missing"


def test_post_lift_drop_requires_loss_of_hold(judge):
    for _ in range(31):
        info = step(judge, bottom=0.0)
    assert info["target_ready"]
    for _ in range(5):
        step(judge, eef_shift=0.2)
    assert step(judge, bottom=-0.041, eef_shift=0.2)["grasped"]
    info = step(judge, bottom=-0.041, width=0.125)
    assert judge.done and info["failure_reason"] == "object_dropped_after_lift"


def test_idle_before_first_command_does_not_count_as_lift_or_exhaustion(judge):
    for _ in range(40):
        info = step(judge, idle=True)
        assert not info["lifted_once"] and not judge.done
    step(judge, bottom=0.0)
    for _ in range(7):
        step(judge, bottom=0.0, idle=True)
        assert not judge.done
    info = step(judge, bottom=0.0, idle=True)
    assert judge.done and info["failure_reason"] == "plan_exhausted:no_grasp_after_plan"


@pytest.mark.parametrize("bottom", [0.0, 0.35])
def test_nearby_target_without_hand_contact_cannot_be_acquired(judge, bottom):
    # Previously lifted, now on the floor or on a higher shelf near the TCP.
    step(judge, bottom=0.35, x=0.12, contact=False)
    for _ in range(6):
        info = step(judge, bottom=bottom, x=0.12, contact=False)
        assert info["lifted_once"] and info["closed_loop_grasp_near_tcp"]
        assert not info["grasped"] and not info["success"]


def test_acquisition_window_restarts_after_missing_contact(judge):
    for _ in range(4):
        step(judge)
    assert not step(judge, contact=False)["grasped"]
    for i in range(5):
        assert step(judge)["success"] == (i == 4)


@pytest.mark.parametrize("bad_frame", [{"contact": False}, {"x": 0.25}, {"x": 0.041}])
def test_release_grace_cannot_finish_hold_and_recovery_needs_five_steps(judge, bad_frame):
    for _ in range(5):
        step(judge, eef_shift=0.2)
    for _ in range(4):
        step(judge)
    for i in (1, 2):
        info = step(judge, **bad_frame)
        assert info["grasped"] and info["closed_loop_grasp_release_steps"] == i
        assert not info["final_grasp_stable"] and not info["success"]
        assert info["lift_success_steps"] == 0
    for i in range(5):
        assert step(judge)["success"] == (i == 4)


def test_dropped_target_on_platform_does_not_follow_hand_home(judge):
    for _ in range(5):
        step(judge, x=0.1, eef_shift=0.2, bilateral=True)
    for i in range(5):
        info = step(judge, x=0.1, bottom=0.0, contact=False)
        assert info["grasped"] == (i < 2)
        assert info["lift_success_steps"] == 0 and not info["success"]


def test_one_sided_target_contact_never_acquires_or_finishes(judge):
    for _ in range(10):
        assert not step(judge, sides=False)["grasped"]
    for _ in range(5):
        step(judge, eef_shift=0.2)
    for _ in range(4):
        step(judge)
    info = step(judge, sides=False)
    assert info["grasped"] and not info["final_grasp_stable"] and info["lift_success_steps"] == 0
    for i in range(5):
        assert step(judge)["success"] == (i == 4)


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("field,amount", [("x", .039), ("angle", 9.), ("angle", 90.)])
def test_full_pose_window_is_required_at_acquisition_and_rest(judge, initial, field, amount):
    if initial:
        for _ in range(5):
            step(judge, eef_shift=0.2)
    for i in range(9):
        info = step(judge, **{field: amount * (-1)**i})
        assert not info["success"] and info["lift_success_steps"] < 5
        if not initial:
            assert not info["grasped"]
    for i in range(4):
        assert step(judge, **{field: amount})["success"] == (i == 3)


@pytest.mark.parametrize("x,angle,success", [(.02, 15, True), (.020001, 0, False), (0, 15.001, False)])
def test_spread_limits_include_boundary_values(judge, x, angle, success):
    for _ in range(4):
        step(judge)
    assert step(judge, x=x, angle=angle)["success"] is success


def test_frozen_distractors_use_snapshot_copy_and_fail_on_invalid_reference():
    objects = [dict(prim_path="/box", is_target=False, initial_position=[0, 0, 1])]
    pos = [0., 0., 0.3]
    snapshot = NS(rigid_body_states=[NS(prim_path="/box", position=pos)])
    frozen = frozen_distractors(objects, snapshot)
    pos[2] = np.nan
    assert frozen["/box"][2] == 0.3
    with pytest.raises(ValueError, match="frozen distractor"):
        frozen_distractors(objects, snapshot)
    with pytest.raises(ValueError, match="frozen distractor"):
        frozen_distractors(objects, NS(rigid_body_states=[]))
