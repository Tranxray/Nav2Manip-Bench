"""Live simulator checks kept separate from the standalone replay tests."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROBOT = "/robot"
TARGET = "/can"


def test_task_contact_mask_keeps_palm_and_fingertip_evidence_separate():
    from long_horizon_vla.runtime.pick_geometry import BOTH_TIPS, RIGHT_TIP
    from long_horizon_vla.task.momanip.base_pick_task import _target_gripper_mask

    pairs = [
        NS(body1_name=TARGET, body2_name=ROBOT + "/right_gripper_base_link"),
        NS(body1_name=ROBOT + "/right_gripper_r_finger_link", body2_name=TARGET),
        NS(body1_name=TARGET, body2_name=ROBOT + "/right_gripper_l_finger_link"),
    ]
    assert _target_gripper_mask([], None) == 0
    palm = _target_gripper_mask(pairs[:1], None)
    assert palm and not palm & BOTH_TIPS
    assert _target_gripper_mask(pairs[:2], None) & BOTH_TIPS == RIGHT_TIP
    assert _target_gripper_mask(pairs, None) & BOTH_TIPS == BOTH_TIPS


def test_opposing_knuckles_count_without_fingertips_in_live_contacts():
    from long_horizon_vla.runtime.pick_geometry import BOTH_TIPS, bilateral_contact
    from long_horizon_vla.task.momanip.base_pick_task import _target_gripper_mask

    links = ["base", "l_knuckle", "l_inner_knuckle", "r_inner_knuckle"]
    pairs = [NS(body1_name=TARGET, body2_name=f"{ROBOT}/right_gripper_{link}_link") for link in links]
    assert not bilateral_contact(_target_gripper_mask(pairs[:3], None))
    mask = _target_gripper_mask(pairs, None)
    assert bilateral_contact(mask) and not mask & BOTH_TIPS


@pytest.mark.parametrize("amount,expected", [(.05, None), (.06, None), (.060001, "wrong_object_lifted")])
@pytest.mark.parametrize("placement_z", [.21, .34])
def test_live_distractor_lift_uses_frozen_height(placement_z, amount, expected):
    from long_horizon_vla.runtime.pick_success import DISTRACTOR_LIFT_M, frozen_distractors
    from long_horizon_vla.task.momanip.momanip_pick_v0_6_task import MomanipPickV0_6Task

    obj = dict(prim_path="/box", initial_position=[1., 0., placement_z], is_target=False)
    body = NS(prim_path="/box", position=np.array([1., 0., .25]))
    snapshot = NS(rigid_body_states=[body])
    config = NS(clutter_lift_tolerance=DISTRACTOR_LIFT_M, clutter_displacement_tolerance=.08)
    task = NS(config=config, task_info={}, _clutter_settled_reference=frozen_distractors([obj], snapshot),
              _clutter_object_placements=[NS(spec=body)])
    body.position[2] += amount
    reason, path = MomanipPickV0_6Task._clutter_motion_failure(task, snapshot)
    assert reason == expected
    assert path == (None if expected is None else "/box")
