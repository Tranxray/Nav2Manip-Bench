"""Joint names of the Galbot robot; importing this needs no motion planner."""

from __future__ import annotations

from collections.abc import Sequence

from long_horizon_vla.common.momanip_galbot_assets import (
    get_momanip_galbot_asset_profile,
)

_ASSET_PROFILE = get_momanip_galbot_asset_profile()

# Robot joint names.
LEG_JOINTS: Sequence[str] = (
    "leg_joint1",
    "leg_joint2",
    "leg_joint3",
    "leg_joint4",
    "leg_joint5",
)
RIGHT_ARM_JOINTS: Sequence[str] = (
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
)
RIGHT_ARM_JOINT_LOWER_LIMITS: tuple[float, ...] = (
    -3.00432619,
    -1.608062789,
    -2.916972222,
    -1.869862177,
    -2.916972222,
    -0.735398163,
    -1.538202778,
)
RIGHT_ARM_JOINT_UPPER_LIMITS: tuple[float, ...] = (
    3.00432619,
    1.608062789,
    2.916972222,
    2.567993878,
    2.916972222,
    0.822664626,
    1.538202778,
)
LEFT_ARM_JOINTS: Sequence[str] = (
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
)
WHOLE_JOINTS: Sequence[str] = (
    *LEG_JOINTS,
    "head_joint1",
    "head_joint2",
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    _ASSET_PROFILE.right_gripper_joint,
    _ASSET_PROFILE.left_gripper_joint,
)
