"""Shared compact navigation/return posture, independent of grasp IK seeds."""

RIGHT_ARM_RESET_JOINTS = (
    -2.2037799358, 1.5988873243, 0.5197066665, 2.3490281105,
    -0.0191026274, 0.2057416970, -0.0391407534,
)
LEFT_ARM_RESET_JOINTS = tuple(-value for value in RIGHT_ARM_RESET_JOINTS)
COMPACT_ARM_JOINT_TARGETS = {
    **{f"right_arm_joint{i}": q for i, q in enumerate(RIGHT_ARM_RESET_JOINTS, 1)},
    **{f"left_arm_joint{i}": q for i, q in enumerate(LEFT_ARM_RESET_JOINTS, 1)},
}
