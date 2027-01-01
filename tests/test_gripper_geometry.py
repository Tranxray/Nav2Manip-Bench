import numpy as np

from long_horizon_vla.runtime.gripper import (
    desc_gripper_angle_to_width,
    desc_gripper_width_to_angle_depth,
)


def test_g1_linkage():
    # Independent rotation of the CAD vector about the knuckle axis.
    angles = np.array([0., 0.25, 1., 1.703])
    x = 0.014338 * np.cos(angles) + 0.04265 * np.sin(angles)
    z = 0.04265 * np.cos(angles) - 0.014338 * np.sin(angles)
    widths = 2 * (0.026 + z - 0.0085)
    np.testing.assert_allclose(desc_gripper_angle_to_width(angles), widths, atol=1e-15)
    actual, depth = desc_gripper_width_to_angle_depth(widths)
    np.testing.assert_allclose(actual, angles, atol=1e-14)
    np.testing.assert_allclose(depth, 0.079 + x + 0.063 - 0.13996)


def test_g1_stops():
    assert np.isclose(desc_gripper_width_to_angle_depth(-1)[0], 1.703)
    assert np.isclose(desc_gripper_angle_to_width(desc_gripper_width_to_angle_depth(1)[0]), .1249)
