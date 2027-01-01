"""G1 DESC linkage geometry in metres and radians."""
import numpy as np

# From the G1 finger frame. The driven link has a 14.338 mm forward
# offset and 42.65 mm lateral offset at zero joint angle.
_RADIUS = np.linalg.norm([0.014338, 0.0, 0.04265])
_REST = np.arctan2(0.014338, 0.04265)


def desc_gripper_angle_to_width(angle):
    """Measured separation can be negative when the fingers overtravel."""
    lateral = np.cos(_REST + np.asarray(angle, dtype=float)) * _RADIUS
    return 2.0 * (0.026 + lateral - 0.0085)


def desc_gripper_width_to_angle_depth(width):
    """Return the drive angle and finger extension beyond the nominal TCP."""
    stop = desc_gripper_angle_to_width(1.703)
    half_gap = np.clip(np.asarray(width, dtype=float), stop, 0.1249) / 2
    projection = (half_gap - 0.026 + 0.0085) / _RADIUS
    drive = np.arccos(np.clip(projection, -1.0, 1.0)) - _REST
    forward = np.sin(_REST + drive) * _RADIUS
    return drive, (0.079 + forward + 0.063) - 0.13996
