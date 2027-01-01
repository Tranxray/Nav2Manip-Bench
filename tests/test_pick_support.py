"""Support measurements at the control boundaries of a pick."""

from dataclasses import replace

import numpy as np
import pytest

from long_horizon_vla.runtime.pick_geometry import PickSample
from long_horizon_vla.runtime.pick_support import PickSupport


def platform(*, ready=False, **spec):
    return PickSupport({
        "target_placement_mode": "/table",
        "target_support_z": 0.5,
        "target_ready": ready,
        "active_platform": {
            "prim_path": "/table", "dimensions": [1.0, 0.6, 0.5],
            "geometry_center": [0.0, 0.0, 0.25], **spec,
        },
    })


def sample(x=0.0, y=0.0, bottom=0.5, table_z=0.0, angle=0.0):
    center = np.array([x, y, bottom + 0.05])
    q = np.array([0., 0., 0., 1.])
    origin = np.zeros(3)
    table_q = np.array([0., 0., np.sin(angle / 2), np.cos(angle / 2)])
    return PickSample(
        tcp_pos=origin, tcp_quat_xyzw=q, base_pos=origin, base_quat_xyzw=q,
        eef_base_pos=origin, target_pos=center, target_quat_xyzw=q,
        target_center=center, target_bottom_z=bottom, obj_to_tcp=1.0,
        relative_pose=(origin, np.eye(3)), objects={}, bilateral_finger_target_contact=False,
        platforms={"/table": (np.array([0., 0., table_z]), table_q)},
    )


def test_ready_freezes_previous_support_on_zero_based_step_30():
    support = platform()
    for i in range(30):
        z = support.update(sample(table_z=i / 1000))
        assert not support.ready
    assert z == pytest.approx(0.529)
    assert support.update(sample(table_z=0.2)) == z
    assert support.ready
    assert support.update(sample(bottom=1.0, table_z=0.3)) == z


@pytest.mark.parametrize("change", ["position", "rotation"])
def test_requires_full_stable_window(change):
    support = platform()
    still = sample()
    for _ in range(30):
        support.update(still)
    moved = sample(x=0.002) if change == "position" else replace(
        still, target_quat_xyzw=np.array([0., 0., np.sin(0.01), np.cos(0.01)]),
    )
    support.update(moved)
    for _ in range(9):
        support.update(still)
        assert not support.ready
    support.update(still)
    assert support.ready


def test_surface_height_and_rotated_support_rectangle():
    support = platform(surface_local_z=0.46, surface_z=0.8,
                       surface_local_center_xy=[0.2, 0.0],
                       surface_local_half_extents_xy=[0.1, 0.15])
    inside = sample(y=0.37, angle=np.pi / 2, table_z=0.02)
    for _ in range(31):
        assert support.update(inside) == pytest.approx(0.48)
    assert support.failure(inside, False) is None
    outside = sample(y=0.39, angle=np.pi / 2)
    support.update(outside)
    assert support.failure(outside, False) == "object_fell_off_platform"
    assert support.failure(outside, True) is None
    assert platform(surface_z=0.49).update(inside) == 0.49


def test_pre_ready_fall_and_post_lift_drop_are_distinct():
    support = platform()
    first = sample(x=2, bottom=0.30)
    support.update(first)
    assert support.failure(first, False) is None
    assert support.failure(sample(bottom=0.299), False) == "object_fell_off_platform"
    assert support.failure(sample(bottom=0.299), True) == "object_dropped_after_lift"
    support = platform(ready=True)
    support.update(sample())
    assert support.failure(sample(bottom=0.46), True) is None
    assert support.failure(sample(bottom=0.459), True) == "object_dropped_after_lift"


def test_collision_surface_correction_only_applies_on_support_before_lift():
    support = platform(ready=True)
    low = sample(bottom=0.44)
    assert support.update(low) == 0.5
    assert support.failure(low, False) is None
    assert support.update(low) == 0.44
    assert support.failure(sample(bottom=0.37), False) == "object_fell_off_platform"


def test_floor_has_no_platform_bounds_or_pre_ready_fall():
    support = PickSupport({"target_placement_mode": "floor", "target_support_z": 0.6})
    on_floor = replace(sample(x=20, bottom=0.0), platforms={})
    assert support.update(on_floor) == 0.0
    assert support.failure(sample(bottom=-0.4), False) is None
    for _ in range(30):
        support.update(on_floor)
    assert support.ready and support.failure(on_floor, False) is None
    assert support.failure(sample(bottom=-0.041), True) == "object_dropped_after_lift"
