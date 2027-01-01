"""OpenPI state22 checks with array-backed model and data stand-ins."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.runtime.policy_state import PolicyState


@pytest.fixture
def robot():
    # Neither joint IDs nor their qpos addresses match the wire order.
    names = [f"leg_joint{i}" for i in range(1, 6)]
    names += ["head_joint1", "head_joint2"]
    for side in ("right", "left"):
        names.extend(f"{side}_arm_joint{i}" for i in range(1, 8))
        names.append(f"{side}_gripper_joint")
    ids = {"/robot/" + key: i for i, key in enumerate(names)}
    addresses = np.arange(7, 7 + len(ids))[::-1]
    model = NS(
        body=lambda name: NS(id={"/robot/omni_chassis_base_link": 1}[name]),
        joint=lambda name: NS(id=ids[name]),
        jnt_qposadr=addresses,
    )
    data = NS(
        qpos=np.zeros(len(ids) + 7), time=0.0,
        xpos=np.zeros((2, 3)), xquat=np.array([[1., 0, 0, 0], [1., 0, 0, 0]]),
    )

    def set_joint(name, value):
        data.qpos[addresses[ids["/robot/" + name]]] = value

    return model, data, set_joint


def test_joint_order_and_measured_width(robot):
    model, data, set_joint = robot
    for i in range(1, 8):
        set_joint(f"left_arm_joint{i}", 0.1 * i)
        set_joint(f"right_arm_joint{i}", -0.1 * i)
    set_joint("head_joint1", -0.5)
    set_joint("head_joint2", 0.3)
    set_joint("left_gripper_joint", 1.611957343440639)
    set_joint("right_gripper_joint", 1.6119573235042721)
    before = data.qpos.copy()
    state = PolicyState(model, data, "/robot").sample()
    assert state.dtype == np.float32
    np.testing.assert_array_equal(state, np.array([
        0, 0, 0, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0028382451,
        -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, 0.0028382468, -0.5, 0.3,
    ], dtype=np.float32))
    np.testing.assert_array_equal(data.qpos, before)


def test_difference_uses_current_body_axes_and_elapsed_time(robot):
    model, data, _ = robot
    builder = PolicyState(model, data, "/robot")
    data.xpos[1, :2] = [2.0, 1.0]
    np.testing.assert_array_equal(builder.sample()[:3], [0, 0, 0])
    data.time = 0.05
    data.xpos[1, :2] += [0.1, 0.05]
    data.xquat[1] = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
    np.testing.assert_allclose(builder.sample()[:3], [1, -2, math.pi / 0.1], rtol=1e-6)
    data.time = 0.15
    data.xpos[1, 1] += 0.2
    np.testing.assert_allclose(builder.sample()[:3], [2, 0, 0], atol=1e-6)
    builder.reset()
    np.testing.assert_array_equal(builder.sample()[:3], [0, 0, 0])


def test_heading_wrap(robot):
    model, data, _ = robot
    builder = PolicyState(model, data, "/robot")
    for angle in (math.pi - 0.01, -math.pi + 0.01):
        data.time += 0.05
        data.xquat[1] = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
        state = builder.sample()
    assert state[2] == pytest.approx(0.4)


def test_torso_height_against_urdf_transform_chain(robot):
    model, data, set_joint = robot
    builder = PolicyState(model, data, "/robot")

    def rotation(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        result = np.eye(3)
        plane = [(axis + 1) % 3, (axis + 2) % 3]
        result[np.ix_(plane, plane)] = [[c, -s], [s, c]]
        return result

    def height(a, b, c):
        rx = lambda x: rotation(0, x)
        ry = lambda x: rotation(1, x)
        rz = lambda x: rotation(2, x)
        r1 = rz(math.pi) @ ry(-0.385) @ rx(math.pi / 2) @ rz(a)
        r2 = r1 @ rz(2.7566) @ rx(math.pi) @ rz(b)
        r3 = r2 @ rz(math.pi) @ rx(math.pi) @ rz(c)
        return 0.45 * r1[2, 0] + 0.39 * r2[2, 0] + 0.224 * r3[2, 1]

    for q in ([0.0157, 0.1276, 0.1119], [0.2539, 0.7947, 0.5408], [0.4, 1.1, 0.2]):
        for i, value in enumerate([*q, 0.11, 0.03], 1):
            set_joint(f"leg_joint{i}", value)
        assert builder.sample()[3] == pytest.approx(height(*q) - height(0, 0, 0), abs=2e-7)


def test_source_alignment_only_checks_initial_non_velocity_fields(robot):
    model, data, set_joint = robot
    expected = PolicyState(model, data, "/robot").sample()
    expected[:3] = 1.0
    expected[20] += 0.0001
    builder = PolicyState(model, data, "/robot", source_joint22=expected)
    first = builder.sample()
    np.testing.assert_array_equal(first[:3], [0, 0, 0])
    assert first[20] == 0.0
    set_joint("head_joint1", 0.3)
    data.time += 0.05
    assert builder.sample()[20] == pytest.approx(0.3)
    builder.reset()
    with pytest.raises(RuntimeError, match="head_joint1"):
        builder.sample()
    with pytest.raises(ValueError, match="joint22"):
        PolicyState(model, data, "/robot", source_joint22=first[:-1])
