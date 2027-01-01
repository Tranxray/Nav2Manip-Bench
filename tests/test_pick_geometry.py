"""Pick measurements from independent pose and contact buffers."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.runtime.pick_geometry import PickGeometry

ROBOT = "/robot"
TARGET = "/can"
OTHER = "/can_extra"
QUARTER_TURN = np.sqrt(0.5)


@pytest.fixture
def scene():
    bodies = [
        "world", ROBOT, ROBOT + "/omni_chassis_base_link",
        ROBOT + "/right_gripper_tcp_link", TARGET, TARGET + "/mesh", OTHER,
        ROBOT + "/right_gripper_l_finger_link", ROBOT + "/right_gripper_r_finger_link", "", "/table", "/shelf",
        ROBOT + "/right_gripper_l_inner_knuckle_link", ROBOT + "/right_gripper_base_link",
        ROBOT + "/left_gripper_l_finger_link",
    ]

    def body(key):
        index = bodies.index(key) if isinstance(key, str) else key
        return NS(id=index, name=bodies[index])

    model = NS(
        nbody=len(bodies), body=body,
        body_parentid=np.array([0, 0, 1, 2, 0, 4, 0, 3, 3, 7, 0, 0, 3, 3, 3]),
        geom_bodyid=np.array([4, 5, 6, 9, 8, 12, 13, 14, 3]),
        geom_aabb=np.zeros((9, 6)),
        geom_size=np.full((9, 3), 0.01),
    )
    data = NS(
        xpos=np.zeros((len(bodies), 3)),
        xquat=np.tile([1., 0., 0., 0.], (len(bodies), 1)),
        geom_xpos=np.zeros((9, 3)), geom_xmat=np.tile(np.eye(3).flatten(), (9, 1)),
        ncon=0, contact=[],
    )
    data.xpos[2] = [3, 1, 0.5]
    data.xquat[2] = [QUARTER_TURN, 0, 0, QUARTER_TURN]
    data.xpos[3] = [3, 2, 1]
    data.xpos[4] = [3, 2, 1.1]
    data.xpos[6] = [10, 1, 0]
    # Mesh centre is offset +0.04 m along Y in world coordinates.
    data.geom_xpos[:2] = data.xpos[4]
    data.geom_xpos[2] = data.xpos[6]
    model.geom_aabb[1] = [0.04, 0, 0, 0.05, 0.2, 0.03]
    data.geom_xmat[1] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    task = {"target_prim_path": TARGET, "objects": [
        {"prim_path": TARGET, "dimensions": [0.1, 0.2, 0.4], "geometry_center": [0, 0, 0.2]},
        {"prim_path": OTHER, "dimensions": [1, 1, 1], "geometry_center": [0, 0, 0]},
    ]}
    task["active_platform"] = {"prim_path": "/table"}
    task["platforms"] = [{"prim_path": "/shelf"}]
    return PickGeometry(model, data, task, ROBOT), data


def test_base_and_object_frames(scene):
    geometry, data = scene
    initial = geometry.sample()
    np.testing.assert_allclose(initial.eef_base_pos, [1, 0, 0.5], atol=1e-15)
    np.testing.assert_allclose(initial.base_quat_xyzw, [0, 0, QUARTER_TURN, QUARTER_TURN])
    np.testing.assert_allclose(initial.relative_pose[0], [0, 0, 0.1])
    np.testing.assert_allclose(initial.relative_pose[1], np.eye(3))
    np.testing.assert_allclose(initial.target_center, [3, 2.04, 1.1])
    assert initial.obj_to_tcp == pytest.approx(np.hypot(0.04, 0.1))
    assert initial.target_bottom_z == pytest.approx(1.1)
    assert initial.objects[OTHER].bottom_z == pytest.approx(-0.5)

    # Rotate the target about X, with stale geom poses. Its stored reference
    # must follow the body, while bottom height uses the annotated local box.
    data.xquat[4] = [QUARTER_TURN, QUARTER_TURN, 0, 0]
    data.xpos[4, 2] += 0.2
    moved = geometry.sample()
    np.testing.assert_allclose(moved.target_center, [3, 2, 1.34], atol=1e-14)
    assert moved.target_bottom_z == pytest.approx(1.2)
    np.testing.assert_allclose(initial.target_pos, [3, 2, 1.1])
    np.testing.assert_array_equal(initial.target_quat_xyzw, [0, 0, 0, 1])


def test_tcp_relative_pose_uses_body_origin_and_normalized_quaternions(scene):
    geometry, data = scene
    data.xpos[3] = [3, 1, 1.1]
    data.xquat[3] = [2, 0, 0, 2]
    data.xquat[4] = [3, 0, 0, 0]
    pos, rot = geometry.sample().relative_pose
    np.testing.assert_allclose(pos, [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(rot, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-14)


def test_bilateral_contact_requires_both_fingers_on_same_target(scene):
    geometry, data = scene
    # Left finger is an anonymous child. The right finger initially touches
    # a distractor whose path happens to start with the target path.
    data.contact = [NS(geom1=1, geom2=3), NS(geom1=4, geom2=2), NS(geom1=4, geom2=0)]
    data.ncon = 2
    assert not geometry.sample().bilateral_finger_target_contact
    data.ncon = 3
    assert geometry.sample().bilateral_finger_target_contact
    data.ncon = 0
    assert not geometry.sample().bilateral_finger_target_contact


def test_eef_homogeneous_transform_order(scene):
    geometry, data = scene
    rng = np.random.default_rng(103)
    for _ in range(32):
        base = np.eye(4)
        tcp = np.eye(4)
        z, w = rng.normal(size=2)
        z, w = np.array([z, w]) / np.hypot(z, w)
        data.xquat[2] = [w, 0, 0, z]
        base[:3, :3] = [[1 - 2*z*z, -2*w*z, 0], [2*w*z, 1 - 2*z*z, 0], [0, 0, 1]]
        base[:3, 3] = data.xpos[2] = rng.normal(size=3)
        tcp[:3, 3] = data.xpos[3] = rng.normal(size=3)
        inverse = np.eye(4)
        inverse[:3, :3] = base[:3, :3].T
        inverse[:3, 3] = -base[:3, :3].T @ base[:3, 3]
        np.testing.assert_array_equal(
            geometry.sample().eef_base_pos, (inverse @ tcp)[:3, 3]
        )


def test_degenerate_pose_cannot_support_grasp(scene):
    geometry, data = scene
    data.xquat[3] = 0.0
    assert geometry.sample().relative_pose is None
    data.xquat[3, 0] = 1
    data.xquat[4] = 0.0
    assert geometry.sample().relative_pose is None


def test_platform_world_poses_are_independent_of_data(scene):
    geometry, data = scene
    data.xpos[10] = [1, 2, 3]
    data.xquat[10] = [0, 0, 0, 1]
    platforms = geometry.sample().platforms
    assert set(platforms) == {"/table", "/shelf"}
    data.xpos[10] = 0
    data.xquat[10] = [1, 0, 0, 0]
    pos, quat = platforms["/table"]
    np.testing.assert_array_equal(pos, [1, 2, 3])
    np.testing.assert_array_equal(quat, [0, 0, 1, 0])


@pytest.mark.parametrize("pair,expected", [
    ((5, 0), True),   # inner knuckle
    ((1, 6), True),   # palm against a child of the target
    ((3, 0), True),   # anonymous fingertip geometry
    ((7, 0), False),  # left hand
    ((8, 0), False),  # TCP marker
    ((5, 2), False),  # contact with a distractor
])
def test_target_contact_uses_right_hand_collision_links(scene, pair, expected):
    geometry, data = scene
    data.contact = [NS(geom1=pair[0], geom2=pair[1])]
    data.ncon = 1
    sample = geometry.sample()
    assert sample.right_gripper_target_contact is expected
    assert not sample.bilateral_finger_target_contact
    data.ncon = 0
    assert not geometry.sample().right_gripper_target_contact


@pytest.mark.parametrize("pairs,expected", [
    ([(5, 0), (1, 4)], True),   # left inner knuckle and right fingertip
    ([(3, 1), (0, 4)], True),   # anonymous fingertip and opposite fingertip
    ([(5, 0), (3, 0)], False),  # same side
    ([(5, 0), (1, 6)], False),  # palm
    ([(5, 0), (2, 4)], False),  # opposite contact belongs to another object
])
def test_bilateral_evidence_is_target_specific_and_simultaneous(scene, pairs, expected):
    geometry, data = scene
    data.contact = [NS(geom1=a, geom2=b) for a, b in pairs]
    data.ncon = len(pairs)
    sample = geometry.sample()
    assert sample.bilateral_gripper_target_contact is expected
    assert sample.bilateral_finger_target_contact is (pairs[0][0] == 3)
    data.ncon = 1
    assert not geometry.sample().bilateral_gripper_target_contact
