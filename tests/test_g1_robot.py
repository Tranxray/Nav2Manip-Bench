"""G1 control and snapshot semantics using array-backed model and data fixtures."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.runtime.commands import JointState
from long_horizon_vla.runtime.cylinder import CHASSIS_JOINTS
from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth
from long_horizon_vla.runtime.robot import G1Robot, _world_yaw
from long_horizon_vla.runtime.scene_config import RobotConfig


@pytest.fixture
def robot(monkeypatch):
    root = "/World/robot"
    bodies = ["world", "other", root, root + "/base_link", root + "/omni_chassis_base_link"]
    joints = [*CHASSIS_JOINTS, "arm", "left_gripper_joint", "right_gripper_joint", "passive"]
    # Position, DOF, actuator and joint IDs are deliberately different.
    n = len(joints)
    order = np.array([4, 2, 0, 3, 1, 5])
    model = NS(
        nbody=len(bodies), body_parentid=np.array([0, 0, 0, 2, 3]),
        body=lambda key: NS(id=bodies.index(key)) if isinstance(key, str) else NS(name=bodies[key]),
        body_pos=np.zeros((len(bodies), 3)), geom_bodyid=np.array([1, 4]),
        joint=lambda i: NS(name=f"{root}/{joints[i]}"), jnt_bodyid=np.full(n, 4),
        jnt_qposadr=np.arange(n)[::-1] + 7, jnt_dofadr=np.arange(n) + 6,
        actuator_trnid=np.column_stack([order, -np.ones_like(order)]),
        actuator_trntype=np.zeros(len(order), dtype=int), opt=NS(timestep=0.0005),
    )
    data = NS(
        qpos=np.zeros(n + 7), qvel=np.zeros(n + 6), ctrl=np.zeros(len(order)), time=0.,
        xpos=np.zeros((len(bodies), 3)), xquat=np.tile([1., 0., 0., 0.], (len(bodies), 1)),
        qacc=np.zeros(n + 6), qacc_warmstart=np.zeros(n + 6),
        qfrc_applied=np.zeros(n + 6), qfrc_actuator=np.zeros(n + 6),
    )
    monkeypatch.setitem(sys.modules, "mujoco", NS(
        mjtTrn=NS(mjTRN_JOINT=0), mj_forward=lambda m, d: None,
    ))
    return G1Robot(model, data, RobotConfig(
        prim_path=root, position=[2., 3., 0.], orientation=[0., 0., 1., 0.],
        initial_joint_state=JointState(["arm"], positions=[.5]),
    ))


def test_initial_pose_precedes_partial_joint_list(robot):
    robot.set_joint_state(robot.initial_joint_state, immediate=True)
    np.testing.assert_equal(robot.current_state().positions, [2., 3., np.pi, .5, 0., 0., 0.])
    np.testing.assert_equal(robot.data.ctrl, [0., 0., 0., .5, 0., 0.])


@pytest.mark.parametrize(("z", "w", "expected"), [
    (-0.9984697628434639, 0.05530038595992733, -3.0309354319789503),
    (-0.023578663494447104, 0.9997219846676453, -0.047161697628252855),
    (0.9106329139175234, -0.41321628246002157, 3.9935589808277485),
    (-2.184733390793421e-10, -1., 0.),
])
def test_axis_angle_preserves_recorded_heading(z, w, expected):
    assert _world_yaw([0., 0., z, w]) == expected


def test_snapshot_restore_keeps_rigid_base_and_measured_joint_values(robot):
    data = robot.data
    data.qvel[:] = 1
    data.ctrl[:] = -1
    data.xpos[3] = [1, 2, 0.2]
    data.xquat[3] = [0, 0, 0, 1]
    robot.model.body_pos[3, 2] = 0.25
    position, orientation = robot.get_world_pose()
    np.testing.assert_array_equal(position, [1, 2, .2])
    np.testing.assert_array_equal(orientation, [0, 0, 1, 0])
    robot.set_world_pose([3., 4., .5, 0., 0., 0., 1.])
    assert robot.model.body_pos[3, 2] == pytest.approx(.55)
    current = JointState(names=robot.get_joint_names(), positions=np.arange(7),
                         velocities=np.arange(7) + 1, efforts=np.full(7, 42.))
    target = JointState(names=current.names, positions=np.full(7, 22.))
    robot.restore_joints(current, target)
    robot.restore_joints(None, target)
    robot.restore_joints(None, None)
    measured = robot.current_state()
    assert measured.prim_path == robot.root_body_name
    np.testing.assert_array_equal(measured.positions, [3., 4., 0., 3., 4., 5., 6.])
    np.testing.assert_array_equal(measured.velocities, [0., 0., 0., 4., 5., 6., 7.])
    np.testing.assert_array_equal(data.ctrl, [4., 0., 0., 3., 0., 5.])
    np.testing.assert_array_equal(robot.target_state().velocities, current.velocities)
    np.testing.assert_array_equal(data.qfrc_applied, 0.)
    np.testing.assert_array_equal(data.qvel[:6], 1.)
    assert robot.get_joint_indexes(["arm"]) == [10]
    assert robot.get_joint_dof_index("arm") == 9


def test_nan_components_and_ghost_hold_preserve_unaddressed_dofs(robot):
    data = robot.data
    data.qpos[:] = 1.
    data.qvel[:] = 2.
    data.qacc_warmstart[:] = 3.
    robot.set_joint_state(JointState(["arm", "passive"], positions=[.4, None]), immediate=True)
    assert data.qpos[10] == .4
    assert data.qvel[9] == 0. and data.qacc_warmstart[9] == 0.
    assert data.qpos[7] == 1. and data.qvel[12] == 2.
    robot.set_joint_velocities([.3, -.2], ["arm", "base_x_joint"])
    assert data.qvel[9] == .3
    assert data.qvel[6] == 2.
    assert data.ctrl[2] == -.2


def test_gripper_targets_and_servo_do_not_teleport(robot):
    data = robot.data
    robot.set_gripper_width("right_gripper", 0.0)
    angle = desc_gripper_width_to_angle_depth(0.)[0]
    assert data.ctrl[5] == robot.target_state().positions[5] == angle
    assert robot.current_state().positions[5] == 0.
    assert robot.get_gripper_width("right_gripper") == pytest.approx(.1203)
    active, passive, scales = robot._resolve_gripper_module_joints("right_gripper")
    assert active == "right_gripper_joint"
    assert len(passive) == 5
    assert scales == [1, 1, -1, -1, 1]
    robot.set_chassis_pose([1., -1., 0., 0., 0., 0., 1.])
    robot.update_servo()
    np.testing.assert_array_equal(data.ctrl[robot.drive], [2., -2., 0.])
    robot.stop_chassis_pose_tracking()
    assert robot.servo is None
    np.testing.assert_array_equal(data.ctrl[robot.drive], 0.)
    np.testing.assert_array_equal(data.qpos, 0.)
