"""Delta-EEF mapping with a small analytic stand-in for MuJoCo kinematics."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from long_horizon_vla.runtime.policy_action import PolicyAction


ROBOT = "/World/robot"
BASE = "omni_chassis_base_link"


@pytest.fixture
def controller(monkeypatch):
    # Distinct joint, qpos and dof addresses catch accidental indexing by joint id.
    bodies = [BASE, "torso_base_link", "right_gripper_tcp_link"]
    joints = [*(f"leg_joint{i}" for i in range(1, 6)), *(f"right_arm_joint{i}" for i in range(1, 8))]
    model = NS(
        nv=14, jnt_qposadr=np.arange(12) + 3, jnt_dofadr=np.arange(12)[::-1],
        jnt_limited=np.ones(12, dtype=bool), jnt_range=np.tile([-1., 1.], (12, 1)),
        body=lambda name: NS(id=bodies.index(name.removeprefix(ROBOT + "/"))),
        joint=lambda name: NS(id=joints.index(name.removeprefix(ROBOT + "/"))),
    )
    model.jnt_range[5, 1] = 0.12
    data = NS(qpos=np.zeros(15), xpos=np.array([[1., 2., 0.1]]),
              xquat=np.array([[np.sqrt(0.5), 0., 0., np.sqrt(0.5)]]))
    torso = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    wrist = Rotation.from_euler("y", 90, degrees=True).as_matrix()

    def kinematics(model, d):
        # Three linear axes plus a torso-frame roll, with a fixed wrist rotation.
        x, y, z, roll = d.qpos[8:12]
        d.xpos[1] = [0.2, -0.1, 0.5 + d.qpos[3]]
        d.xmat[1] = torso.ravel()
        d.xpos[2] = d.xpos[1] + torso @ [x, y, z]
        d.xmat[2] = (torso @ Rotation.from_euler("x", roll).as_matrix() @ wrist).ravel()

    def jacobian(model, d, linear, angular, body):
        assert body == 2
        linear.fill(0)
        angular.fill(0)
        linear[:, model.jnt_dofadr[5:8]] = torso
        angular[:, model.jnt_dofadr[8]] = torso[:, 0]

    monkeypatch.setitem(sys.modules, "mujoco", NS(
        MjData=lambda model: NS(qpos=np.zeros(15), xpos=np.zeros((3, 3)), xmat=np.zeros((3, 9))),
        mj_kinematics=kinematics, mj_comPos=lambda model, d: None, mj_jacBody=jacobian,
    ))
    return PolicyAction(model, data, ROBOT)


def convert(controller, *, dx):
    action = np.zeros(11)
    action[4] = dx
    return controller.convert(action, replan=False)


def arm(command):
    return command.command["joint_states"][0].positions[5:]


def test_measured_yaw_lift_interpolation_and_gripper_threshold(controller):
    action = np.array([0.12, 0.04, np.pi, 0.075, 0., 0., 0., 0., 0., 0., 0.5])
    cmd = controller.convert(action, replan=True)
    assert cmd.metadata["phase"] == "policy_rollout" and cmd.metadata["ik_ok"]
    assert cmd.metadata["ik_backend"] == "mujoco_damped_approximate"
    assert cmd.command["gripper_widths"] == {"right_gripper": 0.0}
    state = cmd.command["joint_states"][0]
    assert state.prim_path == ROBOT
    assert state.names == [*(f"leg_joint{i}" for i in range(1, 6)),
                           *(f"right_arm_joint{i}" for i in range(1, 8))]
    assert state.positions[:5] == pytest.approx([0.03295, 0.19145, 0.1585, 0., 0.])
    assert arm(cmd) == pytest.approx(np.zeros(7))
    base = cmd.command["rigid_body_states"][0]
    assert base.name == BASE and base.prim_path == ROBOT
    assert base.position == pytest.approx([0.96, 2.12, 0.1])
    assert base.orientation == pytest.approx([0., 0., -np.sqrt(0.5), np.sqrt(0.5)])

    controller.data.xpos[0, 0] = 3.0
    action[10] = 0.499
    cmd = controller.convert(action, replan=False)
    assert cmd.command["rigid_body_states"][0].position == pytest.approx([2.96, 2.12, 0.1])
    assert cmd.command["gripper_widths"] == {"right_gripper": 0.125}


def test_torso_deltas_compose_on_left_and_replan_uses_measured_pose(controller):
    action = np.array([0., 0., 0., 0.1, 0.03, -0.02, 0.01, 0.12, 0., 0., 0.])
    cmd = controller.convert(action, replan=True)
    assert arm(cmd)[:4] == pytest.approx([0.03, -0.02, 0.01, 0.12], abs=1e-4)
    assert cmd.metadata["ik_orientation_error"] < 1e-4
    assert not controller.data.qpos.any()
    controller.data.qpos[8] = -0.01
    cmd = controller.convert(action, replan=False)
    assert arm(cmd)[:4] == pytest.approx([0.06, -0.04, 0.02, 0.24], abs=1e-4)
    cmd = controller.convert(action, replan=True)
    assert arm(cmd)[:4] == pytest.approx([0.02, -0.02, 0.01, 0.12], abs=1e-4)
    assert controller.data.qpos[8] == -0.01


def test_bounded_ik_keeps_measured_arm_and_prior_reference_on_failure(controller):
    assert arm(convert(controller, dx=0.03))[0] == pytest.approx(0.03, abs=1e-4)
    controller.data.qpos[8] = 0.02
    cmd = convert(controller, dx=0.20)
    assert not cmd.metadata["ik_ok"]
    assert cmd.metadata["ik_failure_reason"] == "position_residual"
    assert cmd.metadata["ik_position_error"] == pytest.approx(0.11)
    assert arm(cmd)[0] == 0.02
    assert arm(convert(controller, dx=0.01))[0] == pytest.approx(0.04, abs=1e-4)
    cmd = convert(controller, dx=0.11)
    assert cmd.metadata["ik_ok"] and arm(cmd)[0] == pytest.approx(0.12)
    assert cmd.metadata["ik_position_error"] == pytest.approx(0.03)


def test_orientation_error_is_diagnostic_only_for_legacy_acceptance(controller):
    action = np.zeros(11)
    action[8] = 0.4  # The fake arm cannot turn about torso Y.
    action.setflags(write=False)
    cmd = controller.convert(action, replan=True)
    assert cmd.metadata["ik_orientation_error"] == pytest.approx(0.4)
    assert cmd.metadata["ik_position_error"] == pytest.approx(0.)
    assert cmd.metadata["ik_ok"]


@pytest.mark.parametrize("action", [np.zeros(10), np.zeros((1, 11)), [np.nan] * 11, [np.inf] * 11])
def test_invalid_action_rejected(controller, action):
    with pytest.raises(ValueError, match="finite 11D"):
        controller.convert(action, replan=True)
