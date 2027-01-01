"""Command semantics using in-memory buffers and a stand-in for MuJoCo."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.benchmark.replay_command import eval_command
from long_horizon_vla.benchmark.native_control import NativeControl
from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF
from long_horizon_vla.runtime.commands import AgentCommand, JointState, RigidBodyState
from long_horizon_vla.runtime import cylinder

ROBOT = "/World/robot"


@pytest.fixture
def control(monkeypatch):
    bodies = ["world", ROBOT, ROBOT + "/" + cylinder.CHASSIS_BODY, "", "/World/object"]
    joints = [*cylinder.CHASSIS_JOINTS, "arm", "right_gripper_joint", "finger"]
    model = NS(
        nbody=len(bodies),
        body=lambda i: NS(name=bodies[i]) if isinstance(i, int) else NS(id=bodies.index(i)),
        joint=lambda i: NS(name=ROBOT + "/" + joints[i]),
        body_parentid=np.array([0, 0, 1, 2, 0]),
        geom_bodyid=np.array([1, 3, 4]),
        geom_contype=np.array([5, 2, 3]),
        geom_conaffinity=np.array([4, 1, 7]),
        jnt_bodyid=np.array([1, 1, 1, 2, 2, 3]),
        jnt_qposadr=np.arange(6),
        jnt_dofadr=np.arange(6)[::-1],
        actuator_trnid=np.array([[i, -1] for i in [4, 3, 0, 1, 2]]),
        actuator_trntype=np.zeros(5),
        opt=NS(timestep=0.0005),
    )
    data = NS(
        time=0.0, qpos=np.zeros(7), qvel=np.ones(6), qacc=np.ones(6),
        qacc_warmstart=np.ones(6), qfrc_actuator=np.ones(6), qfrc_applied=np.ones(6),
        ctrl=np.zeros(5), ncon=0, contact=[], steps=[], forwards=0,
        xpos=np.zeros((5, 3)), xquat=np.tile([1., 0., 0., 0.], (5, 1)),
    )

    def step(model, data):
        data.steps.append((data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()))
        data.qpos[3:] += 1
        data.qvel[:] = 4
        data.time += model.opt.timestep

    def forward(model, data):
        data.forwards += 1

    monkeypatch.setitem(sys.modules, "mujoco", NS(
        mj_step=step, mj_forward=forward, mjtObj=NS(mjOBJ_BODY=1),
        mjtTrn=NS(mjTRN_JOINT=0), mj_id2name=lambda model, kind, i: bodies[i],
    ))
    grid = cylinder.CylinderMap(clearance=lambda _: 2.0, radius_m=0.3)
    data.snapshots = []
    return NativeControl(model, data, {
        "robot_prim_path": ROBOT, "root_body_name": ROBOT, "target_prim_path": "/target",
        "cylinder": cylinder.Prefix(grid, cylinder.CylinderRules()),
    }, after_substep=lambda: data.snapshots.append((data.qpos.copy(), data.forwards)))


def command(*, arm=0.3, lock=False, ghost=True, chassis=True):
    metadata = {"phase": "vln_nav"}
    if ghost:
        metadata.update({ROBOT_CONTACTS_OFF: True}, kinematic_chassis_pose=True,
                        lock_non_chassis_joints=True, ghost_substep_joint_lock=lock)
    action = AgentCommand(metadata=metadata)
    action.command["joint_states"] = [
        JointState(["arm"], [arm], prim_path=ROBOT, velocities=[None])
    ]
    if chassis:
        action.command["rigid_body_states"] = [
            RigidBodyState(ROBOT, [1, 0, 0], [0, 0, 1, 0], cylinder.CHASSIS_BODY)
        ]
    action.command["gripper_widths"] = {"right_gripper": 0.0}
    return eval_command(action)


def test_ghost_and_immediate_position(control):
    action = command()
    control.step(action, 2)
    model, data = control.model, control.data
    assert model.geom_contype.tolist() == [0, 0, 3]
    assert model.geom_conaffinity.tolist() == [0, 0, 7]
    assert data.qpos[0] == pytest.approx(0.75 * 0.025)
    assert data.qpos[2] == pytest.approx(np.pi)
    assert action.command["rigid_body_states"][0].position[0] == 1
    assert data.steps[0][0][3] == 0.3
    assert data.steps[0][1][2] == 0
    assert data.qfrc_applied[2] == data.qacc_warmstart[2] == 0
    assert data.steps[1][0][3] == 1.3
    assert [q[3] for q, _ in data.snapshots] == [1.3, 2.3]
    assert data.ctrl[:2] == pytest.approx([1.6459544454564083, 0.3])
    control.close()
    control.close()
    assert model.geom_contype.tolist() == [5, 2, 3]
    assert model.geom_conaffinity.tolist() == [4, 1, 7]


def test_substep_lock_includes_passive_fingers_and_excludes_scene(control):
    control.step(command(lock=True), 3)
    data = control.data
    assert len(data.steps) == 3
    assert [q[3] for q, _ in data.snapshots] == [0.3] * 3
    assert [q[6] for q, _ in data.snapshots] == [1, 2, 3]
    assert data.snapshots[-1][1] == data.forwards
    for pos, vel, _ in data.steps:
        assert pos[3] == 0.3 and pos[5] == 0
        assert not vel.any()
    assert data.qpos[3] == 0.3 and data.qpos[5] == 0
    assert data.qpos[6] == 3
    assert not data.qvel.any()


def test_early_switch_is_permanent(control):
    control.step(command(), 1)
    control.step(command(arm=0.5, chassis=False), 1)
    assert control.prefix.switched_at == 1
    assert control.data.steps[-1][0][3] == 1.3
    assert control.data.ctrl[1] == 0.5
    control.step(command(chassis=False), 1)
    assert control.prefix.steps == 1
    assert control.model.geom_contype.tolist() == [5, 2, 3]


def test_handoff_overlap_stops_before_next_tick(control):
    control.step(command(), 1)
    control.data.contact = [NS(geom1=1, geom2=2, dist=-0.01)]
    control.data.ncon = 1
    with pytest.raises(RuntimeError, match="cylinder_switch_overlap"):
        control.step(command(ghost=False, chassis=False), 1)
    assert control.prefix.switch_overlaps[0]["penetration_m"] == 0.01
    assert control.model.geom_contype.tolist() == [5, 2, 3]
    assert len(control.data.steps) == 1


def test_base_velocity_target_persists_and_settles(control):
    pytest.importorskip("scipy")
    action = command(ghost=False)
    pose = action.command["rigid_body_states"][0]
    pose.position[0] = 0.001
    pose.orientation[:] = [0, 0, 0, 1]
    control.step(action, 1)
    assert control.data.ctrl[2] == pytest.approx(0.45000005)
    control.step(None, 1)
    assert control.data.ctrl[2] == pytest.approx(0.0500001)
    control.data.time = 0.51
    control.step(None, 1)
    assert control.data.ctrl[2] == 0
    assert control.servo is None


def test_handoff_ignores_target_and_applies_width_after_joint_command(control):
    control.target = "/World/object"
    control.step(command(), 1)
    control.data.contact = [NS(geom1=1, geom2=2, dist=-0.01)]
    control.data.ncon = 1
    action = command(ghost=False, chassis=False)
    action.command["joint_states"].append(
        JointState(["right_gripper_joint"], [1.0], prim_path=ROBOT)
    )
    action.command["gripper_widths"]["right_gripper"] = 0.125
    control.step(action, 1)
    assert not control.prefix.switch_overlaps
    # The actuator's ctrlrange applies inside MuJoCo. The raw angle in ctrl
    # remains negative at the maximum requested aperture.
    assert control.data.ctrl[0] == pytest.approx(-0.2793021788696794)


def test_missing_map_fails_before_disabling_contacts(control):
    control.prefix = None
    with pytest.raises(ValueError, match="cylinder map"):
        control.step(command(), 1)
    assert control.model.geom_contype.tolist() == [5, 2, 3]
    assert not control.data.steps


def test_online_first_action_compared_with_reset_even_without_motion_history(control):
    control.prefix.rules = cylinder.closed_loop_rules(control.prefix.rules, .05)
    applied = control.step(command(arm=.019), 1, online=True)
    assert control.prefix.held_targets == {"arm": 0.0}
    assert applied.command["joint_states"][0].positions.tolist() == [0.]
    assert applied.command["rigid_body_states"][0].position[0] == pytest.approx(.0375)
    assert control.prefix.steps == 1
    assert control.prefix.rules.handoff_lag_tolerance_m is None


def test_online_first_arm_motion_starts_with_contacts_enabled(control):
    applied = control.step(command(arm=.03), 1, online=True)
    assert control.prefix.steps == 0 and control.prefix.switched_at == 0
    assert control.model.geom_contype.tolist() == [5, 2, 3]
    assert "lock_non_chassis_joints" not in applied.metadata
    assert control.data.ctrl[1] == pytest.approx(.03)
