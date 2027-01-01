"""Exercise replay checks against stored-style body and command data, without physics."""

import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from long_horizon_vla.benchmark import evalworld, policy_eval, replay_command
from long_horizon_vla.benchmark.violations import NativeViolationMonitor
from long_horizon_vla.runtime.commands import AgentCommand


@pytest.mark.parametrize("flag", replay_command.PHYSICS_FLAGS)
def test_replay_command_guard_and_legacy_import(flag):
    raw = AgentCommand(metadata={"phase": "navigation", flag: True})
    with pytest.raises(ValueError, match=flag):
        replay_command.eval_command(raw)
    raw.metadata[replay_command.ROBOT_CONTACTS_OFF] = True
    prepared = evalworld.eval_command(raw)
    assert evalworld.eval_command is replay_command.eval_command
    assert prepared.metadata["certificate_source_phase"] == raw.metadata["phase"] == "navigation"
    assert prepared.metadata["phase"] == "policy_rollout"
    assert prepared.metadata[flag] and evalworld.changes_physics(prepared.metadata) == []
    assert replay_command.eval_command(None) is None


def test_native_monitor_and_evaluator_adapter(monkeypatch):
    names = ["world", "/robot", "/robot/arm", None, "/robot/wheel", "/target",
             "/World/ground_plane", "/other", "/platform"]
    model = Obj(nbody=len(names), body_parentid=[0, 0, 1, 2, 1, 0, 0, 0, 0],
                geom_bodyid=np.arange(len(names)))
    monkeypatch.setitem(sys.modules, "mujoco", Obj(
        mjtObj=Obj(mjOBJ_BODY=1), mj_id2name=lambda model, kind, i: names[i],
    ))
    # Body 3 is an unnamed child of the robot arm. The wheel is exempt from
    # penetration limits, while target and ground contacts are ignored entirely.
    contacts = [Obj(geom1=a, geom2=b, dist=-depth) for a, b, depth in (
        (3, 7, 0.01), (7, 3, 0.005), (4, 7, 0.02), (3, 5, 0.1), (3, 6, 0.1),
    )]
    data = Obj(xpos=np.zeros((len(names), 3)), xquat=np.tile([1., 0., 0., 0.], (len(names), 1)),
               ncon=len(contacts), contact=contacts)
    info = {"target_prim_path": "/target", "objects": [{"prim_path": "/target"},
            {"prim_path": "/other"}], "active_platform": {"prim_path": "/platform"}}
    thresholds = {"max_translation_m": 0.01, "max_rotation_deg": 5,
                  "robot_contact_max_penetration_m": 0.01, "robot_contact_exempt_bodies": ["wheel"]}
    sim = Obj(model=Obj(_model=model), data=Obj(_data=data))
    env = Obj(_require_simulator=lambda: sim, robot_prim_path="/robot")
    native = NativeViolationMonitor(model, data, "/robot", info)
    legacy = evalworld.ViolationMonitor(env, info)
    data.xpos[7, 0] = 0.01
    for monitor in (native, legacy):
        monitor.step(0)
        assert not monitor.summary(thresholds)["violated"]

    data.xpos[7, 0] = 0.02
    data.xquat[8] = [0, 1, 0, 0]
    contacts[0].dist = -0.015
    for monitor in (native, legacy):
        monitor.step(1)
    result = native.summary(thresholds)
    assert result == legacy.summary(thresholds)
    assert result["violated"] and result["moved"] == ["/other", "/platform"]
    assert result["robot_contact_violations"] == ["/robot/arm|/other"]
    assert result["robot_contacts"]["/robot/arm|/other"] == {
        "steps": 2, "first_step": 0, "max_penetration_m": 0.015,
    }
    assert set(result["robot_contacts"]) == {"/robot/arm|/other", "/robot/wheel|/other"}
    missing = evalworld.ViolationMonitor(env, info, extra_prims=["/missing"]).summary(thresholds)
    assert missing["violated"] and missing["unresolved_watched"] == ["/missing"]


@pytest.fixture
def platform_scene(monkeypatch):
    paths = ["world", "/robot", "/platform", "/cup"]
    monkeypatch.setitem(sys.modules, "mujoco", Obj(
        mjtObj=Obj(mjOBJ_BODY=1), mj_id2name=lambda model, kind, i: paths[i],
    ))
    model = Obj(nbody=4, body_parentid=[0] * 4, geom_bodyid=np.arange(4))
    data = Obj(xpos=np.zeros((4, 3)), xquat=np.tile([1., 0., 0., 0.], (4, 1)),
               ncon=0, contact=[])
    # The declared parking slot and the actual slot at S0 may differ.
    data.xpos[2] = [124.2, 120., 0.5]
    platform = dict(prim_path="/platform", role="context", scene_existing=False,
                    pose_7d=[121.2, 122.4, 0.5, 0., 0., 0., 1.])
    task = dict(target_prim_path="/target", platforms=[platform], objects=[dict(prim_path="/cup")])
    limits = dict(max_translation_m=0.01, max_rotation_deg=5, robot_contact_max_penetration_m=0.01)
    return model, data, task, limits


def test_parked_platform_fall_is_ignored_but_contacts_and_other_motion_count(platform_scene):
    model, data, task, limits = platform_scene
    monitor = NativeViolationMonitor(model, data, "/robot", task)
    data.xpos[2, 2] -= 0.01214
    monitor.step(0)
    result = monitor.summary(limits)
    assert result["offstage_platforms"] == ["/platform"]
    assert result["watched"] == ["/cup"]
    assert not result["violated"]
    data.xpos[2, 2] -= 10
    data.xpos[3, 2] += 0.011
    data.ncon = 1
    data.contact = [Obj(geom1=1, geom2=2, dist=-0.012)]
    monitor.step(1)
    result = monitor.summary(limits)
    assert result["violated"] and result["moved"] == ["/cup"]
    assert result["robot_contact_violations"] == ["/robot|/platform"]
    metrics = policy_eval.collision_metrics(result, None, None, start_time=0., control_dt=0.05)
    assert metrics["pushed_object"]["prims"] == ["/cup"]
    assert metrics["scene_contact"]["object_or_platform_count"] == 1
    assert metrics["kinds"]["scene_contact_over_threshold"]


@pytest.mark.parametrize("case", [
    "active", "support", "placement", "extra", "object", "existing", "other_role",
    "missing_pose", "declared_in_scene", "restored_in_scene", "outside_grid", "wrong_z",
])
def test_platform_exclusion_requires_unambiguous_offstage_evidence(platform_scene, case):
    model, data, task, limits = platform_scene
    spec = task["platforms"][0]
    extra = []
    if case == "active":
        task["active_platform"] = spec
    elif case == "support":
        task["objects"][0]["support_platform_prim_path"] = "/platform"
    elif case == "placement":
        task["target_placement_mode"] = "/platform"
    elif case == "extra":
        extra = ["/platform"]
    elif case == "object":
        task["objects"].append(dict(prim_path="/platform"))
    elif case == "existing":
        spec["scene_existing"] = True
    elif case == "other_role":
        spec["role"] = "target_support"
    elif case == "missing_pose":
        del spec["pose_7d"]
    elif case == "declared_in_scene":
        spec["pose_7d"][:3] = [0., 0., 0.]
    elif case == "restored_in_scene":
        data.xpos[2] = [1., 2., 0.]
    elif case == "outside_grid":
        data.xpos[2, 0] = 129.6  # column 16
    elif case == "wrong_z":
        data.xpos[2, 2] = 0.49
    monitor = NativeViolationMonitor(model, data, "/robot", task, extra_prims=extra)
    data.xpos[2, 2] -= 0.01214
    monitor.step(0)
    result = monitor.summary(limits)
    assert result["offstage_platforms"] == []
    assert result["violated"] and result["moved"] == ["/platform"]


def test_missing_parked_body_still_invalidates_run(platform_scene):
    model, data, task, limits = platform_scene
    task["platforms"][0]["prim_path"] = "/missing"
    result = NativeViolationMonitor(model, data, "/robot", task).summary(limits)
    assert result["offstage_platforms"] == []
    assert result["violated"] and result["unresolved_watched"] == ["/missing"]
