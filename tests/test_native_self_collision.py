"""Native collision monitoring against synthetic transforms, without physics."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "src/long_horizon_vla"


def load_module(monkeypatch, name, path):
    # Load individual files so the legacy task package never initializes.
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class Workspace:
    def __init__(self, model):
        self.data = self.new_data()

    def new_data(self):
        return SimpleNamespace(
            qpos=np.zeros(1), xpos=np.zeros((8, 3)), xmat=np.tile(np.eye(3).ravel(), (8, 1)),
            geom_xpos=np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]),
            geom_xmat=np.tile(np.eye(3).ravel(), (3, 1)),
        )

    def forward(self, data, *, source_data):
        np.testing.assert_array_equal(data.qpos, source_data.qpos)


@pytest.fixture
def collision(monkeypatch):
    names = ["world", "robot/omni_chassis_base_link", "base_link", "leg_link2",
             "leg_link3", "leg_link5", "torso_base_link", "right_arm_link1"]
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(
        mjtObj=SimpleNamespace(mjOBJ_BODY=1),
        mj_name2id=lambda m, kind, name: names.index(name) if name in names else -1,
        mj_id2name=lambda m, kind, index: names[index],
    ))
    monkeypatch.setitem(sys.modules, "fcl", SimpleNamespace(
        CollisionObject=lambda shape: shape, DistanceRequest=lambda **kwargs: kwargs,
        GJKSolverType=SimpleNamespace(GST_LIBCCD=0),
    ))
    monkeypatch.setitem(sys.modules, "long_horizon_vla.common.mujoco_kinematics",
                        SimpleNamespace(KinematicsWorkspace=Workspace))
    module = load_module(monkeypatch, "long_horizon_vla.runtime.self_collision", "runtime/self_collision.py")
    monkeypatch.setattr(module.SelfCollisionChecker, "_fcl_shape", lambda self, geom: geom)
    return module


def test_native_checker_preserves_g1_housing_rules(collision, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "long_horizon_vla.common.path",
                        SimpleNamespace(ASSETS_ROOT=tmp_path, LHVLA_ROOT=ROOT))
    assets = load_module(monkeypatch, "test_profiles", "common/momanip_galbot_assets.py")
    profile = assets.MOMANIP_GALBOT_ASSET_PROFILES["g1_v230_a25"]
    model = SimpleNamespace(
        nbody=8, body_parentid=[0, 0, 1, 2, 3, 4, 5, 6], body_weldid=[0, 1, 1, 3, 4, 5, 5, 7],
        ngeom=3, geom_bodyid=[1, 4, 7], geom_contype=np.ones(3), geom_conaffinity=np.zeros(3),
        geom_rbound=np.full(3, 0.01), geom_aabb=np.zeros((3, 6)),
    )
    data = SimpleNamespace(qpos=np.array([0.5]), time=0.)
    checker = collision.native_checker(model, data, "robot/omni_chassis_base_link")
    assert checker.root_body_id == 1
    assert checker.structural_body_aliases == profile.structural_body_aliases
    assert checker.joint_addresses == checker.gripper_coupling == {}
    assert checker.exemptions == [(0, 1, "compound_joint_housing")]
    assert checker.check_runtime()["ok"]
    model.geom_contype[:] = 0
    assert checker.check_runtime()["ok"]
    assert checker.summary()["checked_geom_pairs"] == 2
    assert checker.summary()["runtime_checks"] == 2
    np.testing.assert_array_equal(data.qpos, [0.5])


@pytest.mark.parametrize("name", ["world", "missing"])
def test_native_checker_rejects_invalid_root(collision, name):
    with pytest.raises(collision.SelfCollisionError, match="invalid_robot_root"):
        collision.native_checker(object(), object(), name)


def test_legacy_checker_keeps_command_precheck(collision, monkeypatch):
    legacy = load_module(monkeypatch, "test_legacy_checker", "task/momanip/self_collision.py")
    assert legacy.SelfCollisionStop is collision.SelfCollisionStop
    assert legacy.SelfCollisionChecker.check_runtime is collision.SelfCollisionChecker.check_runtime
    checker = legacy.SelfCollisionChecker.__new__(legacy.SelfCollisionChecker)
    checker.live_data = SimpleNamespace(qpos=np.array([0.25]))
    checker.joint_addresses = {"arm": 0}
    checker.check_qpos_path = lambda poses: np.array(poses)
    state = SimpleNamespace(names=["arm"], positions=[0.5])
    command = SimpleNamespace(command={"joint_states": [state]})
    np.testing.assert_array_equal(checker.check_commands([command], "robot"), [[0.25], [0.5]])
