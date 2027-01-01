"""Exercise the renderer contract without installing Kit or opening a GPU."""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from long_horizon_vla.app.render.momanip.snapshot_renderer import MomanipSnapshotRenderer
from long_horizon_vla.runtime.isaac_renderer import RenderSimulator
from long_horizon_vla.runtime.scene_config import RenderSimulatorConfig


@pytest.fixture
def kit(monkeypatch):
    """Install test doubles only for the public symbols used by the renderer."""
    def module(name, **members):
        if name not in sys.modules:
            mod = ModuleType(name)
            monkeypatch.setitem(sys.modules, name, mod)
            if "." in name:
                parent, child = name.rsplit(".", 1)
                monkeypatch.setattr(module(parent), child, mod, raising=False)
        mod = sys.modules[name]
        for key, value in members.items():
            monkeypatch.setattr(mod, key, value, raising=False)
        return mod

    api = Mock()
    module("isaacsim", SimulationApp=api.launch)
    module("carb", settings=api.settings)
    module("isaacsim.core.api", World=api.world)
    module("isaacsim.core.prims", SingleXFormPrim=api.handle)
    module("isaacsim.core.utils.prims", create_prim=api.create, define_prim=api.define,
           is_prim_path_valid=api.valid)
    module("isaacsim.sensors.camera", Camera=api.camera)
    module("omni.kit.viewport.utility", get_active_viewport=api.viewport)
    module("omni.replicator.core", orchestrator=api.orchestrator)
    module("pxr", Gf=api.gf, UsdGeom=api.geom, Usd=api.usd,
           UsdPhysics=api.physics, PhysxSchema=api.physx)
    api.usd.PrimRange.return_value = []
    api.create.return_value.GetAttribute.side_effect = lambda attr: getattr(api.attributes, attr)
    api.camera.return_value.prim.GetAttribute.side_effect = lambda attr: getattr(api.optics, attr)
    return api


def config(**scene):
    return RenderSimulatorConfig(
        fast_load=True, scene_config=scene, isaac_sim_config=dict(
            headless=True, experience="/bundle/render.kit", extra={"/rtx/test": 1},
            extra_args=["--/rtx/post/histogram/enabled=true"],
        ),
    )


POSE = dict(position=[1, 2, 3], orientation=[0, 0, 0, 1])
ROBOT = dict(prim_path="/World/robot", usd_path="/assets/robot.usd", **POSE)
PLATFORM = dict(type="mesh", prim_path="/World/pf_table", usd_path="/assets/table.usd",
                info={"momanip_platform_id": "table"}, **POSE)


def camera(name):
    return dict(type="rgb_camera", name=name, prim_path=f"/World/robot/Geometry/head/{name}",
                translation=[1, 2, 3], rotation=[0, 1, 0, 0], camera_axes="ros",
                sensor_config=dict(width=8, height=6, fx=5, fy=4, cx=3, cy=2, pixel_size=0.02,
                                   projection_type="pinholeOpenCV", distortion_coefficients=[0.1]))


def test_kit_launch_calibration_and_render_only_steps(kit):
    options = config(sensors=[camera("left"), camera("right")])
    renderer = MomanipSnapshotRenderer(options)
    kit.launch.assert_called_once_with(options.isaac_sim_config.model_dump(exclude_none=True))
    kit.world.assert_called_once_with(stage_units_in_meters=1., physics_dt=1/60, rendering_dt=1/60)
    world = kit.world.return_value
    assert world.reset.call_count == 3
    assert kit.viewport.return_value.updates_enabled is False
    kit.settings.get_settings.return_value.set.assert_any_call("/rtx/test", 1)
    world.get_physics_context.return_value.set_broadphase_type.assert_called_once_with("GPU")
    camera_api = kit.camera.return_value
    assert kit.camera.call_args.kwargs["resolution"] == (8, 6)
    pose = camera_api.set_local_pose.call_args.kwargs
    assert pose["camera_axes"] == "ros"
    np.testing.assert_equal(pose["orientation"], [0, 0, 1, 0])
    np.testing.assert_equal(pose["translation"], [1, 2, 3])
    camera_api.set_focal_length.assert_called_with(0.09)
    kit.optics.horizontalApertureOffset.Set.assert_called_with(-0.2)
    kit.optics.verticalApertureOffset.Set.assert_called_with(-0.2)
    camera_api.set_clipping_range.assert_called_with(0.1, 15.)
    camera_api.set_opencv_pinhole_properties.assert_not_called()
    renderer.initialize()
    renderer.initialize()
    assert camera_api.set_opencv_pinhole_properties.call_args_list == [
        call(cx=3., cy=2., fx=5., fy=4., pinhole=[0.1] + [0.] * 11)
    ] * 2
    renderer.step(3, physics=False)
    assert kit.orchestrator.step.call_args_list == [call(rt_subframes=1, pause_timeline=False)] * 3
    world.step.assert_not_called()
    renderer.close()
    renderer.close()
    kit.launch.return_value.close.assert_called_once_with()


def test_native_camera_map_and_frame_readout(kit):
    spec = camera("wrist")
    spec["info"] = dict(momanip_native_camera_projection="native_raster_v1",
                        momanip_native_output=dict(width=8, height=6, fx=5, fy=4, cx=3, cy=2,
                                                   distortion_coefficients=[]))
    options = config(sensors=[spec])
    renderer = MomanipSnapshotRenderer(options)
    renderer.initialize()
    sensor = renderer.get_sensor(spec["prim_path"])
    assert sensor._momanip_native_camera_map[0].shape == (6, 8)
    assert kit.camera.call_args.kwargs["resolution"] == (24, 24)
    assert options.scene_config.sensors[0].sensor_config.width == 8
    image = np.ones((24, 24, 3), np.uint8)
    sensor.camera.get_rgb.side_effect = [None, np.array([]), image]
    assert sensor.get_data() is None
    assert sensor.get_data() is None
    np.testing.assert_equal(sensor.get_data(), image)
    sensor.camera.get_current_frame.return_value = {"instance_segmentation": {"data": 23}}
    assert sensor.get_segmentation() == {"data": 23}
    renderer.remove_sensor(spec["prim_path"])
    kit.world.return_value.scene.remove_object.assert_called_once_with("wrist")
    assert not renderer.sensors


def test_platform_and_robot_pose_cache(kit):
    robot, table, link = Mock(), Mock(), Mock()
    kit.handle.side_effect = [robot, table, link]
    kit.valid.side_effect = lambda path: path == "/World/robot/Geometry/head"
    renderer = MomanipSnapshotRenderer(config(robots=[ROBOT], objects=[PLATFORM]))
    assert kit.create.call_args_list[0].kwargs["usd_path"] == "/assets/robot.usd"
    assert kit.create.call_args_list[1].kwargs["usd_path"] is None
    asset = kit.geom.Xform.Define
    assert asset.call_args.args[1] == "/World/pf_table/AssetGeometry"
    refs = asset.return_value.GetPrim.return_value.GetReferences.return_value
    refs.AddReference.assert_called_once_with("/assets/table.usd")
    index = SimpleNamespace(
        prim_paths=["/World/robot", "/World/robot/head", "/World/pf_table", "/World/absent"],
        positions=np.zeros((4, 3)), orientations=np.tile([0., 1., 0., 0.], (4, 1)),
    )
    snapshot = SimpleNamespace(rigid_body_state_index=index)
    renderer.set_physics_snapshot(snapshot)
    kit.handle.assert_called_with(prim_path="/World/robot/Geometry/head")
    robot.set_world_pose.assert_not_called()
    np.testing.assert_equal(link.set_world_pose.call_args.kwargs["orientation"], [0, 0, 1, 0])
    index.orientations *= -1
    index.positions[2, 0] += 0.9e-6
    renderer.set_physics_snapshot(snapshot)
    table.set_world_pose.assert_called_once()
    index.positions[2, 0] += 0.9e-6
    renderer.set_physics_snapshot(snapshot)
    assert table.set_world_pose.call_count == 2
    link.set_world_pose.assert_called_once()
    renderer.set_physics_snapshot(SimpleNamespace(rigid_body_states=[
        SimpleNamespace(prim_path="/World/robot/head", **POSE),
    ]))
    np.testing.assert_equal(link.set_world_pose.call_args.kwargs["position"], [1., 2., 3.])
    with pytest.raises(ValueError, match="rigid-body"):
        renderer.set_physics_snapshot(SimpleNamespace())


def test_ghost_colliders_and_joints(kit):
    joint, mesh = Mock(), Mock()
    joint.IsA.return_value = True
    schemas = {kit.physics.CollisionAPI, kit.physics.MeshCollisionAPI,
               kit.physx.PhysxCollisionAPI, kit.physics.RigidBodyAPI}
    mesh.HasAPI.side_effect = schemas.__contains__
    mesh.RemoveAPI.side_effect = schemas.remove
    kit.usd.PrimRange.side_effect = [[joint], [mesh], [mesh]]
    RenderSimulator(config(robots=[ROBOT], objects=[PLATFORM]))
    joint.SetActive.assert_called_once_with(False)
    assert schemas == {kit.physics.RigidBodyAPI}
    kit.physics.RigidBodyAPI.return_value.GetRigidBodyEnabledAttr.return_value.Set.assert_called_once_with(False)


def test_rect_and_dome_light_replacement(kit):
    renderer = RenderSimulator(config(lights=[
        dict(prim_path="/World/sky", light=dict(type="dome", active=False, texture_file="sky.hdr")),
        dict(prim_path="/World/key", light=dict(type="rect", width=3., intensity=1200.)),
    ]))
    assert kit.create.call_args_list == [call("/World/sky", "DomeLight"), call("/World/key", "RectLight")]
    kit.geom.Imageable.return_value.MakeInvisible.assert_called_once_with()
    getattr(kit.attributes, "inputs:texture:file").Set.assert_called_once_with("sky.hdr")
    getattr(kit.attributes, "inputs:width").Set.assert_called_once_with(3.)
    getattr(kit.attributes, "inputs:intensity").Set.assert_called_with(1200.)
    renderer.remove_light("/World/key")
    assert set(renderer.lights) == {"/World/sky"}


def test_failure_closes_kit_preserving_error(kit, monkeypatch):
    report = Mock()
    monkeypatch.setattr("long_horizon_vla.common.kit_exit.exit_if_failed", report)
    kit.launch.return_value.close.side_effect = RuntimeError("close failed")
    with pytest.raises(ValueError, match="No USD asset"):
        RenderSimulator(config(objects=[dict(type="mesh", prim_path="/World/missing", **POSE)]))
    kit.launch.return_value.close.assert_called_once_with()
    assert isinstance(report.call_args.args[0], ValueError)
