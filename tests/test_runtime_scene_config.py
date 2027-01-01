"""Read, augment and reserialize benchmark scene records without any simulator."""

import json

import numpy as np
import pytest

from long_horizon_vla.runtime.scene_config import (
    DomeLight, InteractionType, MeshConfig, PhysicsSimulatorConfig, RectLight,
    RenderSimulatorConfig, RgbCameraConfig, SceneConfig,
)


def test_scene_merge_and_render_metadata_round_trip(tmp_path):
    source = tmp_path / "scene.json"
    source.write_text(json.dumps({
        "name": "room", "description": "Room", "info": {"solver": "fixed"},
        "objects": [{"name": "table", "prim_path": "/table", "type": "mesh",
                     "interaction_type": "static", "usd_path": "meshes/table.usd"}],
        "robots": [{"name": "robot", "prim_path": "/robot", "initial_joint_state": {
            "names": ["a", "b"], "positions": [0.1, 0.2]}}],
        "lights": [{"prim_path": "/sun", "light": {"type": "dome", "active": False}},
                   {"prim_path": "/lamp", "light": {"type": "rect", "intensity": 3000.}}],
    }))
    scene = SceneConfig.load_from_file(source)
    assert scene.get_obj_by_name("table")[0].interaction_type is InteractionType.STATIC
    assert isinstance(scene.lights[0].light, DomeLight) and not scene.lights[0].light.active
    assert isinstance(scene.lights[1].light, RectLight)
    assert scene.lights[1].light.intensity == 3000.
    assert scene.robots[0].initial_joint_state.positions.tolist() == [0.1, 0.2]
    sensor = {"name": "head", "type": "rgb_camera", "prim_path": "/robot/head",
              "info": {"momanip_native_output": {"width": 640}}, "camera_axes": "ros",
              "translation": [0., 0., 0.], "rotation": [0., 0., 0., 1.],
              "sensor_config": {"width": 640, "fx": 199.52823349721095,
                                "distortion_coefficients": [0., 0., 0., 0., 0.]}}
    merged = scene.merge(SceneConfig(name="cameras", sensors=[sensor]))
    assert merged.name == "room_merged_cameras" and merged.info == scene.info
    assert not scene.sensors and isinstance(merged.sensors[0], RgbCameraConfig)
    assert merged.sensors[0].sensor_config.fx == sensor["sensor_config"]["fx"]
    assert merged.sensors[0].info == sensor["info"]
    merged.sensors[0].translation += np.array([0., 0., 1.])
    merged.objects[0].interaction_type = InteractionType.GHOST
    merged.add_obj(MeshConfig(prim_path="/box", name="box"))
    merged.del_obj_by_name("table")
    assert scene.get_obj_by_name("table")[0].interaction_type is InteractionType.STATIC
    assert [o.name for o in merged.objects] == ["box"]
    render = RenderSimulatorConfig(scene_config=merged, isaac_sim_config={"headless": True})
    assert render.isaac_sim_config.headless and render.isaac_sim_config.physics_hz == 60
    raw = json.loads(render.model_dump_json())
    assert RenderSimulatorConfig.model_validate(raw).model_dump(mode="json") == raw
    assert raw["scene_config"]["sensors"][0]["translation"] == [0., 0., 1.]


def test_physics_overrides_and_distinct_defaults():
    cfg = PhysicsSimulatorConfig(mujoco_config={"timestep": 0.0005, "compiler_config": {"angle": "degree"}})
    assert cfg.mujoco_config.timestep == 0.0005
    assert cfg.mujoco_config.compiler_config.angle == "degree"
    assert cfg.mujoco_config.integrator == "implicitfast"
    assert PhysicsSimulatorConfig().mujoco_config.compiler_config.angle == "radian"
    cfg.scene_config.add_obj(MeshConfig(prim_path="/cube"))
    assert not PhysicsSimulatorConfig().scene_config.objects
    with pytest.raises(ValueError, match="orientation"):
        MeshConfig(prim_path="/bad", orientation=[0, 0, 0])
