"""Scene composition checks with synthetic XML, independent of a MuJoCo installation."""
from types import SimpleNamespace

import numpy as np
import pytest

from long_horizon_vla.runtime.mjcf import Scene
from long_horizon_vla.runtime.scene_config import PhysicsSimulatorConfig


def fixture_scene(tmp_path):
    robot = tmp_path / "arm.xml"
    robot.write_text("""<mujoco>
        <default><default class="pad"><geom group="3" friction="1 0.1 0.01"/></default></default>
        <worldbody><body name="link" childclass="pad">
            <joint name="bend"/><geom name="g" group="4"/>
            <body name="tip"><geom name="pad"/></body></body></worldbody>
        <actuator><position name="drive" joint="bend"/></actuator></mujoco>""")
    item = tmp_path / "object.xml"
    item.write_text("""<mujoco>
        <compiler meshdir="mesh"/>
        <asset><mesh name="shared" file="../object.stl"/></asset>
        <worldbody><body name="link"><geom mesh="shared"/></body></worldbody>
        </mujoco>""")
    return PhysicsSimulatorConfig(scene_config=dict(
        name="fixtures",
        robots=[dict(prim_path="/World/g1", mjcf_path=str(robot), gravity_compensation="1")],
        objects=[dict(prim_path="/World/" + name, type="mesh", mjcf_path=str(item),
                      interaction_type=kind, position=[1, 2, 3], orientation=[0, 0, 1, 0])
                 for name, kind in (("table", "static"), ("cup", "dynamic"), ("fruit", "dynamic"))],
    ))


def test_independent_asset_names_and_inherited_contacts(tmp_path):
    root = Scene(fixture_scene(tmp_path)).root
    pad = root.find(".//geom[@name='/World/g1/tip/pad']")
    assert pad is None  # MJCF uses one symbol table per prim, independent of nesting.
    assert root.find(".//geom[@name='/World/g1/pad']").get("group") == "3"
    override = root.find(".//geom[@name='/World/g1/g']")
    assert override.get("friction") == "1 0.1 0.01"
    assert override.get("group") == "4"
    assert root.find("actuator/position").get("joint") == "/World/g1/bend"
    assert root.find(".//joint").get("actuatorgravcomp") == "true"
    assert {j.get("name") for j in root.findall(".//joint[@type='free']")} == {
        "/World/cup/freejoint", "/World/fruit/freejoint"}
    assert {m.get("file") for m in root.findall("asset/mesh")} == {str(tmp_path / "object.stl")}
    for name in ("table", "fruit", "cup"):
        body = root.find(f"worldbody/body[@name='/World/{name}']")
        np.testing.assert_array_equal(np.fromstring(body.get("quat"), sep=" "), [0, 0, 0, 1])
        assert body.find(".//geom").get("mesh") == f"/World/{name}/shared"


def test_ros_optical_frame_and_fov(tmp_path):
    config = fixture_scene(tmp_path)
    config.scene_config.sensors.append(SimpleNamespace(
        prim_path="/World/g1/Geometry/link/rgb", name="rgb", camera_axes="ros",
        sensor_config=SimpleNamespace(fy=240, height=480, width=640),
        translation=[1, 0, 0], rotation=[0, 0, 0, 1],
    ))
    camera = Scene(config).root.find(".//body[@name='/World/g1/link']/body[camera]")
    np.testing.assert_array_equal(np.fromstring(camera.get("quat"), sep=" "), [0, 1, 0, 0])
    assert float(camera.find("camera").get("fovy")) == pytest.approx(90)
    assert camera.find("camera").get("resolution") == "640 480"


def test_external_includes_are_rejected(tmp_path):
    config = fixture_scene(tmp_path)
    (tmp_path / "arm.xml").write_text('<mujoco><include file="outside.xml"/></mujoco>')
    with pytest.raises(ValueError, match="self-contained"):
        Scene(config)
