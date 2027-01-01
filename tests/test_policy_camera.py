"""Optical and lifecycle checks with a synthetic raster, no OpenGL context."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from long_horizon_vla.runtime.camera_projection import PROJECTION_KEY, prepare_camera
from long_horizon_vla.runtime.policy_camera import PolicyCamera

ROBOT = "/World/robot"
HEAD = "observation.rgbs.camera_front_head_left_rgb"
WRIST = "observation.rgbs.camera_right_wrist"


def _sensor(key, mount, width, height, distortion=None):
    name = key.rsplit(".", 1)[-1]
    output = {
        "width": width, "height": height, "fx": 4, "fy": 4, "cx": 1.4, "cy": 0.9,
        "distortion_model": "Inverse Brown Conrady" if distortion else "plumb_bob",
        "distortion_coefficients": distortion or [0] * 5,
    }
    return {
        "name": name, "camera_axes": "ros", "type": "rgb_camera",
        "prim_path": f"{ROBOT}/Geometry/link/{mount}/{name}",
        "translation": [1, 0, 0], "rotation": [0, 0, 0, 1],
        "sensor_config": {"clipping_range": [0.1, 15]},
        "info": {PROJECTION_KEY: "native_raster_v1", "momanip_native_output": output},
    }


@pytest.fixture
def scene(monkeypatch):
    mounts = {f"{ROBOT}/head_mount": 0, f"{ROBOT}/wrist_mount": 1}
    model = NS(
        vis=NS(global_=NS(offwidth=1, offheight=2)), ngeom=10200,
        body=lambda path: NS(id=mounts[path]),
    )
    data = NS(
        xpos=np.array([[1., 2., 3.], [4., 5., 6.]]),
        xmat=np.array([[0, -1, 0, 1, 0, 0, 0, 0, 1], np.eye(3).ravel()]),
    )
    sensors = [
        _sensor(HEAD, "head_mount", 6, 4),
        _sensor(WRIST, "wrist_mount", 4, 2, [-0.05, 0.05, 0.001, 0, -0.019]),
    ]
    sensors[1]["rotation"] = [0, np.sqrt(0.5), 0, np.sqrt(0.5)]
    renders = []

    class FakeRenderer:
        def __init__(self, model, height, width, max_geom):
            assert width == model.vis.global_.offwidth
            assert height == model.vis.global_.offheight
            assert max_geom > model.ngeom
            self.height, self.width = height, width
            lamp = NS(headlight=True, pos=np.empty(3), dir=np.empty(3),
                      ambient=np.empty(3), diffuse=np.empty(3))
            self.scene = NS(nlight=1, lights=[lamp], camera=[
                NS(pos=np.empty(3), forward=np.empty(3), up=np.empty(3)) for _ in range(2)
            ])
            self.scene.geoms = [NS(rgba=np.array([.5, .5, .5, a])) for a in (0., .4, 1.)]
            self.scene.ngeom = 3
            self.view_count = self.closed = self.updates = 0
            self.views = []
            renders.append(self)

        def update_scene(self, current_data):
            assert current_data is data
            self.updates += 1

        def render(self):
            assert [g.rgba[3] for g in self.scene.geoms] == [0., 1., 1.]
            left, right = self.scene.camera
            np.testing.assert_array_equal(self.scene.lights[0].pos, left.pos)
            np.testing.assert_array_equal(self.scene.lights[0].dir, left.forward)
            for key in vars(left):
                np.testing.assert_array_equal(getattr(left, key), getattr(right, key))
            self.views.append(NS(**{k: np.copy(v) for k, v in vars(left).items()}))
            self.view_count += 1
            y, x = np.indices((self.height, self.width))
            return np.stack([x, y, np.full_like(y, self.view_count)], -1).astype(np.uint8)

        def close(self):
            self.closed += 1

    monkeypatch.setitem(sys.modules, "mujoco", NS(Renderer=FakeRenderer))
    return model, data, sensors, renders


def test_mount_transform_and_pixel_centres(scene):
    model, data, sensors, renders = scene
    camera = PolicyCamera(model, data, ROBOT, sensors, (HEAD, WRIST), None)
    assert vars(model.vis.global_) == {"offwidth": 1, "offheight": 2}
    images = camera.sample()
    renderer, = renders
    assert renderer.updates == 1
    head, wrist = renderer.views
    np.testing.assert_allclose(head.pos, [1, 3, 3])
    np.testing.assert_allclose(head.forward, [0, 0, 1])
    np.testing.assert_allclose(head.up, [1, 0, 0])
    np.testing.assert_allclose(wrist.pos, [5, 5, 6])
    np.testing.assert_allclose(wrist.forward, [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(wrist.up, [0, -1, 0])
    assert (head.frustum_near, head.frustum_far) == (0.1, 15)
    assert images[HEAD].shape == (4, 6, 3)
    assert images[WRIST].shape == (2, 4, 3)
    for image in images.values():
        assert image.flags.c_contiguous and image.dtype == np.uint8
    # The synthetic renderer encodes (column, row) in red and green.
    # Convert sample centres back into ROS normalized image coordinates.
    scale = (head.frustum_top - head.frustum_bottom) / renderer.height
    x = head.frustum_center + (images[HEAD][..., 0] + 0.5 - renderer.width / 2) * scale
    y = -head.frustum_top + (images[HEAD][..., 1] + 0.5) * scale
    v, u = np.indices((4, 6))
    np.testing.assert_allclose(x / head.frustum_near, (u - 1.4) / 4)
    np.testing.assert_allclose(y / head.frustum_near, (v - 0.9) / 4)

    data.xpos[0, 0] = 7
    camera.sample()
    assert renderer.views[2].pos[0] == 7
    camera.close()
    camera.close()
    assert renderer.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        camera.sample()


def test_resize(scene):
    model, data, sensors, renders = scene
    camera = PolicyCamera(model, data, ROBOT, sensors, [HEAD], (2, 3))
    image = camera.sample()[HEAD]
    assert image.shape == (2, 3, 3)
    np.testing.assert_array_equal(image[..., 0], [[9, 11, 13], [9, 11, 13]])
    np.testing.assert_array_equal(image[..., 1], [[9, 9, 9], [11, 11, 11]])
    camera.close()


def test_creation_failure_restores_framebuffer(scene, monkeypatch):
    model, data, sensors, _ = scene

    def fail(*args, **kwargs):
        raise RuntimeError("no GL context")

    monkeypatch.setattr(sys.modules["mujoco"], "Renderer", fail)
    with pytest.raises(RuntimeError, match="no GL"):
        PolicyCamera(model, data, ROBOT, sensors, [HEAD], None)
    assert vars(model.vis.global_) == {"offwidth": 1, "offheight": 2}


def test_no_images_and_invalid_calibration(scene):
    model, data, sensors, renders = scene
    camera = PolicyCamera(model, data, ROBOT, sensors, [], None)
    assert camera.sample() == {}
    camera.close()
    with pytest.raises(ValueError, match="Expected one sensor"):
        PolicyCamera(model, data, ROBOT, sensors, ["missing"], None)
    sensors[0]["camera_axes"] = "world"
    with pytest.raises(ValueError, match="ROS"):
        PolicyCamera(model, data, ROBOT, sensors, [HEAD], None)
    assert not renders
