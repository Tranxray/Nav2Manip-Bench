"""Diagnostic RGB observations from the MJB scene.

Calibration and image dimensions follow the policy contract. MuJoCo's scene
materials and lighting differ from the Isaac images used in published scores.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from .camera_projection import prepare_camera


def _resample(rgb, coordinates):
    """Bilinear RGB sampling in (row, column) order, replicating edge pixels."""
    out = np.empty((*coordinates.shape[1:], 3), dtype=np.uint8)
    for channel in range(3):
        map_coordinates(rgb[..., channel], coordinates, output=out[..., channel],
                        order=1, mode="nearest", prefilter=False)
    return out


def _resize_grid(source, target):
    if target is None or tuple(target) == tuple(source):
        return None
    if len(target) != 2 or min(target) <= 0:
        raise ValueError("Expected image_size=(height, width) with positive dimensions")
    axes = [
        (np.arange(m, dtype=float) + 0.5) * n / m - 0.5
        for n, m in zip(source, target, strict=True)
    ]
    return np.asarray(np.meshgrid(*axes, indexing="ij"), dtype=np.float32)


class _View:
    def __init__(self, model, robot, sensor, image_size):
        if sensor.get("camera_axes") != "ros" or sensor.get("type") != "rgb_camera":
            raise ValueError("Only calibrated ROS RGB cameras are supported")
        path = sensor["prim_path"]
        if not path.startswith(robot + "/") or not path.endswith("/" + sensor["name"]):
            raise ValueError(f"Camera path does not match robot and sensor: {path}")
        mount = path.split("/")[-2]
        self.body = model.body(f"{robot}/{mount}").id
        self.offset = np.asarray(sensor["translation"], dtype=float)
        self.orientation = Rotation.from_quat(sensor["rotation"]).as_matrix()
        if self.offset.shape != (3,) or not np.all(np.isfinite(self.offset)):
            raise ValueError(f"Invalid camera offset: {path}")

        config = SimpleNamespace(**sensor["sensor_config"])
        self.near, self.far = config.clipping_range
        if not (0 < self.near < self.far < np.inf):
            raise ValueError(f"Invalid clipping range: {path}")
        source, mapping = prepare_camera(SimpleNamespace(info=sensor["info"], sensor_config=config))
        if mapping is None:
            raise ValueError(f"Missing native camera calibration: {path}")
        self.calibration = source.sensor_config
        mx, my = mapping
        self.rays = np.stack((my, mx))
        self.resize = _resize_grid(my.shape, image_size)

    def place(self, data, scene, height, width):
        # ROS optical axes are right, down, forward. MuJoCo's two OpenGL
        # camera records describe the same monocular view in world space.
        parent = data.xmat[self.body].reshape(3, 3)
        position = data.xpos[self.body] + parent @ self.offset
        axes = parent @ self.orientation
        # The pinhole calibration uses edge coordinates (pixel 0 at 0.5).
        # Keep the top-left corner fixed on the common offscreen framebuffer.
        c = self.calibration
        scale = self.near / c.fx
        for eye in scene.camera:
            eye.pos[:] = position
            eye.forward[:] = axes[:, 2]
            eye.up[:] = -axes[:, 1]
            eye.orthographic = 0
            eye.frustum_near = self.near
            eye.frustum_far = self.far
            eye.frustum_center = (width / 2 - c.cx) * scale
            eye.frustum_top = c.cy * scale
            eye.frustum_bottom = (c.cy - height) * scale
        # update_scene positioned the headlight at the default free camera.
        # Move it with each optical frame. Use a neutral fill for untextured
        # collision meshes, without changing any light in the physics model.
        for i in range(scene.nlight):
            light = scene.lights[i]
            if light.headlight:
                light.pos[:] = position
                light.dir[:] = axes[:, 2]
                light.ambient[:] = 0.45
                light.diffuse[:] = 0.65


class PolicyCamera:
    """Render the requested camera keys once per policy observation."""

    def __init__(self, model, data, robot_prim_path, sensors, image_keys, image_size):
        self._renderer = None
        self._data = data
        self._views = {}
        for key in image_keys:
            name = key.rsplit(".", 1)[-1]
            matches = [sensor for sensor in sensors if sensor.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one sensor for {key}, found {len(matches)}")
            self._views[key] = _View(model, robot_prim_path, matches[0], image_size)
        if not self._views:
            return

        import mujoco

        self._height = max(view.calibration.height for view in self._views.values())
        self._width = max(view.calibration.width for view in self._views.values())
        # MuJoCo allocates this buffer at context creation. Keep model settings
        # unchanged between calls, including when context creation fails.
        visual = model.vis.global_
        old = visual.offwidth, visual.offheight
        try:
            visual.offwidth = max(self._width, old[0])
            visual.offheight = max(self._height, old[1])
            self._renderer = mujoco.Renderer(
                model, height=self._height, width=self._width,
                max_geom=max(10000, model.ngeom + 1000),
            )
        finally:
            visual.offwidth, visual.offheight = old

    def sample(self) -> dict[str, np.ndarray]:
        if not self._views:
            return {}
        renderer = self._renderer
        if renderer is None:
            raise RuntimeError("Camera renderer is closed")
        # Reuse the completed control step's transforms without stepping or
        # forwarding the simulator. Only the render scene's cameras change.
        renderer.update_scene(self._data)
        # Physics assets use translucent surfaces to expose collision
        # geometry in the viewer. Keep hidden meshes hidden and make
        # visible surfaces occlude objects behind them in policy frames.
        scene = renderer.scene
        for i in range(scene.ngeom):
            rgba = scene.geoms[i].rgba
            if 0 < rgba[3] < 1:
                rgba[3] = 1
        images = {}
        for key, view in self._views.items():
            view.place(self._data, renderer.scene, self._height, self._width)
            native = _resample(renderer.render(), view.rays)
            images[key] = native if view.resize is None else _resample(native, view.resize)
        return images

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
