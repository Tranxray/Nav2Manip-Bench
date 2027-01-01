"""JSON scene records and simulator options used by the G1 benchmark.

Scene files and episode metadata share the same representation. Preserve
authored asset paths and application-specific info dictionaries verbatim.
The benchmark asset binder resolves paths before constructing the scene.
"""

from __future__ import annotations

from copy import deepcopy
from enum import StrEnum
import json
from pathlib import Path

import numpy as np

from .commands import JointState
from .records import Record, new_id


class InteractionType(StrEnum):
    DYNAMIC = "dynamic"
    KINEMATIC = "kinematic"
    BASE_FIXED = "base_fixed"
    STATIC = "static"
    GHOST = "ghost"
    RENDER_ONLY = "render_only"
    INVISIBLE = "invisible"


class _Options(Record):
    """Keep unknown metadata fields while converting known nested records."""

    _defaults = {}

    def __init__(self, **values):
        for key, value in (deepcopy(self._defaults) | values).items():
            if key.startswith("_") or hasattr(type(self), key):
                raise ValueError(f"Invalid {type(self).__name__} field: {key}")
            setattr(self, key, value)


def _entity(values, kind):
    path = values.get("prim_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"Missing {kind} prim_path")
    uid = values.get("uuid") or new_id()
    values.update(uuid=uid, name=values.get("name") or f"{kind}_{uid}")
    for key, length in (("position", 3), ("translation", 3), ("scale", 3),
                        ("orientation", 4), ("rotation", 4)):
        if values.get(key) is not None:
            value = np.array(values[key], dtype=float)
            if value.shape != (length,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} for {path}")
            values[key] = value
    return values


class ObjectConfig(_Options):
    _defaults = dict(
        type="mesh", usd_path=None, obj_path=None, mjcf_path=None, urdf_path=None,
        position=None, orientation=None, translation=None, rotation=None,
        scale=[1., 1., 1.], interaction_type="dynamic", gravity_compensation=None,
        visible=True, semantic_label=None, semantic_type="class", attributes=None,
        visual_material=None, info=None,
    )

    def __init__(self, **values):
        super().__init__(**_entity(values, values.get("type", self._defaults["type"])))
        self.interaction_type = InteractionType(self.interaction_type)
        if isinstance(getattr(self, "initial_joint_state", None), dict):
            self.initial_joint_state = JointState(**self.initial_joint_state)


class MeshConfig(ObjectConfig):
    _defaults = dict(ObjectConfig._defaults, collision_type="convex_decomposition")


class RobotConfig(MeshConfig):
    _defaults = dict(MeshConfig._defaults, type="articulation", initial_joint_state=None,
                     srdf_path=None, actuators=None, default_joint_position_duration=0.004,
                     default_joint_position_interpolation="none")


class CuboidConfig(ObjectConfig):
    _defaults = dict(ObjectConfig._defaults, type="cuboid", size=1., color=[0.5, 0.5, 0.5])


class SensorConfig(_Options):
    """Camera calibration. K, distortion and projection settings come from the bundle."""

    _defaults = dict(
        frequency=30., width=640, height=480, fx=None, fy=None, cx=None, cy=None,
        distortion_model=None, distortion_coefficients=None, pixel_size=0.02,
        f_stop=0., focus_distance=0., projection_type="pinhole", clipping_range=[0.1, 15.],
        horizontal_fov=None, vertical_fov=None, diagonal_fov=None,
    )


class TaobaoTeleRgbSensorConfig(SensorConfig):
    """Calibration of the optional third-person camera, separate from policy cameras."""

    _defaults = dict(
        SensorConfig._defaults, fx=328.1441021902765, fy=328.35625575547493,
        cx=334.20459638730296, cy=256.2106227587468,
        distortion_model="fisheye_rational_polynomial",
        distortion_coefficients=[
            12.029037323742996, 14.99792566030082, -0.000433609946653566,
            -0.00015883038622668312, -0.846870061589365, 12.080256018880311,
            14.930336211420737, 0.07965253308388849, 0., 0., 0., 0., 0., 0.,
        ],
        pixel_size=0.003, projection_type="fisheyePolynomial", clipping_range=[0.05, 15.],
        horizontal_fov=88.56020250291559, vertical_fov=72.32714246825783,
        diagonal_fov=101.25365271162845,
    )


class RgbCameraConfig(_Options):
    _defaults = dict(
        type="rgb_camera", info=None, position=None, orientation=None, translation=None,
        rotation=None, camera_axes="world", parent_entity_name=None, render_width=None,
        render_height=None, viewport_name=None, tf_parent_name=None, tf_self_name=None,
    )

    def __init__(self, *, sensor_config, **values):
        super().__init__(**_entity(values, "rgb_camera"))
        self.sensor_config = SensorConfig.model_validate(sensor_config)


class _Light(_Options):
    _defaults = dict(
        active=True, translation=[0., 0., 0.], rotation=[0., 0., 0.], color=[1., 1., 1.],
        intensity=1., color_temperature=6500., enable_color_temperature=True,
        exposure=0., diffuse=1., specular=1., normalize=False, texture_file=None,
    )


class RectLight(_Light):
    _defaults = dict(_Light._defaults, type="rect", width=1., height=1.)


class DomeLight(_Light):
    _defaults = dict(_Light._defaults, type="dome", texture_format="automatic")


class LightConfig(_Options):
    _defaults = dict(info=None)

    def __init__(self, *, light, **values):
        super().__init__(**_entity(values, "light"))
        if isinstance(light, dict):
            cls = {"rect": RectLight, "dome": DomeLight}.get(light.get("type"), _Light)
            light = cls(**light)
        self.light = light


class SceneConfig(_Options):
    _collections = ("robots", "objects", "sensors", "lights", "ground_planes", "materials")
    _defaults = dict(description=None, info=None)

    def __init__(self, **values):
        uid = values.get("uuid") or new_id()
        values.update(uuid=uid, name=values.get("name") or f"scene_{uid}")
        super().__init__(**values)
        classes = {"robots": RobotConfig, "lights": LightConfig}
        for key in self._collections:
            result = []
            for item in values.get(key, []) or []:
                if isinstance(item, dict):
                    cls = classes.get(key, _Options)
                    if key == "objects":
                        cls = {"mesh": MeshConfig, "cuboid": CuboidConfig}.get(item.get("type"), ObjectConfig)
                    elif key == "sensors" and item.get("type") == "rgb_camera":
                        cls = RgbCameraConfig
                    item = cls(**item)
                if not isinstance(item, Record):
                    raise ValueError(f"Invalid {key} entry")
                result.append(item)
            setattr(self, key, result)

    @classmethod
    def load_from_file(cls, path):
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def export_to_file(self, path):
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def get_obj_by_name(self, name):
        return [obj for obj in self.objects if obj.name == name]

    def del_obj_by_name(self, name):
        self.objects = [obj for obj in self.objects if obj.name != name]

    def add_obj(self, obj):
        self.objects.append(obj)

    def merge(self, other):
        result = self.model_copy(deep=True)
        result.uuid = new_id()
        result.name = f"{self.name}_merged_{other.name}"
        result.description = " | ".join(filter(None, [self.description, other.description])) or None
        for key in self._collections:
            getattr(result, key).extend(deepcopy(getattr(other, key)))
        return result


class IsaacSimConfig(_Options):
    _defaults = dict(
        physics_hz=60, rendering_hz=60, width=1280, height=720, headless=False,
        sync_loads=True, renderer="RayTracedLighting", active_gpu=0, physics_gpu=0,
        multi_gpu=True, max_gpu_count=None, hide_ui=False, gpu_dynamics=True,
        gamepad_camera_control=False, extra=None, extra_args=None, experience=None,
        enabled_extensions={"omni.kit.debug.vscode": False},
    )


class MujocoConfig(_Options):
    _defaults = dict(
        timestep=0.001, gravity="0 0 -9.81", density=0., impratio=20., viscosity=2e-5,
        integrator="implicitfast", cone="elliptic", jacobian="auto", solver="Newton",
        iterations=100, tolerance=1e-8, noslip_iterations=0, noslip_tolerance=1e-6,
        headless=False, realtime_sync=True, realtime_factor=1.,
    )

    def __init__(self, *, compiler_config=None, size_config=None, **options):
        super().__init__(**options)
        defaults = dict(strippath=False, meshdir="meshes/", angle="radian", autolimits=True,
                        boundmass=1e-12, boundinertia=1e-12, discardvisual=False, fusestatic=False,
                        eulerseq="zyx", inertiagrouprange="0 5")
        self.compiler_config = _Options(**(defaults | (compiler_config or {})))
        self.size_config = _Options(**({"memory": "-1"} | (size_config or {})))


class _SimulatorConfig(_Options):
    def __init__(self, *, scene_config=None, **options):
        super().__init__(**options)
        self.scene_config = SceneConfig.model_validate(scene_config or {})


class PhysicsSimulatorConfig(_SimulatorConfig):
    _defaults = dict(fast_scene=True)

    def __init__(self, *, mujoco_config=None, **options):
        super().__init__(**options)
        self.mujoco_config = MujocoConfig.model_validate(mujoco_config or {})


class RenderSimulatorConfig(_SimulatorConfig):
    _defaults = dict(fast_load=False)

    def __init__(self, *, isaac_sim_config=None, **options):
        super().__init__(**options)
        self.isaac_sim_config = IsaacSimConfig.model_validate(isaac_sim_config or {})
