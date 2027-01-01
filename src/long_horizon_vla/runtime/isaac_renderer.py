"""Isaac Sim display for the benchmark's externally simulated USD scenes.

Kit owns the process and loads its Python extensions during SimulationApp
startup. Keep this module importable on scoring and non-rendering workers.
"""
from __future__ import annotations

from contextlib import suppress
from threading import RLock

import numpy as np

from long_horizon_vla.common.quaternion import xyzw_to_wxyz


def _pose(config):
    """Return the position keyword and values for an Isaac pose call."""
    xyz, quat = getattr(config, "position", None), getattr(config, "orientation", None)
    offset, rotation = getattr(config, "translation", None), getattr(config, "rotation", None)
    if offset is None and rotation is None and xyz is not None and quat is not None:
        return {"position": np.asarray(xyz), "orientation": xyzw_to_wxyz(quat)}
    if xyz is None and quat is None and offset is not None and rotation is not None:
        return {"translation": np.asarray(offset), "orientation": xyzw_to_wxyz(rotation)}
    raise ValueError(f"Expected one complete local or world pose for {config.prim_path}")


class _RgbSensor:
    """Isaac camera plus the calibration applied when the stage is ready."""

    def __init__(self, world, config):
        from isaacsim.sensors.camera import Camera

        self.camera_axes = config.camera_axes
        self.prim_path = config.prim_path
        c = config.sensor_config
        width, height = c.width, c.height
        self._projection = None
        if c.projection_type == "pinholeOpenCV":
            distortion = list(c.distortion_coefficients or ())
            if len(distortion) > 12:
                raise ValueError("Isaac accepts up to 12 OpenCV pinhole coefficients")
            self._projection = dict(
                fx=float(c.fx), fy=float(c.fy), cx=float(c.cx), cy=float(c.cy),
                pinhole=distortion + [0.0] * (12 - len(distortion)),
            )
        elif c.projection_type != "pinhole":
            raise ValueError(f"Unsupported camera projection {c.projection_type!r}")

        pose = _pose(config)
        self.camera = camera = Camera(
            prim_path=config.prim_path, name=config.name, frequency=c.frequency,
            resolution=(int(config.render_width or width), int(config.render_height or height)),
        )
        set_pose = camera.set_local_pose if "translation" in pose else camera.set_world_pose
        set_pose(**pose, camera_axes=self.camera_axes)
        world.scene.add(camera)
        world.reset()
        camera.initialize()
        camera.add_instance_segmentation_to_frame(init_params={"colorize": True})

        pitch = c.pixel_size
        camera.set_focal_length((pitch * c.fx + pitch * c.fy) / 2)
        camera.set_focus_distance(c.focus_distance)
        camera.set_lens_aperture(100.0 * c.f_stop)
        # Isaac setters use stage units. The USD aperture offsets use tenths.
        for axis, size, center in (("horizontal", width, c.cx), ("vertical", height, c.cy)):
            getattr(camera, f"set_{axis}_aperture")(pitch * size)
            offset = pitch * (center - size / 2) * 10.0
            camera.prim.GetAttribute(f"{axis}ApertureOffset").Set(float(offset))
        camera.set_clipping_range(*c.clipping_range)
        camera.set_projection_type("pinhole")

    def finalize_projection(self):
        # Kit can discard the distortion schema during World.reset().
        if self._projection is not None:
            self.camera.set_opencv_pinhole_properties(**self._projection)
            self._projection = None

    def get_data(self):
        rgb = self.camera.get_rgb()
        if rgb is None:
            return None
        frame = np.asarray(rgb.numpy() if hasattr(rgb, "numpy") else rgb)
        return frame if frame.size else None

    get_rgb = get_data

    def get_segmentation(self):
        return self.camera.get_current_frame().get("instance_segmentation")


def _make_world(options):
    import carb
    from isaacsim.core.api import World
    from isaacsim.core.utils import prims

    settings = carb.settings.get_settings()
    for key, value in (options.extra or {}).items():
        settings.set(key, value)
    if options.headless:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
    settings.set("persistent/app/omniverse/gamepadCameraControl", options.gamepad_camera_control)
    if options.rendering_hz is not None:
        settings.set("/app/runLoops/main/rateLimitEnabled", True)
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=None if options.physics_hz is None else 1 / options.physics_hz,
        rendering_dt=None if options.rendering_hz is None else 1 / options.rendering_hz,
    )
    world.stage.SetDefaultPrim(prims.define_prim(prim_path="/World"))
    if options.gpu_dynamics:
        context = world.get_physics_context()
        context.enable_gpu_dynamics(True)
        context.set_broadphase_type("GPU")
    return world


def _visibility(prim, visible):
    from pxr import UsdGeom

    image = UsdGeom.Imageable(prim)
    if visible:
        image.MakeVisible()
    else:
        image.MakeInvisible()


def _make_light(config):
    from isaacsim.core.utils import prims
    from pxr import Gf
    from scipy.spatial.transform import Rotation

    light = config.light
    kind = {"dome": "DomeLight", "rect": "RectLight"}[light.type]
    prim = prims.create_prim(config.prim_path, kind)
    _visibility(prim, light.active)
    if light.translation is not None and light.rotation is not None:
        q = Rotation.from_euler("xyz", light.rotation).as_quat()
        prim.GetAttribute("xformOp:translate").Set(tuple(light.translation))
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(*xyzw_to_wxyz(q).tolist()))

    values = {
        key: getattr(light, key, None)
        for key in ("intensity", "exposure", "diffuse", "specular", "width", "height")
    }
    if light.color is not None:
        values["color"] = tuple(light.color)
    if light.enable_color_temperature:
        values.update(enableColorTemperature=True, colorTemperature=light.color_temperature)
    if light.texture_file:
        values["texture:file"] = light.texture_file
    if getattr(light, "texture_format", None):
        values["texture:format"] = light.texture_format
    for key, value in values.items():
        if value is not None:
            prim.GetAttribute(f"inputs:{key}").Set(value)
    return prim


def _freeze_bodies(root, *, robot=False):
    """Keep the renderer from integrating bodies driven by recorded poses."""
    from pxr import PhysxSchema, Usd, UsdPhysics as physics

    parts = Usd.PrimRange(root)
    # Changing joint activity during traversal can invalidate a USD iterator.
    for part in list(parts) if robot else parts:
        if robot:
            if part.IsA(physics.Joint):
                part.SetActive(False)
                continue
            if part.HasAPI(physics.ArticulationRootAPI):
                part.RemoveAPI(physics.ArticulationRootAPI)
                if part.HasAPI(PhysxSchema.PhysxArticulationAPI):
                    part.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            if part.GetTypeName() != "Xform":
                continue
        if part.HasAPI(physics.RigidBodyAPI):
            physics.RigidBodyAPI(part).GetRigidBodyEnabledAttr().Set(False)


def _strip_colliders(root):
    # Disabled colliders can still cause PhysX to cook triangle meshes.
    from pxr import PhysxSchema, Usd, UsdPhysics as physics

    schemas = (getattr(PhysxSchema, "PhysxCollisionAPI", None),
               getattr(physics, "MeshCollisionAPI", None), physics.CollisionAPI)
    for part in Usd.PrimRange(root):
        if not part.HasAPI(physics.CollisionAPI):
            continue
        physics.CollisionAPI(part).GetCollisionEnabledAttr().Set(False)
        for schema in schemas:
            if schema is not None and part.HasAPI(schema):
                part.RemoveAPI(schema)
        if part.HasAPI(physics.CollisionAPI):
            raise RuntimeError(f"Collision still active on {part.GetPath()}")


def _reference_asset(config, *, robot=False):
    from isaacsim.core.prims import SingleXFormPrim
    from isaacsim.core.utils import prims
    from pxr import UsdGeom

    path = config.prim_path
    if not config.usd_path:
        raise ValueError(f"No USD asset specified for {path}")
    platform = (config.info or {}).get("momanip_platform_id")
    root = prims.create_prim(
        prim_path=path, usd_path=None if platform else str(config.usd_path),
        scale=config.scale, attributes=config.attributes,
        semantic_type=config.semantic_type, semantic_label=config.semantic_label,
        **_pose(config),
    )
    if platform:
        # The asset's authored transform is already baked into the platform
        # geometry in MuJoCo. Put it below the node that receives world poses.
        asset = UsdGeom.Xform.Define(root.GetStage(), f"{path}/AssetGeometry")
        asset.GetPrim().GetReferences().AddReference(str(config.usd_path))
    handle = SingleXFormPrim(prim_path=path)
    _freeze_bodies(root, robot=robot)
    if not robot:
        _strip_colliders(root)
    _visibility(root, config.visible is not False)
    return handle


class RenderSimulator:
    """Own one Kit application and its pose-driven benchmark stage."""

    def __init__(self, config):
        from isaacsim import SimulationApp

        self.config = config
        self.lock = RLock()
        self.sensors = {}
        self.lights = {}
        self.ground_planes = {}
        self._objects = {}
        self._robots = {}
        self._handles = {}
        self._last_poses = {}
        self._ready = False
        options = config.isaac_sim_config
        from long_horizon_vla.common.kit_experience import prepare

        launch = options.model_dump(exclude_none=True)
        self._experience_dir = prepare(launch)
        self.simulator = None
        try:
            self.simulator = SimulationApp(launch)
        except BaseException:
            self._cleanup_experience()
            raise
        try:
            self.world = _make_world(options)
            if config.scene_config is not None:
                self._load_scene(config.scene_config)
            self.world.reset()
        except BaseException as error:
            # SimulationApp.close() can terminate Kit 5.1 with status zero.
            # Report setup failures while the original traceback is still live.
            from long_horizon_vla.common.kit_exit import exit_if_failed

            exit_if_failed(error)
            with suppress(Exception):
                self.close()
            raise

    def _load_scene(self, scene):
        if scene.ground_planes or scene.materials:
            raise ValueError("Evaluation scenes require ground and materials authored inside USD")
        for light in scene.lights:
            self.add_light(light)
        # Camera paths are relative to mounts inside the robot's USD hierarchy.
        for robot in scene.robots:
            self._robots[robot.prim_path] = _reference_asset(robot, robot=True)
        for sensor in scene.sensors:
            self.add_sensor(sensor)
        for obj in scene.objects:
            self.add_object(obj)

    def initialize(self):
        with self.lock:
            for entry in self.sensors.values():
                entry["instance"].finalize_projection()
            self._ready = True

    def add_object(self, config):
        path = config.prim_path
        self._objects[path] = {"config": config, "instance": _reference_asset(config)}
        self._handles.pop(path, None)
        if not self.config.fast_load:
            self.world.reset()
        return path

    # Native replay can replace the root reference after stage construction.
    def _disable_rigid_body_physics(self, path):
        _freeze_bodies(self.world.stage.GetPrimAtPath(path))

    def _disable_collision_physics(self, path):
        _strip_colliders(self.world.stage.GetPrimAtPath(path))

    def _enable_visibility(self, path):
        _visibility(self.world.stage.GetPrimAtPath(path), True)

    def remove_object(self, path):
        self.world.stage.RemovePrim(path)
        del self._objects[path]
        self._handles.pop(path, None)
        self._last_poses.pop(path, None)

    def add_sensor(self, sensor_config):
        if sensor_config.type != "rgb_camera":
            raise ValueError(f"Expected an RGB camera at {sensor_config.prim_path}")
        sensor = _RgbSensor(self.world, sensor_config)
        self.sensors[sensor.prim_path] = {"config": sensor_config, "instance": sensor}
        if self._ready:
            sensor.finalize_projection()
        return sensor.prim_path

    def remove_sensor(self, path):
        self.world.scene.remove_object(self.sensors[path]["config"].name)
        self.world.stage.RemovePrim(path)
        del self.sensors[path]

    def get_sensor(self, path):
        return self.sensors[path]["instance"]

    def add_light(self, config):
        self.lights[config.prim_path] = {"config": config, "instance": _make_light(config)}
        return config.prim_path

    def get_light(self, path):
        return self.lights.get(path)

    def remove_light(self, path):
        self.world.stage.RemovePrim(path)
        del self.lights[path]

    def _resolve_robot_link_prim_path(self, path):
        from long_horizon_vla.app.render.momanip.robot_link_paths import resolve_robot_link_path
        from pxr import Usd

        stage = self.world.stage

        def children(root):
            return (str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(root)))

        return resolve_robot_link_path(
            path, self._robots, lambda p: stage.GetPrimAtPath(p).IsValid(), children,
        )

    def _resolve_rigid_prim_handle(self, prim_path):
        if prim_path not in self._handles:
            handle = None
            if prim_path in self._objects:
                handle = self._objects[prim_path]["instance"]
            elif "pf_" not in prim_path and any(
                prim_path.startswith(root + "/") for root in self._robots
            ):
                path = self._resolve_robot_link_prim_path(prim_path)
                if path is not None:
                    from isaacsim.core.prims import SingleXFormPrim

                    handle = SingleXFormPrim(prim_path=path)
            self._handles[prim_path] = handle
        return self._handles[prim_path]

    def set_physics_snapshot(self, snapshot):
        with self.lock:
            index = getattr(snapshot, "rigid_body_state_index", None)
            if index is not None and len(index.prim_paths):
                for path, xyz, quat in zip(index.prim_paths, index.positions, index.orientations,
                                           strict=True):
                    self._apply_pose(path, xyz, quat, indexed=True)
                return
            states = getattr(snapshot, "rigid_body_states", None)
            if not states:
                raise ValueError("Expected a rigid-body snapshot")
            self._last_poses.clear()
            for state in states:
                self._apply_pose(state.prim_path, state.position, state.orientation, indexed=False)

    def _apply_pose(self, path, xyz, quat, *, indexed):
        handle = self._resolve_rigid_prim_handle(path)
        if handle is None:
            # The physical scene includes invisible controls and unselected assets.
            return
        position = np.asarray(xyz, dtype=float)
        orientation = xyzw_to_wxyz(np.asarray(quat, dtype=float))
        previous = self._last_poses.get(path)
        if previous is not None:
            p, q = previous
            # Both signs represent the same orientation. Compare against the
            # last pose sent to USD so sub-tolerance motion can accumulate.
            if np.linalg.norm(position - p) <= 1e-6 and (
                np.linalg.norm(orientation - q) <= 1e-6
                or np.linalg.norm(orientation + q) <= 1e-6
            ):
                return
        handle.set_world_pose(position=position, orientation=orientation)
        if indexed:
            self._last_poses[path] = (position.copy(), orientation.copy())

    def step(self, num_steps=1, render=True, physics=True):
        with self.lock:
            if physics:
                for _ in range(num_steps):
                    self.world.step(render=render)
            elif render:
                from omni.replicator.core import orchestrator

                for _ in range(num_steps):
                    orchestrator.step(rt_subframes=1, pause_timeline=False)

    def _cleanup_experience(self):
        if self._experience_dir is not None:
            self._experience_dir.cleanup()
            self._experience_dir = None

    def close(self):
        with self.lock:
            # Kit may terminate the process inside app.close().
            self._cleanup_experience()
            if self.simulator is None:
                return
            app, self.simulator = self.simulator, None
            self._handles.clear()
            self._last_poses.clear()
            self.sensors.clear()
            self.lights.clear()
            self._objects.clear()
            self._robots.clear()
            app.close()
