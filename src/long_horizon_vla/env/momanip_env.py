from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import numpy as np
from long_horizon_vla.runtime.commands import AgentCommand
from long_horizon_vla.runtime.events import EventManager
from long_horizon_vla.runtime.loop import EvaluationLoop
from long_horizon_vla.runtime.task import EvaluationTask, PhysicsSnapshot
from long_horizon_vla.common.quaternion import wxyz_to_xyzw
from long_horizon_vla.runtime.scene_config import (
    CuboidConfig,
    InteractionType,
    MeshConfig,
    ObjectConfig,
    PhysicsSimulatorConfig,
    RgbCameraConfig,
    RenderSimulatorConfig,
    SceneConfig,
    TaobaoTeleRgbSensorConfig,
)

from long_horizon_vla.common.momanip_galbot_assets import (
    PLANNING_SELF_COLLISION_LINK_IGNORE_PAIRS,
    apply_momanip_galbot_asset_profile,
    get_momanip_galbot_asset_profile,
)
from long_horizon_vla.common.path import STORAGE_ROOT
from long_horizon_vla.env.momanip_physics import MomanipMujocoSimulator
from long_horizon_vla.task.momanip import (
    DEFAULT_INTERACTIVE_OBJECT_NAMES,
    MOMANIP_FOCUS_OBJECT_NAME,
    MOMANIP_SCENE_CONFIG_PATH,
)


def _ensure_loguru_tag() -> None:
    try:
        from loguru import logger as loguru_logger

        loguru_logger.configure(extra={"tag": Path(__file__).stem})
    except Exception:
        pass


_ensure_loguru_tag()


_MUJOCO_TIMESTEP = 0.0005


def _resolve_galbot_urdf_mesh_path(
    urdf_path: Path,
    filename: str,
) -> str:
    """Resolve both official package-root and legacy URDF-local mesh layouts."""

    relative = str(filename)
    package_prefix = "package://galbot_one_golf_description/"
    if relative.startswith(package_prefix):
        relative = relative[len(package_prefix) :]
    candidate = Path(relative).expanduser()
    if candidate.is_absolute():
        return candidate.as_posix()

    # The pinned official description stores ``meshes/`` beside ``urdf/``.
    # The legacy Momanip description stores it inside ``urdf/``.  Prefer the
    # official ROS-package interpretation, then fall back only when the file is
    # actually present in the legacy layout.
    roots = (urdf_path.parent.parent, urdf_path.parent)
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.is_file():
            return resolved.as_posix()
    return (roots[0] / candidate).resolve().as_posix()


def _load_galbot_planning_urdf(path: str | Path):
    """Load a Galbot URDF across official and legacy mesh layouts."""
    from functools import lru_cache
    import yourdfpy

    urdf_path = Path(path).expanduser().resolve()

    @lru_cache(maxsize=128)
    def filename_handler(*, fname: str) -> str:
        return _resolve_galbot_urdf_mesh_path(urdf_path, fname)

    try:
        return yourdfpy.URDF.load(
            urdf_path.as_posix(), filename_handler=filename_handler
        )
    finally:
        # yourdfpy may retain the handler. Keep metadata caching confined to
        # this load, including unsuccessful loads; never retain mesh payloads.
        filename_handler.cache_clear()


class MomanipScene:
    """Robot, scene and collision behavior shared by evaluation and video recording."""

    robot_prim_path = "/World/robot"
    fail_on_self_collision = True
    # Training data: a utils.momanip_chassis_cylinder.ClosedLoop
    # set per episode drives the ghost VLN prefix as the sliding cylinder.
    # None (the default) leaves step() as before.
    chassis_cylinder_closed_loop = None

    def __init__(
        self,
        config_path: str | Path = MOMANIP_SCENE_CONFIG_PATH,
        control_dt: float = 0.025,
        *,
        task: EvaluationTask | None = None,
        viewer_dt: float = 0.04,
        add_teleop_sensor: bool = True,
        add_third_person_sensor: bool = False,
        render_dt: float | None = None,
        render_config: RenderSimulatorConfig | None = None,
        record_dt: float | None = None,
        record_root: Path | None = None,
        run_id: str | None = None,
        event_manager: EventManager | None = None,
        render_num_steps: int = 1,
        headless: bool = True,
        setup_pyroki_robot: bool = False,
        focus_object_name: str = MOMANIP_FOCUS_OBJECT_NAME,
        with_box: bool = False,
        load_gaussian_splatting: bool = False,
        interactive_object_names: list[str] | None = None,
        fail_on_self_collision: bool = True,
        monitor_self_collision: bool | None = None,
        self_collision_model: type | None = None,
    ) -> None:
        # Runtime-only collision-mask snapshot used by VLN ghost navigation.
        # Keep it on the environment because it owns the live MuJoCo model;
        # planners should not need to know how robot MJCF names are prefixed.
        self._robot_collision_snapshot: dict[str, Any] | None = None
        self.self_collision_checker = None
        self.fail_on_self_collision = bool(fail_on_self_collision)
        # Non-failing evaluation should not pay for per-substep diagnostics
        # unless explicitly requested. This does not change physical contacts.
        self.monitor_self_collision = (
            self.fail_on_self_collision
            if monitor_self_collision is None
            else bool(monitor_self_collision)
        )


        self._ghost_joint_lock: dict[str, Any] | None = None
        # Pick assets are compiled as dynamic bodies so any one of them can be
        # selected at reset.  Inactive candidates must not keep simulating in
        # their offstage parking area: a large pool of overlapping/free-falling
        # bodies can make MuJoCo numerically unstable and reset all mjData back
        # to qpos0.  Cache each candidate's model-level physics state so reset
        # can leave only the episode's selected assets active.
        self._candidate_physics_snapshots: dict[str, dict[str, Any]] = {}
        self._candidate_physics_model_token: int | None = None
        self._candidate_body_children_model_token: int | None = None
        self._candidate_body_children: list[list[int]] = []
        self.add_teleop_sensor = add_teleop_sensor
        if render_dt is not None:
            self.add_teleop_sensor = True

        self.scene_config_path = Path(config_path)
        scene_config = SceneConfig.load_from_file(self.scene_config_path)
        galbot_profile = apply_momanip_galbot_asset_profile(scene_config)
        leg_pd_profile = os.environ.get("MOMANIP_LEG_PD_PROFILE", "asset")
        if leg_pd_profile != "asset":
            scene_config.info = dict(scene_config.info or {}, momanip_leg_pd_profile=leg_pd_profile)
        if self.add_teleop_sensor:
            sensors = SceneConfig.load_from_file(galbot_profile.require_sensor_config_path())
            replacement_names = {sensor.name for sensor in sensors.sensors}
            scene_config.sensors = [
                sensor
                for sensor in scene_config.sensors
                if sensor.name not in replacement_names
            ]
            scene_config = scene_config.merge(sensors)
        if add_third_person_sensor and not any(
            sensor.name == "third_view_rgb_camera"
            for sensor in scene_config.sensors
        ):
            scene_config.sensors.append(
                RgbCameraConfig(
                    name="third_view_rgb_camera",
                    prim_path=(
                        Path(self.robot_prim_path)
                        / "base_link"
                        / "third_view_rgb_camera"
                    ).as_posix(),
                    translation=[-1.0, 0.5, 2.0],
                    rotation=[-0.21736, 0.32169, 0.76359, -0.51595],
                    camera_axes="usd",
                    sensor_config=TaobaoTeleRgbSensorConfig(),
                )
            )

        self.focus_object_name = focus_object_name
        focus_objects = scene_config.get_obj_by_name(self.focus_object_name)
        if len(focus_objects) != 1:
            raise ValueError(
                f"Expected exactly one focus object named {self.focus_object_name!r}, "
                f"got {len(focus_objects)}"
            )
        self.focus_object_prim_path = focus_objects[0].prim_path

        if not load_gaussian_splatting:
            gaussian_object_names = [
                obj.name
                for obj in scene_config.objects
                if getattr(obj, "type", None) == "gaussian_splatting"
            ]
            for obj_name in gaussian_object_names:
                scene_config.del_obj_by_name(obj_name)

        self.with_box = with_box
        if not with_box:
            scene_config.del_obj_by_name("Box")

        extra_scene_objects = self._extra_scene_objects_from_task(task)
        for obj_config in extra_scene_objects:
            if not scene_config.get_obj_by_name(obj_config.name):
                scene_config.add_obj(obj_config)

        interactive_names = (
            set(interactive_object_names)
            if interactive_object_names
            else set(self._interactive_names_from_task(task))
        )
        interactive_names.add(self.focus_object_name)
        for obj in scene_config.objects:
            if obj.name not in interactive_names:
                obj.interaction_type = InteractionType.GHOST

        physics_config = PhysicsSimulatorConfig()
        physics_config.scene_config = scene_config
        physics_config.mujoco_config.timestep = _MUJOCO_TIMESTEP
        if headless:
            physics_config.mujoco_config.realtime_sync = False

        if render_config is None:
            render_config = RenderSimulatorConfig()
        render_config.scene_config = scene_config
        profile_extra_args = list(
            render_config.isaac_sim_config.extra_args or ()
        )
        render_config.isaac_sim_config.extra_args = [
            "--/rtx/raytracing/fractionalCutoutOpacity=true",
            "--/rtx/pathtracing/fractionalCutoutOpacity=true",
            *profile_extra_args,
            "--/log/level=error",
            "--/log/fileLogLevel=error",
            "--/log/outputStreamLevel=error",
        ]

        super().__init__(
            physics_config=physics_config,
            task=task,
            control_dt=control_dt,
            viewer_dt=viewer_dt,
            render_dt=render_dt,
            render_config=render_config,
            record_dt=record_dt,
            record_root=record_root,
            run_id=run_id,
            event_manager=event_manager,
            render_num_steps=render_num_steps,
            physics_backend="mujoco",
            headless=headless,
        )
        self.PhySimCls = MomanipMujocoSimulator
        self.self_collision_model = self_collision_model
        self.setup_pyroki_robot = setup_pyroki_robot
        if setup_pyroki_robot:
            self.init_pyroki_robot()

    def reset(
        self,
        seed: int | None = None,
        snapshot: PhysicsSnapshot | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # MuJoCo collision masks live on the model rather than in mjData, so a
        # normal simulator reset does not restore them. Never leak a ghost
        # episode into the next one.
        self.set_robot_collision_enabled(True)
        self.self_collision_checker = None
        simulator = getattr(self, "simulator", None)
        if simulator is not None and simulator.physics_callback_exists("momanip_self_collision"):
            simulator.remove_physics_callback("momanip_self_collision")
        super().reset(seed=seed, snapshot=snapshot)
        self._start_self_collision_monitor()
        self._latest_snapshot = self.simulator.get_physics_snapshot()
        observation = self.get_obs()
        info = self.get_info()
        if self.task is not None:
            info.update(self.task.task_info)
        return observation, info

    def _start_self_collision_monitor(self) -> None:
        if not self.monitor_self_collision:
            return
        from long_horizon_vla.task.momanip.self_collision import SelfCollisionChecker
        sim = self._require_simulator()
        robot = sim.get_robot(self.robot_prim_path)
        model, data = sim.model._model, sim.data._data
        self.self_collision_checker = SelfCollisionChecker(
            model, data, sim.model.body_name2id(robot.root_body_name),
            joint_addresses=robot._joint_qpos_address,
            gripper_coupling=robot._gripper_module_joint_coupling,
            structural_body_aliases=get_momanip_galbot_asset_profile().structural_body_aliases,
        )
        sim.add_physics_callback("momanip_self_collision", self._monitor_self_collision, priority=1.)
        self._monitor_self_collision()

    def _monitor_self_collision(self) -> None:
        checker = self.self_collision_checker
        if checker is None:
            return
        try:
            checker.check_runtime()
        except Exception as exc:
            checker.failure = {"reason": "self_collision:monitor_error", "error": str(exc)}
        if self.task is not None:
            self.task.task_info["self_collision_safety"] = checker.summary()
            self.task.task_info["self_collision_detected"] = checker.failure is not None
            self.task.task_info["fail_on_self_collision"] = self.fail_on_self_collision
            if checker.failure is not None:
                metadata = getattr(getattr(self, "_latest_action", None), "metadata", None) or {}
                checker.failure.setdefault("phase", metadata.get("phase", "reset"))
            if checker.failure is not None and self.fail_on_self_collision:
                self.task.task_info.update(
                    self_collision_failed=True, quality_control_failed=True,
                    quality_control_failure_reason="self_collision",
                    failure_reason="self_collision",
                )
                if getattr(self, "_self_collision_stepping", False):
                    from long_horizon_vla.task.momanip.self_collision import SelfCollisionStop
                    raise SelfCollisionStop("self_collision:physics_margin_violated")

    def step(
        self, action: Any = None
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        from long_horizon_vla.task.momanip.self_collision import SelfCollisionStop
        self._self_collision_stepping = True
        try:
            if self.fail_on_self_collision and self.self_collision_checker is not None and self.self_collision_checker.failure is not None:
                raise SelfCollisionStop("self_collision:unsafe_initial_state")
            closed_loop = self.chassis_cylinder_closed_loop
            if closed_loop is not None:
                action = closed_loop.command(action)
                if closed_loop.failure is not None:
                    self.task.task_info["failure_reason"] = closed_loop.failure
                    raise SelfCollisionStop(closed_loop.failure)  # ends the episode as a self-collision stop does
            result = super().step(action)
        except SelfCollisionStop:
            self._latest_snapshot = self.simulator.get_physics_snapshot()
            info = self.get_info()
            info.update(self.task.task_info)
            result = (self.get_obs(), -1., False, True, info)
        finally:
            self._self_collision_stepping = False
        return result

    def close(self):
        self._clear_ghost_joint_lock()
        super().close()

    @staticmethod
    def _interactive_names_from_task(task: EvaluationTask | None) -> list[str]:
        names = set(DEFAULT_INTERACTIVE_OBJECT_NAMES)
        config = getattr(task, "config", None)
        for spec in [*(getattr(config, "object_specs", []) or []),
                     *(getattr(config, "external_object_specs", []) or [])]:
            names.add(str(spec.prim_path).rsplit("/", 1)[-1])
        for surface in getattr(config, "furniture_surfaces", []) or []:
            names.add(str(surface.prim_path).rsplit("/", 1)[-1])
        return sorted(names)

    @staticmethod
    def _extra_scene_objects_from_task(
        task: EvaluationTask | None,
    ) -> list[ObjectConfig]:
        configs: list[ObjectConfig] = []
        task_config = getattr(task, "config", None)
        object_specs = [
            *(getattr(task_config, "object_specs", []) or []),
            *(getattr(task_config, "external_object_specs", []) or []),
        ]
        for index, spec in enumerate(object_specs):
            usd_path = getattr(spec, "usd_path", None)
            mjcf_path = getattr(spec, "mjcf_path", None)
            if not usd_path and not mjcf_path:
                continue

            prim_path = str(spec.prim_path)
            name = prim_path.rsplit("/", 1)[-1]
            x_offset = 100.0 + 0.35 * (index % 32)
            y_offset = 100.0 + 0.35 * (index // 32)
            configs.append(
                MeshConfig(
                    prim_path=prim_path,
                    name=name,
                    uuid=getattr(spec, "asset_uuid", None),
                    usd_path=usd_path,
                    mjcf_path=mjcf_path,
                    position=[x_offset, y_offset, 0.5],
                    orientation=[0.0, 0.0, 0.0, 1.0],
                    scale=[1.0, 1.0, 1.0],
                    interaction_type=InteractionType.DYNAMIC,
                    semantic_label=str(getattr(spec, "category", "object")),
                    info={
                        "momanip_object_id": str(getattr(spec, "object_id", name)),
                        "source": str(getattr(spec, "source", "")),
                        "asset_config_path": getattr(spec, "asset_config_path", None),
                    },
                )
            )
        platform_offset = len(configs)
        for index, spec in enumerate(getattr(task_config, "platform_specs", []) or []):
            if getattr(spec, "scene_existing", False):
                continue
            usd_path = getattr(spec, "usd_path", None)
            mjcf_path = getattr(spec, "mjcf_path", None)
            if not usd_path and not mjcf_path:
                continue

            prim_path = str(spec.prim_path)
            name = prim_path.rsplit("/", 1)[-1]
            offstage_idx = platform_offset + index
            x_offset = 120.0 + 0.6 * (offstage_idx % 16)
            y_offset = 120.0 + 0.6 * (offstage_idx // 16)
            configs.append(
                MeshConfig(
                    prim_path=prim_path,
                    name=name,
                    uuid=getattr(spec, "scene_uuid", None)
                    or getattr(spec, "asset_uuid", None),
                    usd_path=usd_path,
                    mjcf_path=mjcf_path,
                    position=[x_offset, y_offset, 0.5],
                    orientation=[0.0, 0.0, 0.0, 1.0],
                    scale=[1.0, 1.0, 1.0],
                    interaction_type=InteractionType.DYNAMIC,
                    semantic_label="placement_platform",
                    info={
                        "momanip_platform_id": str(
                            getattr(spec, "platform_id", name)
                        ),
                        "source": str(getattr(spec, "source", "")),
                        "asset_config_path": getattr(spec, "asset_config_path", None),
                    },
                )
            )
        return configs

    def build_scene(self, simulator: MomanipMujocoSimulator) -> None:
        if hasattr(simulator, "add_mocap"):
            self._debug_mocap_name = "cube_1_mocap"
            simulator.add_mocap(
                name=self._debug_mocap_name,
                position=[-0.3, 0.0, 1.0],
                orientation=[0, 0, 0, 1],
                geom_type="box",
                geom_size=(0.01, 0.01, 0.01),
                rgba=(1.0, 0.0, 0.0, 0.6),
            )
            return

        simulator.add_object(
            CuboidConfig(
                prim_path="/World/cube_1",
                position=[-0.3, 0.3, 0.0],
                orientation=[0, 0, 0, 1],
                scale=[0.01, 0.01, 0.01],
                color=[1.0, 0.0, 0.0],
                interaction_type=InteractionType.STATIC,
            )
        )

    def get_debug_cube_pose(self) -> tuple[list[float], list[float]]:
        simulator = self._require_simulator()
        mocap_name = getattr(self, "_debug_mocap_name", None)
        if mocap_name and getattr(simulator, "data", None) is not None:
            position = simulator.data.get_mocap_pos(mocap_name)
            quat_wxyz = simulator.data.get_mocap_quat(mocap_name)
            quat_xyzw = wxyz_to_xyzw(np.asarray(quat_wxyz, dtype=float))
            return list(position), list(quat_xyzw)

        cube = simulator.get_object("/World/cube_1")
        position, orientation = cube.get_world_pose()
        return list(position), list(orientation)

    def init_pyroki_robot(self) -> None:
        import pyroki as pk

        urdf = _load_galbot_planning_urdf(
            STORAGE_ROOT / "sn_assets" / self.scene_config.robots[0].urdf_path
        )
        self.plan_robot = pk.Robot.from_urdf(urdf)
        profile = get_momanip_galbot_asset_profile()
        sphere_urdf = _load_galbot_planning_urdf(profile.sphere_urdf_path)
        from long_horizon_vla.solver.sphere_self_collision import SelfCollisionSpheres

        model = self.self_collision_model or SelfCollisionSpheres
        self.plan_robot_coll = model.from_urdf(
            sphere_urdf, self.plan_robot,
            ignore_pairs=(
                *PLANNING_SELF_COLLISION_LINK_IGNORE_PAIRS,
                *profile.planning_self_collision_ignore_pairs,
            ),
        )

    def apply_action(self, action: AgentCommand | None) -> None:
        if action is None:
            return

        simulator = self._require_simulator()
        command = action.command
        lock_non_chassis_joints = bool(
            action.metadata.get("lock_non_chassis_joints", False)
        )
        kinematic_chassis_pose = bool(
            action.metadata.get("kinematic_chassis_pose", False)
        )
        substep_ghost_lock = lock_non_chassis_joints and bool(
            action.metadata.get("ghost_substep_joint_lock", False)
        )
        if not substep_ghost_lock:
            self._clear_ghost_joint_lock()
        for joint_state in command.get("joint_states", []):
            articulation = simulator.get_object(
                joint_state.prim_path
            )
            # Ghost navigation is intentionally kinematic for every joint
            # except the three chassis joints.  Immediate writes also zero the
            # corresponding qvel/qacc, making this a real lock instead of a PD
            # target. A substep lock below also prevents subsequent physics
            # integration from displacing this pose.
            articulation.set_joint_state(
                joint_state,
                immediate=lock_non_chassis_joints,
            )

        for rigid_body_state in command.get("rigid_body_states", []):
            if rigid_body_state.prim_path != self.robot_prim_path:
                continue
            articulation = simulator.get_object(
                rigid_body_state.prim_path
            )
            if rigid_body_state.name != articulation.CHASSIS_BODY_NAME:
                continue
            robot = simulator.get_robot(self.robot_prim_path)
            if kinematic_chassis_pose:
                # Ghost navigation is collision-free by construction.  Move
                # all three planar base DOFs kinematically in the same action
                # as the locked upper body instead of running a velocity/PID
                # tracker underneath it.  Mixing those two execution models
                # excites the leg chain and causes head-camera bobbing.
                robot.stop_chassis_pose_tracking()
                quat_xyzw = np.asarray(
                    rigid_body_state.orientation, dtype=float
                )
                qx, qy, qz, qw = quat_xyzw
                yaw = float(
                    np.arctan2(
                        2.0 * (qw * qz + qx * qy),
                        1.0 - 2.0 * (qy * qy + qz * qz),
                    )
                )
                articulation.set_joint_positions(
                    [
                        float(rigid_body_state.position[0]),
                        float(rigid_body_state.position[1]),
                        yaw,
                    ],
                    joint_names=list(robot._chassis_joint_names),
                    immediate=True,
                )
            else:
                robot.set_chassis_pose(
                    [*rigid_body_state.position, *rigid_body_state.orientation]
                )

        gripper_widths = command.get("gripper_widths", {})
        right_width = gripper_widths.get(
            "right_gripper", command.get("right_gripper_width")
        )
        left_width = gripper_widths.get(
            "left_gripper", command.get("left_gripper_width")
        )
        if right_width is None and left_width is None:
            if substep_ghost_lock:
                self._update_ghost_joint_lock(kinematic_chassis_pose)
            return

        robot = simulator.get_robot(self.robot_prim_path)
        if right_width is not None:
            robot.set_gripper_width("right_gripper", float(right_width))
        if left_width is not None:
            robot.set_gripper_width("left_gripper", float(left_width))
        if substep_ghost_lock:
            self._update_ghost_joint_lock(kinematic_chassis_pose)

    def _clear_ghost_joint_lock(self) -> None:
        lock = getattr(self, "_ghost_joint_lock", None)
        if lock is None:
            return
        for name in lock["callback_names"]:
            lock["simulator"].remove_physics_callback(name)
        self._ghost_joint_lock = None

    def _update_ghost_joint_lock(self, include_chassis: bool) -> None:
        """Project the commanded ghost pose before AND after every mj_step.

        A single immediate joint write only lasts until the next integration
        step. During ghost navigation, the robot is kinematic while the rest
        of the scene continues simulating normally. Base targets are refreshed
        on each control action, so projection does not stop commanded motion.
        """
        simulator = self._require_simulator()
        robot = simulator.get_robot(self.robot_prim_path)
        names = [name for name in robot.get_joint_names()
                 if include_chassis or name not in robot._chassis_joint_names]
        qpos_ids = np.asarray(robot.get_joint_indexes(names), dtype=int)
        dof_ids = np.asarray([robot.get_joint_dof_index(name) for name in names], dtype=int)
        if not len(names) or np.any(qpos_ids < 0) or np.any(dof_ids < 0):
            raise RuntimeError("Ghost lock requires valid robot joint addresses")
        data = getattr(simulator.data, "_data", simulator.data)
        targets = np.asarray(data.qpos[qpos_ids]).copy()
        if not np.isfinite(targets).all():
            raise RuntimeError("Ghost lock received non-finite joint targets")
        lock = getattr(self, "_ghost_joint_lock", None)
        if lock is not None and lock["simulator"] is not simulator:
            self._clear_ghost_joint_lock()
            lock = None
        if lock is None:
            lock = {"simulator": simulator,
                    "callback_names": ("momanip_ghost_pre_step", "momanip_ghost_post_step")}
            self._ghost_joint_lock = lock
            def project() -> None:
                current = self._ghost_joint_lock
                if current is None:
                    return
                data.qpos[current["qpos_ids"]] = current["targets"]
                for field in ("qvel", "qacc", "qacc_warmstart"):
                    getattr(data, field)[current["dof_ids"]] = 0.0
            def project_and_forward() -> None:
                project()
                # Refresh body poses/cameras/contacts before snapshots or
                # observations can read the unprojected integration result.
                simulator.forward()
            simulator.add_physics_callback(lock["callback_names"][0], project, priority=-0.01)
            simulator.add_physics_callback(lock["callback_names"][1], project_and_forward, priority=0.01)
        lock.update(qpos_ids=qpos_ids, dof_ids=dof_ids, targets=targets)

    def configure_momanip_candidate_pool(
        self,
        *,
        candidate_prim_paths: list[str] | tuple[str, ...] | set[str],
        active_prim_paths: list[str] | tuple[str, ...] | set[str],
    ) -> dict[str, Any]:
        """Suspend every unselected dynamic asset in the Momanip pool.

        Collision masks and gravity compensation are model state, not mjData,
        so a normal simulator reset does not restore them.  The original values
        are cached once per compiled model and restored exactly for active
        candidates.  Inactive free joints also have all applied force and
        velocity state cleared, preventing an offstage pool from destabilising
        an otherwise unrelated episode.
        """

        simulator = self._require_simulator()
        model = simulator.model
        data = simulator.data
        raw_model = getattr(model, "_model", model)
        raw_data = getattr(data, "_data", data)
        model_token = id(raw_model)
        if self._candidate_physics_model_token != model_token:
            self._candidate_physics_snapshots.clear()
            self._candidate_physics_model_token = model_token
            self._candidate_body_children_model_token = None
            self._candidate_body_children = []

        candidates = {str(path) for path in candidate_prim_paths}
        active = {str(path) for path in active_prim_paths}
        unknown_active = active - candidates
        if unknown_active:
            raise ValueError(
                "active Momanip candidates are absent from the candidate pool: "
                f"{sorted(unknown_active)}"
            )

        changed = 0
        missing: list[str] = []
        for prim_path in sorted(candidates):
            try:
                obj = simulator.get_object(prim_path)
            except Exception:
                missing.append(prim_path)
                continue
            snapshot = self._candidate_physics_snapshots.get(prim_path)
            if snapshot is None:
                snapshot = self._candidate_physics_snapshot(
                    obj=obj,
                    model=model,
                    raw_model=raw_model,
                )
                self._candidate_physics_snapshots[prim_path] = snapshot
            self._apply_candidate_physics_state(
                snapshot=snapshot,
                enabled=prim_path in active,
                model=model,
                raw_data=raw_data,
            )
            changed += 1

        simulator.forward()
        return {
            "ok": not missing,
            "candidate_count": len(candidates),
            "active_count": len(active),
            "updated_count": changed,
            "missing_prim_paths": missing,
        }

    def _candidate_physics_snapshot(
        self,
        *,
        obj: Any,
        model: Any,
        raw_model: Any,
    ) -> dict[str, Any]:
        root_name = obj._resolve_prefixed_name(
            obj.logical_root_body_name,
            "body",
            strict=False,
        )
        if root_name is None:
            raise KeyError(f"candidate root body is unavailable: {obj.prim_path}")
        root_body_id = int(model.body_name2id(root_name))
        model_token = id(raw_model)
        if (
            getattr(self, "_candidate_body_children_model_token", None)
            != model_token
        ):
            parent_ids = np.asarray(raw_model.body_parentid, dtype=int)
            body_children: list[list[int]] = [
                [] for _ in range(int(raw_model.nbody))
            ]
            for body_id in range(1, int(raw_model.nbody)):
                parent_id = int(parent_ids[body_id])
                if 0 <= parent_id < len(body_children):
                    body_children[parent_id].append(int(body_id))
            self._candidate_body_children = body_children
            self._candidate_body_children_model_token = model_token

        body_ids: list[int] = []
        pending = [root_body_id]
        while pending:
            body_id = int(pending.pop())
            body_ids.append(body_id)
            pending.extend(self._candidate_body_children[body_id])
        body_id_array = np.asarray(body_ids, dtype=int)
        geom_ids = np.flatnonzero(
            np.isin(np.asarray(raw_model.geom_bodyid, dtype=int), body_id_array)
        )
        dof_ids = np.flatnonzero(
            np.isin(np.asarray(raw_model.dof_bodyid, dtype=int), body_id_array)
        )
        return {
            "body_ids": body_id_array,
            "geom_ids": geom_ids,
            "dof_ids": dof_ids,
            "contype": np.asarray(raw_model.geom_contype[geom_ids]).copy(),
            "conaffinity": np.asarray(
                raw_model.geom_conaffinity[geom_ids]
            ).copy(),
            "gravcomp": np.asarray(raw_model.body_gravcomp[body_id_array]).copy(),
        }

    @staticmethod
    def _apply_candidate_physics_state(
        *,
        snapshot: dict[str, Any],
        enabled: bool,
        model: Any,
        raw_data: Any,
    ) -> None:
        raw_model = getattr(model, "_model", model)
        body_ids = np.asarray(snapshot["body_ids"], dtype=int)
        geom_ids = np.asarray(snapshot["geom_ids"], dtype=int)
        dof_ids = np.asarray(snapshot["dof_ids"], dtype=int)
        if enabled:
            raw_model.geom_contype[geom_ids] = snapshot["contype"]
            raw_model.geom_conaffinity[geom_ids] = snapshot["conaffinity"]
            raw_model.body_gravcomp[body_ids] = snapshot["gravcomp"]
        else:
            raw_model.geom_contype[geom_ids] = 0
            raw_model.geom_conaffinity[geom_ids] = 0
            raw_model.body_gravcomp[body_ids] = 1.0

        from long_horizon_vla.env.momanip_physics import configure_candidate_sleep
        configure_candidate_sleep(raw_model, body_ids, enabled)

        # A candidate changing role must never inherit velocity/force from a
        # previous episode (or from its former offstage overlap).
        raw_data.qvel[dof_ids] = 0.0
        raw_data.qacc[dof_ids] = 0.0
        raw_data.qfrc_applied[dof_ids] = 0.0
        raw_data.xfrc_applied[body_ids] = 0.0

    def set_robot_collision_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable/disable every MuJoCo geom owned by the robot.

        The original ``contype`` and ``conaffinity`` arrays are cached and
        restored exactly.  Visual geometry is unaffected, so ghost navigation
        can still be rendered while physics contacts are suppressed.
        """
        if enabled:
            self._clear_ghost_joint_lock()
        simulator = getattr(self, "simulator", None)
        if simulator is None or getattr(simulator, "model", None) is None:
            return {"ok": False, "reason": "simulator_unavailable"}

        model = simulator.model
        raw_model = getattr(model, "_model", model)
        model_token = id(raw_model)
        snapshot = self._robot_collision_snapshot
        if enabled:
            if snapshot is None:
                return {"ok": True, "enabled": True, "changed": False}
            if int(snapshot.get("model_token", -1)) != model_token:
                self._robot_collision_snapshot = None
                return {
                    "ok": False,
                    "enabled": True,
                    "changed": False,
                    "reason": "mujoco_model_changed",
                }
            geom_ids = np.asarray(snapshot["geom_ids"], dtype=int)
            model.geom_contype[geom_ids] = np.asarray(
                snapshot["contype"], dtype=model.geom_contype.dtype
            )
            model.geom_conaffinity[geom_ids] = np.asarray(
                snapshot["conaffinity"], dtype=model.geom_conaffinity.dtype
            )
            self._robot_collision_snapshot = None
            simulator.forward()
            return {
                "ok": True,
                "enabled": True,
                "changed": True,
                "geom_count": int(len(geom_ids)),
            }

        if snapshot is not None:
            if int(snapshot.get("model_token", -1)) == model_token:
                return {
                    "ok": True,
                    "enabled": False,
                    "changed": False,
                    "geom_count": int(len(snapshot["geom_ids"])),
                }
            self._robot_collision_snapshot = None

        robot = simulator.get_robot(self.robot_prim_path)
        try:
            root_body_id = int(model.body_name2id(robot.root_body_name))
        except (AttributeError, KeyError, TypeError, ValueError):
            return {"ok": False, "reason": "robot_bodies_not_found"}
        if root_body_id <= 0:
            return {"ok": False, "reason": "invalid_robot_root_body"}
        # Enumerate the compiled subtree, not only named XML elements. MuJoCo
        # can retain anonymous child bodies (notably gripper collision meshes)
        # that are absent from the articulation's name mapping. Missing those
        # bodies leaves real contacts active during supposedly ghost motion.
        parents = np.asarray(model.body_parentid, dtype=int)
        body_ids = {root_body_id}
        frontier = [root_body_id]
        while frontier:
            parent = frontier.pop()
            for child in np.flatnonzero(parents == parent):
                child = int(child)
                if child not in body_ids:
                    body_ids.add(child)
                    frontier.append(child)

        geom_body_ids = np.asarray(model.geom_bodyid, dtype=int)
        geom_ids = np.flatnonzero(
            np.isin(geom_body_ids, np.asarray(sorted(body_ids), dtype=int))
        )
        if geom_ids.size == 0:
            return {"ok": False, "reason": "robot_geoms_not_found"}
        self._robot_collision_snapshot = {
            "model_token": model_token,
            "geom_ids": geom_ids.copy(),
            "contype": np.asarray(model.geom_contype[geom_ids]).copy(),
            "conaffinity": np.asarray(model.geom_conaffinity[geom_ids]).copy(),
        }
        model.geom_contype[geom_ids] = 0
        model.geom_conaffinity[geom_ids] = 0
        simulator.forward()
        return {
            "ok": True,
            "enabled": False,
            "changed": True,
            "geom_count": int(len(geom_ids)),
        }

    @staticmethod
    def _contact_prim_pair(contact: Any) -> tuple[str | None, str | None] | None:
        """Extract the two contact participants across supported backends."""
        for first, second in (
            ("prim_path1", "prim_path2"),
            ("prim1", "prim2"),
            ("object1_prim_path", "object2_prim_path"),
        ):
            left = getattr(contact, first, None)
            right = getattr(contact, second, None)
            if left or right:
                return (
                    str(left) if left is not None else None,
                    str(right) if right is not None else None,
                )
        left = getattr(contact, "body1_name", None) or getattr(
            contact, "body1", None
        )
        right = getattr(contact, "body2_name", None) or getattr(
            contact, "body2", None
        )
        if left or right:
            return (
                str(left) if left is not None else None,
                str(right) if right is not None else None,
            )
        return None

    @staticmethod
    def _prim_is_within(prim: str, root: str) -> bool:
        return (
            prim == root
            or prim.startswith(f"{root}/")
            or prim.startswith(f"{root}_")
        )

    def robot_scene_collision_audit(self) -> dict[str, Any]:
        """Return any unsafe robot/scene contact after ghost materialization.

        Ground, robot self-contact, and the selected target/distractor contacts
        are not scene-overlap failures. This matches the collection planner's
        materialization safety contract while keeping the check available to
        policy-driven evaluation.
        """
        simulator = getattr(self, "simulator", None)
        if simulator is None:
            return {
                "ok": False,
                "colliding": None,
                "reason": "simulator_unavailable",
                "collision_pair": None,
            }
        try:
            contacts = list(simulator.get_contacts())
        except Exception as error:
            return {
                "ok": False,
                "colliding": None,
                "reason": "contact_query_failed",
                "error": f"{type(error).__name__}: {error}",
                "collision_pair": None,
            }

        robot_prim = str(self.robot_prim_path)
        task = getattr(self, "task", None)
        allowed_roots = {
            str(value)
            for value in (
                getattr(self, "focus_object_prim_path", None),
                getattr(task, "_target_prim_path", None),
                getattr(task, "_distractor_prim_path", None),
            )
            if value
        }
        allowed_roots.update(
            str(placement.spec.prim_path)
            for placement in getattr(task, "_clutter_object_placements", ())
        )
        ground_roots = ("/World/ground_plane", "/World/GroundPlane")
        checked_pairs = 0
        for contact in contacts:
            pair = self._contact_prim_pair(contact)
            if pair is None:
                continue
            robot_present = any(
                prim is not None and self._prim_is_within(prim, robot_prim)
                for prim in pair
            )
            if not robot_present:
                continue
            checked_pairs += 1
            for prim in pair:
                if prim is None or self._prim_is_within(prim, robot_prim):
                    continue
                if any(self._prim_is_within(prim, root) for root in ground_roots):
                    continue
                if any(self._prim_is_within(prim, root) for root in allowed_roots):
                    continue
                return {
                    "ok": True,
                    "colliding": True,
                    "reason": "unsafe_robot_scene_overlap",
                    "collision_pair": list(pair),
                    "contact_count": len(contacts),
                    "checked_robot_contact_count": checked_pairs,
                }
        return {
            "ok": True,
            "colliding": False,
            "reason": None,
            "collision_pair": None,
            "contact_count": len(contacts),
            "checked_robot_contact_count": checked_pairs,
        }

    def materialize_robot_collision_safely(self) -> dict[str, Any]:
        """Restore robot contacts only when the current ghost pose is safe."""
        enable_result = self.set_robot_collision_enabled(True)
        if not isinstance(enable_result, dict) or enable_result.get("ok") is not True:
            return {
                "ok": False,
                "enabled": False,
                "safe": False,
                "reason": "failed_to_enable_robot_collision",
                "enable_result": enable_result,
                "collision_audit": None,
                "rollback_result": None,
            }
        collision_audit = self.robot_scene_collision_audit()
        if (
            collision_audit.get("ok") is True
            and collision_audit.get("colliding") is False
        ):
            return {
                **enable_result,
                "ok": True,
                "enabled": True,
                "safe": True,
                "reason": None,
                "collision_audit": collision_audit,
                "rollback_result": None,
            }

        rollback_result = self.set_robot_collision_enabled(False)
        rollback_ok = bool(
            isinstance(rollback_result, dict)
            and rollback_result.get("ok") is True
            and rollback_result.get("enabled") is False
        )
        return {
            "ok": False,
            "enabled": not rollback_ok,
            "safe": False,
            "reason": (
                "unsafe_robot_scene_overlap"
                if collision_audit.get("colliding") is True
                else "collision_safety_check_failed"
            ),
            "collision_pair": collision_audit.get("collision_pair"),
            "enable_result": enable_result,
            "collision_audit": collision_audit,
            "rollback_result": rollback_result,
        }

    def get_obs(self) -> dict[str, Any]:
        return {"snapshot": self.get_snapshot()}

    def get_info(self) -> dict[str, Any]:
        base_info = super().get_info()
        robot_world_pose = self.simulator.get_object(
            self.robot_prim_path
        ).get_world_pose()
        focus_object_world_pose = self.simulator.get_object(
            self.focus_object_prim_path
        ).get_world_pose()
        base_info.update(
            {
                "env": self,
                "robot_prim_path": self.robot_prim_path,
                "focus_object_name": self.focus_object_name,
                "focus_object_prim_path": self.focus_object_prim_path,
                "robot_world_pose": robot_world_pose,
                "focus_object_world_pose": focus_object_world_pose,
            }
        )
        base_info["self_collision_checker"] = self.self_collision_checker
        if self.setup_pyroki_robot:
            base_info.update(
                {"planning": self.plan_robot, "self_collision": self.plan_robot_coll}
            )
        return base_info

    def get_state(self) -> dict[str, Any]:
        robot_world_pose = self.simulator.get_object(
            self.robot_prim_path
        ).get_world_pose()
        focus_object_world_pose = self.simulator.get_object(
            self.focus_object_prim_path
        ).get_world_pose()
        return {
            "snapshot": self.get_snapshot(),
            "robot_prim_path": self.robot_prim_path,
            "focus_object_name": self.focus_object_name,
            "focus_object_prim_path": self.focus_object_prim_path,
            "robot_world_pose": robot_world_pose,
            "focus_object_world_pose": focus_object_world_pose,
        }


class MomanipSceneEnv(MomanipScene, EvaluationLoop):
    """Unrecorded policy evaluation and headless certificate replay."""

    def _scene_config_for_render(self, scene):
        from copy import deepcopy

        view = deepcopy(scene)
        for entity in [*view.objects, *view.robots]:
            entity.interaction_type = InteractionType.GHOST
        return view

    def _prepare_renderer(self):
        from long_horizon_vla.runtime.isaac_renderer import RenderSimulator

        self.renderer = RenderSimulator(self.render_config)
        self.renderer.initialize()


__all__ = ["MomanipSceneEnv"]
