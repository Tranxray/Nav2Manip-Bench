"""Problem world: the evaluator's own asset binding, task and restore path.

A problem is stored as a one-episode dataset in the form the closed-loop
evaluator reads (``ep_meta.json``, ``physics.h5``, a ``phase`` column whose
first non-settle frame is 0). The evaluator binds only that episode's assets,
builds ``MomanipPickV0_6Task`` with ``MomanipPickV06ClosedLoopEvalTaskConfig``
and restores the snapshot with ``first_non_settle``. The state it obtains is
the problem's initial state S0, and a certificate is one open-loop physical
execution of 40 Hz commands from S0 in this world, judged by the evaluator's
``eef_stable_hold`` implementation. Nothing here re-implements success.

Call ``bind`` before importing any ``long_horizon_vla.task`` module: the
evaluator selects its asset pools from the environment at import time.
"""
from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark.config import ROBOT_PROFILE
from long_horizon_vla.benchmark.replay_command import (
    EVAL_PHASE as EVAL_PHASE,
    PHYSICS_FLAGS as PHYSICS_FLAGS,
    changes_physics as changes_physics,
    cylinder_rules as cylinder_rules,
    eval_command as eval_command,
)
from long_horizon_vla.benchmark.violations import NativeViolationMonitor

EPISODE_INDEX = 0


def read_metadata(dataset_root: Path) -> dict[str, Any]:
    import json
    path = Path(dataset_root) / "extras" / f"episode_{EPISODE_INDEX:06d}" / "ep_meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def bind(dataset_root: Path, *, bundle: Path, runtime: Path, scene: str,
         robot: str = ROBOT_PROFILE, split: str | None = None,
         external_n3_assets_root: Path | None = None) -> dict[str, Any]:
    """The evaluator's asset binding (tools/run_momanip_model_eval.py).

    ``split``: the benchmark split (defaults to unseen)."""
    from long_horizon_vla.benchmark.config import asset_split_name
    from long_horizon_vla.utils.momanip_eval_assets import bind_assets

    metadata = read_metadata(dataset_root)
    external = metadata.get("external_n3")
    if external:
        from long_horizon_vla.utils.momanip_n3_assets import verify_descriptor
        verify_descriptor(external)
        if external_n3_assets_root and Path(external_n3_assets_root).resolve() != Path(external["root"]).resolve():
            raise ValueError("N3 supplement differs from frozen problem")
        external_n3_assets_root = Path(external["root"])
    assets = asset_split_name(split)
    return bind_assets(bundle=Path(bundle), runtime=Path(runtime), scene=scene,
                       object_split=assets, platform_split=assets,
                       metadata=[metadata],
                       dataset_root=Path(dataset_root), robot=robot,
                       external_n3_assets_root=external_n3_assets_root)


@dataclass
class EvalWorld:
    env: Any
    task: Any
    controller: Any
    episode: Any
    binding: dict[str, Any]
    eval_args: dict[str, Any]


def eval_arguments(binding: dict[str, Any], *, seed: int, max_steps: int) -> argparse.Namespace:
    """Evaluator arguments that shape the task (MANIFEST_DEFAULTS values)."""
    from long_horizon_vla.utils.momanip_eval_assets import resolve_eef_rest_target_profile

    return argparse.Namespace(
        closed_loop_success_mode="eef_stable_hold",
        closed_loop_eef_base_pos_target_profile=resolve_eef_rest_target_profile(
            binding["galbot_asset_profile"], None),
        closed_loop_eef_base_pos_tolerance=0.10,
        max_steps=int(max_steps), seed=int(seed), relax_joint_reset=False,
        navmesh_path=Path(binding["navmesh"]), scene_obstacles=str(binding["obstacles"]),
        asset_filter_config=None,
    )


def merge_extra_object_specs(task_config: Any, extra_object_specs: Any) -> list[Any]:
    """External specs that add bodies, without shadowing a declared pool object.

    Duplicate prim paths create a second offstage body. That can change model
    arrays even when the restored integration state matches the snapshot.
    """

    declared = {str(spec.prim_path) for spec in
                getattr(task_config, "object_specs", None) or []}
    return [spec for spec in extra_object_specs or ()
            if str(spec.prim_path) not in declared]


def build(binding: dict[str, Any], dataset_root: Path, *, seed: int, max_steps: int,
          control_dt: float = 0.025,
          render_config: Any = None, fail_on_self_collision: bool = True,
          extra_object_specs: list[Any] | None = None) -> EvalWorld:
    """Build one evaluator world for live policies and certificate playback.

    With render_config, reset creates the online cameras. Offline rendering
    instead samples the evaluator's completed snapshots in execute().
    """
    from long_horizon_vla.agent.momanip_delta_eef import (
        MomanipDeltaEefController, MomanipDeltaEefControllerConfig,
    )
    from long_horizon_vla.app.eval.momanip_dataset_episode import (
        load_dataset_episodes, validate_dataset_scene_config,
    )
    from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import _build_task_config
    from long_horizon_vla.app.eval.momanip_v06_eval_support import is_v06
    from long_horizon_vla.env.momanip_env import MomanipSceneEnv
    from long_horizon_vla.solver.sphere_self_collision import SelfCollisionSpheres
    from long_horizon_vla.task.momanip import MomanipPickV0Task
    from long_horizon_vla.task.momanip.momanip_pick_v0_6_task import MomanipPickV0_6Task
    from long_horizon_vla.utils.momanip_eval_assets import require_asset_binding

    args = eval_arguments(binding, seed=seed, max_steps=max_steps)
    require_asset_binding(Path(binding["scene_config"]), args.navmesh_path, args.scene_obstacles)
    episodes = load_dataset_episodes(Path(dataset_root), [EPISODE_INDEX])
    validate_dataset_scene_config(episodes, Path(binding["scene_config"]))
    # Only robot collision queries are used: certificate commands are applied
    # directly, never converted from policy actions.
    controller = MomanipDeltaEefController(MomanipDeltaEefControllerConfig(
        clip_action=False, ik_validation_profile="legacy", ik_position_tolerance=0.05,
        integrate_eef_reference=True, integrate_base_reference=False,
        kinematic_chassis_pose=False))
    task_type = MomanipPickV0_6Task if is_v06(episodes) else MomanipPickV0Task
    task_config = _build_task_config(args, episodes)
    external_root = binding.get("n3_external_assets_root")
    if external_root:
        from long_horizon_vla.task.momanip.scene_config import discover_galbot_n3_object_specs

        task_config.external_object_specs = list(discover_galbot_n3_object_specs(external_root))
    if extra_object_specs:
        # Compile each object once, even if it also appears in the dataset pool.
        extras = merge_extra_object_specs(task_config, extra_object_specs)
        if extras:
            task_config.external_object_specs = [
                *(getattr(task_config, "external_object_specs", None) or []),
                *extras,
            ]
    task = task_type(task_config, agent=controller)
    env_type = MomanipSceneEnv
    if render_config is not None:
        from long_horizon_vla.benchmark.online_env import BenchmarkOnlineEnv
        env_type = BenchmarkOnlineEnv
    env = env_type(config_path=Path(binding["scene_config"]), control_dt=control_dt,
                          task=task, setup_pyroki_robot=True, fail_on_self_collision=fail_on_self_collision,
                          monitor_self_collision=True, self_collision_model=SelfCollisionSpheres,
                          add_teleop_sensor=True,
                          add_third_person_sensor=False,
                          render_dt=None if render_config is None else 0.0,
                          **({} if render_config is None else {"render_config": render_config}),
                          headless=True, record_dt=None)
    return EvalWorld(env=env, task=task, controller=controller, episode=episodes[0],
                     binding=binding, eval_args=vars(args) | {
                         "navmesh_path": str(args.navmesh_path),
                         "task_class": task_type.__name__,
                         "task_config_class": type(task.config).__name__})


def restore(world: EvalWorld, *, seed: int) -> tuple[dict, dict, int]:
    """Evaluator restore (momanip_pick_v0_eval_app main loop, first_non_settle)."""
    from long_horizon_vla.app.eval.momanip_dataset_episode import (
        prepare_dataset_episode, restore_dataset_episode,
    )

    episode = world.episode
    frame = episode.first_non_settle_frame()
    snapshot = episode.load_snapshot(frame)
    prepare_dataset_episode(world.task, episode)
    world.env.reset(seed=int(seed), snapshot=snapshot)
    observation, info = restore_dataset_episode(world.task, world.env, episode,
                                                snapshot_index=frame,
                                                initial_snapshot=snapshot,
                                                apply_snapshot=False)
    floor_target_restore(world.task)
    world.controller.reset()
    return observation, info, frame


def floor_target_restore(task) -> None:
    """Use floor support for a floor target even if a platform is active."""
    target = next((o for o in task.task_info.get("objects") or ()
                   if isinstance(o, dict) and o.get("is_target")), None)
    if target is not None and target.get("support_platform_prim_path") == "floor":
        task.task_info["target_placement_mode"] = "floor"
        # Measure lift from the floor, independent of the tabletop height.
        task._last_target_support_z = 0.0
        task.task_info["target_support_z"] = 0.0


class ViolationMonitor(NativeViolationMonitor):
    """Use the evaluator's simulator as the source of the native model and data."""

    def __init__(self, env, task_info: dict[str, Any], *, extra_prims: list[str] = ()):
        sim = env._require_simulator()
        super().__init__(
            sim.model._model, sim.data._data, env.robot_prim_path, task_info,
            extra_prims=extra_prims,
        )


@dataclass
class Execution:
    steps: int
    terminated: bool
    truncated: bool
    success: bool
    failure_reason: str | None
    trace_qpos: np.ndarray
    trace_qvel: np.ndarray
    trace_time: np.ndarray
    violations: dict[str, Any]
    wall_s: float
    final_info: dict[str, Any]
    cylinder: dict[str, Any] | None = None
    # ``through_rest``: the commands run after the success step (``RestEnding``).
    tail: dict[str, Any] | None = None


def integration_state(env) -> np.ndarray:
    from long_horizon_vla.benchmark.runtime import integration_state as state
    return state(env)


_FINAL_KEYS = ("success", "failure_reason", "grasped", "lifted_once", "eef_at_rest", "phase",
               "closed_loop_success_mode", "quality_control_failure_reason",
               "right_gripper_target_contact", "bilateral_finger_target_contact",
               "bilateral_gripper_target_contact", "object_tcp_rel_pos_window_spread",
               "object_tcp_rel_rot_window_spread_rad",
               "final_grasp_stable", "closed_loop_grasp_release_steps", "lift_success_steps")


class RestEnding:
    """Where ``execute`` stops: at the task's end, or (``through_rest``, after a
    success) at the end of the command stream.

    The success step and its outcome, violations and trace stay the
    certificate's; the tail after it is recorded on its own.
    """

    def __init__(self, task, monitor, thresholds: dict[str, Any], *, through_rest: bool) -> None:
        self.task, self.monitor, self.thresholds = task, monitor, thresholds
        self.through_rest = bool(through_rest)
        self.prefix: dict[str, Any] | None = None
        self.tail_truncated: str | None = None

    def outcome(self, steps: int, terminated: bool, truncated: bool, info: dict[str, Any]) -> dict[str, Any]:
        success = bool(terminated and info.get("success", self.task.task_info.get("success")))
        final = {k: (info.get(k) if k in info else self.task.task_info.get(k)) for k in _FINAL_KEYS}
        return {"steps": steps, "terminated": bool(terminated), "truncated": bool(truncated),
                "success": success, "final": final,
                "violations": copy.deepcopy(self.monitor.summary(self.thresholds)),
                "obj_to_tcp": self.task.task_info.get("obj_to_tcp")}

    def stop(self, steps: int, terminated: bool, truncated: bool, info: dict[str, Any]) -> bool:
        if self.prefix is None:
            if not (terminated or truncated):
                return False
            self.prefix = self.outcome(steps, terminated, truncated, info)
            return not (self.through_rest and self.prefix["success"])
        # After the success the task reports terminated on every step; only a
        # truncation without it (a self collision) ends the tail early.
        if truncated and not terminated:
            self.tail_truncated = str(info.get("failure_reason", self.task.task_info.get("failure_reason")))
            return True
        return False


def tail_summary(prefix: dict[str, Any], end: dict[str, Any], *, commands_left: int, truncated: str | None,
                 max_target_slip_m: float) -> dict[str, Any]:
    """The commands after the success step: violations over the whole run, the
    target kept in the hand, the robot at rest at the end."""
    slip = None
    if prefix.get("obj_to_tcp") is not None and end.get("obj_to_tcp") is not None:
        slip = float(end["obj_to_tcp"]) - float(prefix["obj_to_tcp"])
    info = end["final"]
    reasons = []
    if end["violations"].get("violated"):
        reasons.append("violation")
    if truncated is not None:
        reasons.append("truncated:" + truncated)
    if slip is None or slip > float(max_target_slip_m):
        reasons.append("target_slip")
    return {"steps": end["steps"] - prefix["steps"], "commands_left": int(commands_left),
            "violations": end["violations"], "target_slip_m": slip, "max_target_slip_m": float(max_target_slip_m),
            "at_rest": bool(info.get("eef_at_rest") and end.get("upper_body_at_reset")),
            "final_info": info, "ok": not reasons, "reason": ",".join(reasons) or None}


class CommandList:
    """A recorded command stream (certificate, replay): the ``ROBOT_CONTACTS_OFF``
    stamps say which commands may run as the cylinder.

    The interface of an ``execute`` command source: ``len()`` commands at most;
    ``may_use_cylinder()``; ``start(prefix)`` once the cylinder phase exists;
    ``command(index, observation, info)`` with the latest step's observation
    (None before the first step); ``in_cylinder(command, prefix)`` for a command
    that runs as the cylinder.
    """

    def __init__(self, commands: list[Any]) -> None:
        self.commands = list(commands)

    def __len__(self) -> int:
        return len(self.commands)

    def may_use_cylinder(self) -> bool:
        from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF

        return any((c.metadata or {}).get(ROBOT_CONTACTS_OFF) for c in self.commands)

    def start(self, prefix: Any) -> None:
        pass

    def command(self, index: int, observation: Any, info: dict[str, Any]) -> Any:
        return self.commands[index]

    def in_cylinder(self, command: Any, prefix: Any) -> Any:
        return command


def execute(world: EvalWorld, commands: Any, *, violation_thresholds: dict[str, Any],
            max_steps: int | None = None, on_command=None, on_step=None, cylinder_rules: Any = None,
            through_rest: bool = False, max_target_slip_m: float = 0.03) -> Execution:
    """Execution from the restored state; stops when the task ends.

    ``commands``: a list (open loop, ``CommandList``) or a command source with
    the same interface (a closed-loop policy).

    ``through_rest``: after a success the rest of the stream still runs
    (``RestEnding``); ``Execution.tail`` holds that part.
    """
    from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF
    from long_horizon_vla.utils import momanip_chassis_cylinder as cylinder

    env, task = world.env, world.task
    data = env._require_simulator().data._data
    # The navigation prefix runs as the sliding chassis cylinder.
    cylinder_rules = cylinder_rules or cylinder.CylinderRules()
    source = commands if hasattr(commands, "in_cylinder") else CommandList(commands)
    chassis = None
    if source.may_use_cylinder():
        model = env._require_simulator().model._model
        chassis = cylinder.Prefix(cylinder.world_map(env, world.episode.episode_init, task.task_info,
                                                     cylinder_rules), cylinder_rules)
        source.start(chassis)
    monitor = ViolationMonitor(env, task.task_info)
    ending = RestEnding(task, monitor, violation_thresholds, through_rest=through_rest)
    limit = len(source) if max_steps is None else min(len(source), int(max_steps))
    qpos, qvel, times = [data.qpos.copy()], [data.qvel.copy()], [float(data.time)]
    terminated = truncated = False
    info: dict[str, Any] = {}
    observation = None
    started = time.monotonic()
    steps = 0
    contacts_off = False
    try:
        for index in range(limit):
            raw = source.command(index, observation, info)
            stamped = bool((raw.metadata or {}).get(ROBOT_CONTACTS_OFF))
            off = stamped and chassis.switched_at is None and not chassis.moves_other_parts(raw)
            if off != contacts_off:
                switched = env.set_robot_collision_enabled(not off)
                if not switched.get("ok"):
                    raise RuntimeError(f"robot contacts did not switch at command {index}: {switched}")
                contacts_off = off
                if not off:
                    chassis.switched_at = index
                    chassis.switch_overlaps = cylinder.robot_overlaps(
                        model, data, cylinder.body_owners(model), str(env.robot_prim_path),
                        ignore_prims=[task.task_info.get("target_prim_path")],
                        tolerance_m=cylinder_rules.switch_overlap_tolerance_m)
                    if chassis.switch_overlaps:
                        info = {"failure_reason": "cylinder_switch_overlap"}
                        break
            elif stamped and not off and chassis.switched_at is None:
                # Never ran as the cylinder (a policy moving its arm at once): exact
                # from here on, so a later command cannot turn the contacts off.
                chassis.switched_at = index
            command = eval_command(raw)
            if off:
                command = chassis.apply(source.in_cylinder(command, chassis), cylinder.chassis_xy(model, data), index)
            elif stamped:  # the prefix ended early: exact geometry, driven like the local stage
                command = cylinder.exact_command(command)
            if on_command is not None:
                on_command(command, float(data.time))
            observation, _, terminated, truncated, info = env.step(command)
            steps += 1
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
            times.append(float(data.time))
            if on_step is not None:
                on_step(steps, info)
            monitor.step(index)
            if ending.stop(steps, terminated, truncated, info):
                break
    finally:
        if contacts_off:
            env.set_robot_collision_enabled(True)
    end = ending.outcome(steps, terminated, truncated, info)
    end["upper_body_at_reset"] = task.task_info.get("upper_body_at_reset")
    prefix = ending.prefix or end
    if chassis is not None and chassis.violations():
        prefix["violations"]["cylinder_violations"] = chassis.violations()
        prefix["violations"]["violated"] = True
    n = prefix["steps"] + 1
    qpos, qvel, times = np.asarray(qpos), np.asarray(qvel), np.asarray(times)
    tail = None
    if ending.prefix is not None and end["steps"] > prefix["steps"]:
        tail = tail_summary(prefix, end, commands_left=limit - steps, truncated=ending.tail_truncated,
                            max_target_slip_m=max_target_slip_m)
        tail.update(trace_qpos=qpos[n:], trace_qvel=qvel[n:], trace_time=times[n:])
    return Execution(steps=prefix["steps"], terminated=prefix["terminated"], truncated=prefix["truncated"],
                     success=prefix["success"], failure_reason=prefix["final"].get("failure_reason"),
                     trace_qpos=qpos[:n], trace_qvel=qvel[:n], trace_time=times[:n],
                     violations=prefix["violations"], wall_s=time.monotonic() - started,
                     final_info=prefix["final"], tail=tail,
                     cylinder=None if chassis is None else chassis.stats())


def model_state(env) -> dict[str, np.ndarray]:
    from long_horizon_vla.benchmark.runtime import MODEL_FIELDS

    model = env._require_simulator().model._model
    return {name: getattr(model, name).copy() for name in MODEL_FIELDS}
