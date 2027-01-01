"""Headless evaluation loop. The renderer consumes the last completed state."""
from __future__ import annotations

import copy
import math
import uuid

from .events import EventContext


def ticks(period, unit):
    count = round(period / unit)
    if count < 1 or not math.isclose(period, count * unit, abs_tol=unit * 1e-6):
        raise ValueError(f"Period {period} must be a positive multiple of {unit}")
    return count


class EvaluationLoop:
    """One controller command, an integral number of physics ticks, then judgement."""

    def __init__(self, *, task, physics_config, control_dt, render_config, render_dt,
                 render_num_steps, event_manager, headless, record_dt, viewer_dt=None,
                 record_root=None, run_id=None, physics_backend="mujoco"):
        if physics_backend != "mujoco":
            raise ValueError("This evaluation loop supports MuJoCo only")
        if not headless or task is None or record_dt is not None:
            raise ValueError("Evaluation requires a task and headless mode with recording disabled")
        self.task = task
        self.physics_config = copy.deepcopy(physics_config)
        self.scene_config = self.physics_config.scene_config
        physics = self.physics_config.mujoco_config
        physics.headless = True
        self._num_substeps = ticks(control_dt, physics.timestep)
        self.control_dt = self._num_substeps * physics.timestep
        self.render_config = copy.deepcopy(render_config)
        self.render_num_steps = max(1, int(render_num_steps))
        self.render_dt = render_dt
        if render_dt is not None:
            self.render_dt = ticks(render_dt or self.control_dt, self.control_dt) * self.control_dt
            self.render_config.isaac_sim_config.headless = True
            self.render_config.scene_config = self._scene_config_for_render(self.scene_config)
            self.render_config.fast_load = True
        self.event_manager = event_manager
        self.record_dt = None
        self.simulator = self.renderer = self._latest_snapshot = self._latest_action = None
        self.episode_id = None
        self._started = False

    def _require_simulator(self):
        if self.simulator is None:
            raise RuntimeError("Reset the environment before using physics")
        return self.simulator

    def get_info(self):
        return {"simulation_time": self._require_simulator().get_simulation_time()}

    def get_snapshot(self):
        sim = self._require_simulator()
        if self._latest_snapshot is None:
            self._latest_snapshot = sim.get_physics_snapshot()
        return self._latest_snapshot

    def set_snapshot(self, snapshot, *, apply_rigid=True, apply_joints=True, sync_forward=True):
        sim = self._require_simulator()
        sim.set_physics_snapshot(snapshot.model_copy(deep=True), apply_rigid=apply_rigid,
                                 apply_joints=apply_joints, apply_deformables=False)
        if sync_forward:
            sim.forward()
        self._latest_snapshot = sim.get_physics_snapshot()
        self._next_render = -math.inf

    def _context(self, action=None):
        return EventContext(renderer=self.renderer, scene_config=self.scene_config,
                            render_config=self.render_config, episode_id=self.episode_id,
                            step_count=self.task.step_count, snapshot=self._latest_snapshot, action=action)

    def reset(self, *, seed=None, snapshot=None):
        self._latest_action = None
        if self.simulator is None:
            self.simulator = self.PhySimCls(self.physics_config)
            self.build_scene(self.simulator)
            self.simulator.initialize()
        self.simulator.reset()
        self.episode_id = uuid.uuid4().hex
        self._latest_snapshot = None
        self._next_render = -math.inf
        self.task.reset(self, seed=seed, snapshot=snapshot, episode_id=self.episode_id)
        if self.render_dt is not None and self.renderer is None:
            self._prepare_renderer()
        self._latest_snapshot = self.simulator.get_physics_snapshot()
        if self.event_manager is not None:
            context = self._context()
            if not self._started:
                self.event_manager.startup(context)
                self._started = True
            self.event_manager.before_episode(context)

    def step(self, action=None):
        sim = self._require_simulator()
        # Physics callbacks, including the collision monitor, read the active command.
        self._latest_action = action
        self.apply_action(action)
        events = self.event_manager
        if events is not None:
            events.before_step(self._context(action))
        if self.render_dt is not None and self.renderer is not None:
            now = sim.get_simulation_time()
            if now + 1e-9 >= self._next_render:
                self.renderer.set_physics_snapshot(self.get_snapshot())
                self.renderer.step(num_steps=self.render_num_steps, physics=False, render=True)
                self._next_render = now + self.render_dt
        sim.step(self._num_substeps, render=False)
        self._latest_snapshot = sim.get_physics_snapshot()
        obs, info = self.get_obs(), self.get_info()
        reward, done, timeout = self.task.step(obs, info, action=action)
        info.update(self.task.task_info)
        if events is not None:
            context = self._context(action)
            events.after_step(context)
            if done or timeout:
                events.after_episode(context)
        return obs, reward, done, timeout, info

    def close(self):
        try:
            self.task.close()
        finally:
            simulator, renderer = self.simulator, self.renderer
            self.simulator = self.renderer = self._latest_snapshot = self._latest_action = None
            try:
                if simulator is not None:
                    simulator.close()
            finally:
                if renderer is not None:
                    renderer.close()
