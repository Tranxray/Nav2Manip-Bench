"""Exercise the control contract with test doubles, without a physics engine."""
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from long_horizon_vla.runtime.loop import EvaluationLoop, ticks
from long_horizon_vla.runtime.task import EvaluationTask


@pytest.mark.parametrize("dt,count", [(0.025, 50), (0.05, 100)])
def test_control_clock(dt, count):
    assert ticks(dt, 0.0005) == count
    for invalid in [0, -dt, dt + 0.0002]:
        with pytest.raises(ValueError):
            ticks(invalid, 0.0005)


def test_reset_frame_order_and_task_judgement():
    calls = []

    class Robot:
        def __init__(self, config):
            assert config.mujoco_config.headless

        def initialize(self):
            calls.append("initialize")

        def reset(self):
            calls.append("reset")
            self.t = 0

        def set_physics_snapshot(self, state, **kwargs):
            assert kwargs == dict(apply_rigid=True, apply_joints=True, apply_deformables=False)
            self.t = state

        def forward(self):
            calls.append(("forward", self.t))

        def get_simulation_time(self):
            return self.t

        def get_physics_snapshot(self):
            return self.t

        def step(self, n, *, render):
            assert not render and n == 100
            calls.append("advance")
            self.t += n

        def close(self):
            calls.append("close")

    class Loop(EvaluationLoop):
        PhySimCls = Robot

        def build_scene(self, sim):
            calls.append("scene")

        def get_obs(self):
            return {"snapshot": self.get_snapshot()}

        def apply_action(self, command):
            calls.append(command)

        def _scene_config_for_render(self, config):
            return config

        def _prepare_renderer(self):
            self.renderer = Obj(set_physics_snapshot=lambda state: calls.append(("image", state)),
                                step=lambda **kw: calls.append("render"), close=lambda: calls.append("done"))

    class Judge(EvaluationTask):
        name = "example"

        def on_step(self, obs, info, *, action):
            assert info["simulation_time"] == obs["snapshot"]
            calls.append(("judge", self.step_count, action, obs["snapshot"]))
            return 1, self.step_count == 1, False

    events = Obj(**{hook: (lambda ctx, key=hook: calls.append((key, ctx.step_count)))
                    for hook in ("startup", "before_episode", "before_step", "after_step", "after_episode")})
    task = Judge(metadata={}, agent=None, seed=0)
    params = Obj(mujoco_config=Obj(timestep=0.0005, headless=False), scene_config=Obj())
    env = Loop(physics_config=params, task=task, control_dt=0.05, render_num_steps=1, headless=True,
               event_manager=events, render_config=Obj(isaac_sim_config=Obj()), render_dt=0, record_dt=None)
    assert not params.mujoco_config.headless
    with pytest.raises(RuntimeError):
        env.step()
    initial = Obj(model_copy=lambda deep: 8 if deep else None)
    env.reset(seed=2, snapshot=initial)
    first = task._rng.random()
    assert env.step("first")[4]["example_step"] == 0
    env.render_dt = None
    assert env.step("last")[2:4] == (True, False)
    assert calls == ["scene", "initialize", "reset", ("forward", 8), ("startup", 0), ("before_episode", 0),
                     "first", ("before_step", 0), ("image", 8), "render", "advance",
                     ("judge", 0, "first", 108), ("after_step", 1),
                     "last", ("before_step", 1), "advance", ("judge", 1, "last", 208),
                     ("after_step", 2), ("after_episode", 2)]
    env.reset(seed=2, snapshot=initial)
    assert first == task._rng.random()
    assert task.step_count == 0 and task.episode_id == env.episode_id
    assert calls[-3:] == ["reset", ("forward", 8), ("before_episode", 0)]
    env.close()
    assert calls[-2:] == ["close", "done"]


def test_physics_callbacks_see_current_action_and_reset_clears_it():
    from long_horizon_vla.runtime.commands import AgentCommand

    phases = []

    def observe():
        action = getattr(env, "_latest_action", None)
        phases.append(action.metadata["phase"] if action else "reset")

    sim = Obj(reset=observe, step=lambda n, render: observe(), get_physics_snapshot=lambda: 0,
              get_simulation_time=lambda: 0.0, close=lambda: None)
    task = Obj(reset=lambda *args, **kwargs: None, task_info={}, close=lambda: None,
               step=lambda *args, **kwargs: (0.0, False, False))
    params = Obj(mujoco_config=Obj(timestep=0.0005), scene_config=Obj())
    env = EvaluationLoop(physics_config=params, task=task, control_dt=0.05, render_num_steps=1,
                         headless=True, event_manager=None, render_config=None, render_dt=None, record_dt=None)
    env.simulator = sim
    env.apply_action = lambda action: None
    env.get_obs = lambda: None
    env.reset()
    env.step(AgentCommand(metadata={"phase": "policy_rollout"}))
    env.step(AgentCommand(metadata={"phase": "settle"}))
    env.reset()
    assert phases == ["reset", "policy_rollout", "settle", "reset"]
    env.close()


def test_joint_command_masks_and_shape():
    from long_horizon_vla.runtime.commands import JointState

    state = JointState(["x", "y"], [1, 2], velocities=[None, 0.0])
    assert state.positions.dtype == np.float64
    assert np.isnan(state.velocities[0]) and state.velocities[1] == 0
    with pytest.raises(ValueError):
        JointState(["x"], [1, 2])
    with pytest.raises(ValueError):
        JointState(["x"], [np.inf])


def test_task_hooks_exist_on_the_headless_environment():
    """Task reset previously called a viewer-only method during headless restoration."""
    import ast
    from pathlib import Path

    src = Path(__file__).parents[1] / "src/long_horizon_vla"
    scene = ast.parse((src / "env/momanip_env.py").read_bytes())
    methods = {node.name for node in ast.walk(scene) if isinstance(node, ast.FunctionDef)}
    methods.update(dir(EvaluationLoop))
    for path in (src / "task/momanip").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and receiver.id == "env" and node.func.attr.startswith("_"):
                assert node.func.attr in methods, f"{path}:{node.lineno}: missing {node.func.attr}"


def test_record_readers_and_runtime_have_no_private_imports():
    from tools.oss_audit import config, walk

    spec = config()
    spec["entries"] = []
    spec["dynamic"] = {f"long_horizon_vla.{name}": "standalone evaluation modules" for name in (
        "benchmark.records", "benchmark.state_io", "runtime.commands", "runtime.events", "runtime.task",
        "runtime.loop", "utils.snapshot_accessors",
    )}
    reached, _, imports = walk(spec)
    assert "src/long_horizon_vla/benchmark/command_io.py" in reached
    assert "src/long_horizon_vla/benchmark/initial_snapshot.py" in reached
    assert not set(imports).intersection([*spec["forbidden"], "lerobot", "galbot_dataset_utils"])
