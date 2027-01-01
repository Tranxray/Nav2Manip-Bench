"""Task lifecycle for replay and policy evaluation of packaged episodes."""
from __future__ import annotations

import numpy as np

from .snapshot import PhysicsSnapshot


class EvaluationTask:
    """The task observes the pre-increment step index, including on termination."""

    def __init__(self, *, metadata, agent, seed):
        self.metadata = metadata
        self.agent = agent
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._bound_env = None
        self.task_info = {}
        self.step_count = 0
        self._episode_id = None
        self.metrics = None

    @property
    def episode_id(self):
        return self._episode_id

    @property
    def record_root_sim(self):
        return self.metrics.record_root_sim if self.metrics is not None else None

    def set_record_root_sim(self, root):
        if self.metrics is None:
            raise RuntimeError("No metric writer attached")
        self.metrics.set_record_root_sim(root)

    def reset(self, env, episode_id=None, *, seed=None, snapshot=None):
        self._bound_env = env
        self._episode_id = episode_id
        self.step_count = 0
        if seed is not None:
            self._seed = seed
            self._rng = np.random.default_rng(seed)
        if snapshot is not None:
            env.set_snapshot(snapshot, sync_forward=True)
        if self.metrics is not None:
            self.metrics.start(episode_id, env.get_snapshot())

    def step(self, obs, info, *, action=None):
        reward, done, truncated = self.on_step(obs, info, action=action)
        if reward is None or done is None or truncated is None:
            raise ValueError("Incomplete task verdict")
        self.task_info[f"{self.name}_step"] = self.step_count
        result = float(reward), bool(done), bool(truncated)
        if self.metrics is not None and (done or truncated):
            self.metrics.finish(obs["snapshot"], self.step_count, *result)
        self.step_count += 1
        return result

    def append_metric_line(self, payload):
        if self.metrics is not None:
            self.metrics.append_metric_line(payload)

    def close(self):
        if self.metrics is not None:
            self.metrics.close()
