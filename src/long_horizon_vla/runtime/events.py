"""Episode-level render events used by the benchmark's expert renderer."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Generic, TypeVar

import numpy as np


class EventScope(Enum):
    RENDER = "render"


@dataclass
class EventContext:
    renderer: Any = None
    scene_config: Any = None
    render_config: Any = None
    episode_id: str | None = None
    step_count: int = 0
    dataset_writer: Any = None
    snapshot: Any = None
    action: Any = None


@dataclass
class RenderConfig:
    enable: bool = False
    seed: int | None = None


@dataclass
class RenderState:
    episode_id: str | None = None


Config = TypeVar("Config", bound=RenderConfig)
State = TypeVar("State", bound=RenderState)


class RenderEvent(ABC, Generic[Config, State]):
    """Each event owns its RNG and keeps the chosen values until the next episode."""

    StateModel: type[State]

    def __init__(self, config: Config):
        self.config = config
        self.state = self.StateModel()
        self._rng = np.random.default_rng(config.seed)

    @abstractmethod
    def startup(self, context: EventContext) -> None: ...

    def before_episode(self, context: EventContext) -> None:
        self.reset(context)
        self.apply(context)

    @abstractmethod
    def reset(self, context: EventContext) -> None: ...

    @abstractmethod
    def apply(self, context: EventContext) -> None: ...

    def dump_state(self) -> dict[str, Any]:
        """Return a detached JSON record for render_events.jsonl and render_replay."""
        result = {}
        for field in fields(self.state):
            value = getattr(self.state, field.name)
            if isinstance(value, np.ndarray):
                value = value.tolist()
            elif isinstance(value, list):
                value = value.copy()
            result[field.name] = value
        return result


class EventManager:
    """Dispatch render events in their configured order."""

    def __init__(self, *, events: dict[str, RenderEvent], scope: EventScope = EventScope.RENDER):
        if scope is not EventScope.RENDER:
            raise ValueError("Only render events are supported")
        self.events = events
        self.scope = scope

    def startup(self, context: EventContext) -> None:
        for event in self.events.values():
            event.startup(context)

    def before_episode(self, context: EventContext) -> None:
        for event in self.events.values():
            event.before_episode(context)

    # The renderer calls these hooks at every frame and at episode close.
    # Camera poses and illumination remain fixed for the entire trajectory.
    def before_step(self, context: EventContext) -> None:
        pass

    def after_step(self, context: EventContext) -> None:
        pass

    def after_episode(self, context: EventContext) -> None:
        pass

    def dump_state(self) -> dict[str, dict[str, Any]]:
        return {name: event.dump_state() for name, event in self.events.items()}
