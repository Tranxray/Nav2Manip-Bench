from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlanActivation:
    request_step: int
    prediction_start_step: int
    activation_step: int
    late_by_steps: int
    actions: np.ndarray


class ActionPrefixScheduler:
    """Align asynchronous future-prefix predictions to absolute control steps."""

    def __init__(
        self,
        *,
        action_prefix_horizon: int,
        replan_steps: int,
        prediction_horizon: int,
        action_dim: int,
        response_delay_steps: int | None = None,
    ) -> None:
        self.action_prefix_horizon = int(action_prefix_horizon)
        self.replan_steps = int(replan_steps)
        self.prediction_horizon = int(prediction_horizon)
        self.action_dim = int(action_dim)
        self.response_delay_steps = int(
            self.action_prefix_horizon
            if response_delay_steps is None
            else response_delay_steps
        )
        if self.action_prefix_horizon <= 0:
            raise ValueError("action_prefix_horizon must be positive")
        if self.replan_steps <= self.action_prefix_horizon:
            raise ValueError(
                "replan_steps must exceed action_prefix_horizon: "
                f"{self.replan_steps} <= {self.action_prefix_horizon}"
            )
        if self.replan_steps > self.prediction_horizon:
            raise ValueError(
                "replan_steps cannot exceed prediction_horizon: "
                f"{self.replan_steps} > {self.prediction_horizon}"
            )
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if not 0 <= self.response_delay_steps < self.replan_steps:
            raise ValueError(
                "response_delay_steps must be in [0, replan_steps): "
                f"{self.response_delay_steps} not in [0, {self.replan_steps})"
            )
        required_old_plan_steps = self.replan_steps + max(
            0, self.response_delay_steps - self.action_prefix_horizon
        )
        if required_old_plan_steps > self.prediction_horizon:
            raise ValueError(
                "prediction_horizon has no tail for the configured late response: "
                f"required={required_old_plan_steps}, "
                f"available={self.prediction_horizon}"
            )

        self.next_request_step = 0
        self._pending_request_step: int | None = None
        self._pending_actions: np.ndarray | None = None
        self._deadline_reported = False
        self._current_origin_step: int | None = None
        self._current_actions: np.ndarray | None = None

    @property
    def pending_request_step(self) -> int | None:
        return self._pending_request_step

    @property
    def pending_prediction_start_step(self) -> int | None:
        if self._pending_request_step is None:
            return None
        return self._pending_request_step + self.action_prefix_horizon

    def request_due(self, step: int) -> bool:
        return int(step) == self.next_request_step

    def register_request(self, step: int) -> None:
        step = int(step)
        if not self.request_due(step):
            raise ValueError(
                f"Action-prefix request is not due at step {step}; "
                f"next={self.next_request_step}"
            )
        if self._pending_request_step is not None:
            raise RuntimeError(
                "Previous action-prefix request from step "
                f"{self._pending_request_step} is still pending"
            )
        self._pending_request_step = step
        self._pending_actions = None
        self._deadline_reported = False
        self.next_request_step += self.replan_steps

    def receive_response(self, *, request_step: int, actions: np.ndarray) -> None:
        request_step = int(request_step)
        if self._pending_request_step != request_step:
            raise ValueError(
                "Action-prefix response does not match the pending request: "
                f"response={request_step}, pending={self._pending_request_step}"
            )
        value = np.asarray(actions, dtype=np.float32)
        expected = (self.prediction_horizon, self.action_dim)
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(
                f"Expected finite response actions shape {expected}, got {value.shape}"
            )
        self._pending_actions = np.ascontiguousarray(value.copy())

    def deadline_missed(self, step: int) -> bool:
        prediction_start = self.pending_prediction_start_step
        if (
            prediction_start is None
            or self._pending_actions is not None
            or int(step) < prediction_start
            or self._deadline_reported
        ):
            return False
        self._deadline_reported = True
        return True

    def maybe_activate(self, step: int) -> PlanActivation | None:
        prediction_start = self.pending_prediction_start_step
        if (
            prediction_start is None
            or self._pending_actions is None
            or int(step) < prediction_start
        ):
            return None
        request_step = self._pending_request_step
        assert request_step is not None
        actions = self._pending_actions
        activation_step = int(step)
        late_by = activation_step - prediction_start
        if late_by >= len(actions):
            raise RuntimeError(
                "Action-prefix response is entirely stale: "
                f"late_by={late_by}, prediction_horizon={len(actions)}"
            )
        self._current_origin_step = prediction_start
        self._current_actions = actions
        self._pending_request_step = None
        self._pending_actions = None
        self._deadline_reported = False
        return PlanActivation(
            request_step=request_step,
            prediction_start_step=prediction_start,
            activation_step=activation_step,
            late_by_steps=late_by,
            actions=actions.copy(),
        )

    def action_for_step(
        self, step: int, fallback_action: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        fallback = np.asarray(fallback_action, dtype=np.float32)
        if fallback.shape != (self.action_dim,) or not np.isfinite(fallback).all():
            raise ValueError(
                "Expected finite fallback action shape "
                f"{(self.action_dim,)}, got {fallback.shape}"
            )
        if self._current_origin_step is not None and self._current_actions is not None:
            index = int(step) - self._current_origin_step
            if 0 <= index < len(self._current_actions):
                prediction_start = self.pending_prediction_start_step
                using_old_tail = bool(
                    prediction_start is not None
                    and self._pending_actions is None
                    and int(step) >= prediction_start
                )
                return self._current_actions[index].copy(), using_old_tail
        return fallback.copy(), True

    def prefix_for_request(self, step: int, fallback_action: np.ndarray) -> np.ndarray:
        if not self.request_due(step):
            raise ValueError(
                f"Action-prefix request is not due at step {step}; "
                f"next={self.next_request_step}"
            )
        prefix = [
            self.action_for_step(int(step) + offset, fallback_action)[0]
            for offset in range(self.action_prefix_horizon)
        ]
        return np.ascontiguousarray(np.stack(prefix).astype(np.float32, copy=False))
