"""Run an experimental 20 Hz G1 policy with a trusted precompiled MuJoCo scene."""
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from long_horizon_vla.benchmark.config import file_sha256, read_json
from long_horizon_vla.benchmark.native_replay import _run
from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF
from long_horizon_vla.runtime.policy_action import PolicyAction
from long_horizon_vla.runtime.policy_client import PolicySession
from long_horizon_vla.runtime.policy_state import PolicyState

TRACK_STEPS = {"short": 1200, "long": 2400}


def _sensors(problem, info):
    meta = problem.parent.parent / "datasets" / problem.name / "extras/episode_000000/ep_meta.json"
    if file_sha256(meta) != info["dataset"]["ep_meta_sha256"]:
        raise ValueError("Camera metadata digest mismatch")
    render = read_json(meta)["episode_extra_info"]["render_config"]
    return render["scene_config"]["sensors"]


class _PolicyStream:
    def __init__(self, stack, session, steps, sensors, controller_factory, images, on_action):
        self.stack, self.session, self.steps = stack, session, steps
        self.sensors, self.controller_factory = sensors, controller_factory
        self.images, self.on_action = images, on_action
        self.ik_failures = 0

    def stream(self, model, data, robot):
        state = PolicyState(model, data, robot)
        controller = self.controller_factory(model, data, robot)
        camera = None
        if self.sensors is not None:
            from long_horizon_vla.runtime.policy_camera import PolicyCamera

            camera = PolicyCamera(model, data, robot, self.sensors,
                                  self.session.image_keys, self.session.image_size)
            self.stack.callback(camera.close)
        for i in range(self.steps):
            # Update velocities every tick, including ticks with a queued action.
            observation = state.sample()
            images = None
            if camera is not None:
                images = camera.sample()
            elif self.images is not None:
                images = self.images(i, model, data)
            action, replan = self.session.step(observation, images)
            command = controller.convert(action, replan=replan)
            self.ik_failures += int(not command.metadata["ik_ok"])
            command.metadata[ROBOT_CONTACTS_OFF] = True
            if self.on_action is not None:
                self.on_action(i, observation.copy(), action.copy(), dict(command.metadata))
            yield command


def evaluate_policy(problem: Path, scene: Path, client, *, instruction=None, max_steps=None,
                    images=None, on_action=None, on_step=None, controller_factory=PolicyAction,
                    inference_timeout_s=None) -> dict:
    """Run a borrowed client exposing metadata and infer(request).

    images(index, model, data) may supply synchronized uint8 HWC arrays.
    Treat the live model and data as read-only. With camera keys and no
    provider, render diagnostic views using the packaged camera calibration.
    on_action receives (zero-based index, state, action, metadata) before
    execution. on_step receives (completed count, pick diagnostics) afterwards.
    """
    problem, scene = Path(problem), Path(scene)
    info = read_json(problem / "problem.json")
    limit = TRACK_STEPS[info["track"]]
    if max_steps is None:
        max_steps = limit
    if type(max_steps) is not int or not 1 <= max_steps <= limit:
        raise ValueError(f"Expected max_steps between 1 and {limit}")
    if instruction is None:
        instruction = info["target"]["language_instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("A nonempty instruction is required")
    replan_steps = client.metadata.get("recommended_replan_steps", 5)
    with ExitStack() as stack:
        session = stack.enter_context(PolicySession(
            client, instruction=instruction, episode_id=info["problem_id"],
            inference_timeout_s=inference_timeout_s, replan_steps=replan_steps,
        ))
        if session.control_dt != 0.05:
            raise ValueError("The native policy runner requires 20 Hz control")
        sensors = _sensors(problem, info) if session.image_keys and images is None else None
        source = _PolicyStream(stack, session, max_steps, sensors, controller_factory, images, on_action)
        report, _ = _run(problem, scene, source, online=True, record=False, on_step=on_step)
    if report["outcome"] == "commands_exhausted":
        report["outcome"] = "time_limit" if max_steps == limit else "step_limit"
    report.update(
        protocol="native_g1_experimental_20hz_v5", control_dt_s=0.05, physics_steps_per_action=100,
        replan_steps=replan_steps, max_steps=max_steps, duration_s=report["steps"] * 0.05,
        image_source=("external" if images else "mujoco" if sensors is not None else "none"),
        ik_backend="mujoco_damped_approximate" if controller_factory is PolicyAction else "external",
        policy_stats=dict(session.stats, ik_failures=source.ik_failures),
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--instruction", help="Defaults to the packaged target instruction")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    try:
        from long_horizon_vla.agent.policy import WebsocketPolicyClient
    except ImportError:
        parser.error("Install the online extra to use the WebSocket transport")
    try:
        with WebsocketPolicyClient(host=args.host, port=args.port, connect_timeout_s=args.timeout,
                                   inference_timeout_s=args.timeout) as client:
            report = evaluate_policy(args.problem, args.scene, client, max_steps=args.max_steps,
                                     instruction=args.instruction, inference_timeout_s=args.timeout)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
