"""Replay a recorded G1 policy action stream without a camera, GPU or policy server."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np


def read_stream(path, count, replan_steps):
    """Reject gaps, duplicated requests and missing responses before starting physics."""
    if count <= 0 or replan_steps <= 0:
        raise ValueError("Expected a positive command count and replan interval")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["manifest"].tobytes())
        if meta["format"] != "policy_diagnostics_v1":
            raise ValueError("Unknown diagnostics format")
        requests = meta["requests"]
        if [r["step"] for r in requests] != list(range(0, count, replan_steps)):
            raise ValueError("Inconsistent request steps")
        commands = meta["commands"]
        if len(commands) != count or any(
            c["step"] != i or c["request_step"] != i - i % replan_steps
            for i, c in enumerate(commands)
        ):
            raise ValueError("Inconsistent command sequence")
        chunks = {}
        for r in requests:
            a = archive[r["actions"]]
            if (a.ndim != 2 or a.shape[1] != 11 or a.shape[0] < replan_steps
                    or a.dtype != np.float32 or not np.isfinite(a).all()):
                raise ValueError(f"Invalid response at step {r['step']}")
            chunks[r["step"]] = a[:replan_steps]
        return chunks, [row["command"] for row in commands]


def read_chunks(path, count, replan_steps):
    return read_stream(path, count, replan_steps)[0]


def restore_command(record):
    from long_horizon_vla.runtime.commands import AgentCommand, JointState, RigidBodyState

    fields = dict(record["command"])
    for key, cls in (("joint_states", JointState), ("rigid_body_states", RigidBodyState)):
        fields[key] = [cls(**item) for item in fields.get(key, [])]
    return AgentCommand(metadata=dict(record["metadata"]), command=fields)


def target_difference(command, recorded):
    """Compare the controller targets before the cylinder rule can replace them."""
    from long_horizon_vla.runtime.cylinder import _targets, _widths

    differences = {}
    for name, extract in (("joint_rad", _targets), ("gripper_m", _widths)):
        a, b = extract(command), extract(recorded)
        if a.keys() != b.keys():
            raise ValueError(f"Inconsistent {name} targets")
        differences[name] = max((abs(a[k] - b[k]) for k in a), default=0.)
    a, b = command.command["rigid_body_states"], recorded.command["rigid_body_states"]
    for field in ("position", "orientation"):
        differences[field] = max((
            float(np.max(np.abs(getattr(x, field) - getattr(y, field))))
            for x, y in zip(a, b, strict=True)
        ), default=0.)
    return differences


def first_difference(recorded, actual):
    if recorded.shape[1:] != actual.shape[1:]:
        raise ValueError("Trace dimensions differ")
    n = min(len(recorded), len(actual))
    if n:
        where = np.flatnonzero((recorded[:n] != actual[:n]).reshape(n, -1).any(axis=1))
        if len(where):
            return int(where[0])
    return n if len(recorded) != len(actual) else None


@contextmanager
def substep_monitor(world, thresholds):
    """Take additional read-only samples without changing the official monitor."""
    from long_horizon_vla.benchmark.evalworld import ViolationMonitor

    sim = world.env._require_simulator()
    name = "replay_substep_audit"
    if sim.physics_callback_exists(name):
        raise ValueError("Substep audit already active")
    monitor = ViolationMonitor(world.env, world.task.task_info)
    result = {"samples": 0}

    def sample():
        monitor.step(result["samples"])
        result["samples"] += 1

    sim.add_physics_callback(name, sample, priority=2.0)
    try:
        yield result
    finally:
        sim.remove_physics_callback(name)
    summary = monitor.summary(thresholds)
    result.update({key: summary[key] for key in ("moved", "robot_contact_violations")})


def replay(package, bundle, episode, source="actions", *, audit_substeps=False):
    from long_horizon_vla.benchmark import evalworld, policy_eval as policy
    from long_horizon_vla.benchmark.config import file_sha256, read_json
    from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF
    from long_horizon_vla.utils import momanip_chassis_cylinder as cylinder

    if source not in ("commands", "actions"):
        raise ValueError("Expected commands or actions")
    row = read_json(episode / "result.json")
    protocol = row["protocol"]
    if (row["status"] != "completed" or protocol["ik_validation_profile"] != "legacy"
            or row["evaluation_protocol"] != policy.evaluation_protocol()
            or protocol.get("evaluation_protocol") != row["evaluation_protocol"]):
        raise ValueError("Expected a completed standard policy evaluation with legacy IK")
    name = row["problem_id"]
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Invalid problem identifier")
    problem = package / "problems" / name
    info = read_json(problem / "problem.json")
    dataset = (problem / info["dataset"]["root"]).resolve()
    trace = episode / "trace.npz"
    if file_sha256(trace) != row["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    count = row["steps"] + int(row["failure_reason"] == "cylinder_switch_overlap")
    interval = protocol["replan_steps"]
    chunks, commands = read_stream(episode / "policy_diagnostics.npz", count, interval)
    if any(c["metadata"].get(ROBOT_CONTACTS_OFF) is not True for c in commands):
        raise ValueError("Missing policy collision metadata")
    dt = protocol["control_dt"]
    budget = policy.step_budget(info["track"], dt)
    if not (count <= budget == protocol["max_steps"]):
        raise ValueError("Invalid step budget")
    bench = policy._benchmark_config(problem, info["track"], {})
    rules = cylinder.closed_loop_rules(evalworld.cylinder_rules(bench), dt)
    if rules.to_json() != protocol["cylinder_rules"]:
        raise ValueError("Cylinder rules differ from the recorded run")

    first_target_difference = {}

    class RecordedSource(policy.PolicySource):
        def __init__(self, world, initial):
            self.world = world
            self.initial = initial
            self.max_steps = count
            self.stats = {}

        def command(self, index, observation, info):
            if observation is None:
                observation, info = self.initial
            recorded = restore_command(commands[index])
            if source == "commands":
                command = recorded
            else:
                offset = index % interval
                if not offset:
                    self.world.controller.reset_eef_action_reference()
                action = chunks[index - offset][offset]
                command = self.world.controller.convert(action, observation, info)
                if not first_target_difference:
                    delta = target_difference(command, recorded)
                    if any(delta.values()):
                        first_target_difference.update(step=index, **delta)
                command.metadata = {**command.metadata, ROBOT_CONTACTS_OFF: True}
            if self.prefix.held_targets is None:
                self._hold_initial_pose(command)
            return command

    with TemporaryDirectory() as runtime:
        binding = evalworld.bind(dataset, bundle=bundle, runtime=Path(runtime) / "runtime",
                                 scene=info["scene"]["registry_key"], split=info["split"])
        world = evalworld.build(binding, dataset, seed=info["seed"], max_steps=budget,
                                control_dt=dt, fail_on_self_collision=False)
        try:
            observation, initial, _ = evalworld.restore(world, seed=info["seed"])
            if not policy._initial_matches(world, problem, info)["ok"]:
                raise ValueError("Restored state differs from the package")
            audit = substep_monitor(world, bench["violations"]) if audit_substeps else nullcontext()
            with audit as samples:
                execution = evalworld.execute(
                    world, RecordedSource(world, (observation, initial)),
                    violation_thresholds=bench["violations"], cylinder_rules=rules,
                )
            if samples is not None:
                if samples["samples"] != execution.steps * round(dt / policy.PHYSICS_DT):
                    raise ValueError("Unexpected physics sample count")
                for key in ("moved", "robot_contact_violations"):
                    samples["additional_" + key] = sorted(set(samples[key]) - set(execution.violations[key]))
            verdict = policy.policy_verdict(execution, world.env.self_collision_checker.summary())
            timing = policy.execution_timing(execution, budget, dt)
        finally:
            world.env.close()
    with np.load(trace, allow_pickle=False) as original:
        differences, hashes, errors = {}, {}, {}
        for key in ("qpos", "qvel", "time"):
            expected, actual = original[key], np.asarray(getattr(execution, "trace_" + key))
            hashes[key] = hashlib.sha256(actual.tobytes()).hexdigest()
            index = differences[key] = first_difference(expected, actual)
            if index is not None and index < min(len(expected), len(actual)):
                errors[key] = float(np.max(np.abs(expected[index] - actual[index])))
    checks = {
        "pass": verdict["pass"] == row["pass"],
        "task_success": verdict["task_success"] == row["task_success"],
        "violated": verdict["violations"]["violated"] == row["violations"]["violated"],
        "failure_reason": timing["failure_reason"] == row["failure_reason"],
        "steps": execution.steps == row["steps"],
        "cylinder": execution.cylinder == row["cylinder"],
    }
    return {"problem_id": name, "steps": execution.steps, "checks": checks,
            **({"substep_audit": samples} if audit_substeps else {}),
            "input": source, "trace_sha256": hashes,
            "first_target_difference": first_target_difference or None,
            "first_difference": differences, "first_max_abs_error": errors,
            "matches": all(checks.values()) and all(i is None for i in differences.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True, help="Directory containing result.json")
    parser.add_argument("--input", choices=("actions", "commands"), default="actions",
                        help="Recompute IK from actions or use the stored pre-cylinder commands")
    parser.add_argument("--audit-substeps", action="store_true",
                        help="also sample movement and contact at each physics step without rescoring")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = replay(args.package.resolve(), args.bundle.resolve(), args.episode.resolve(), args.input,
                        audit_substeps=args.audit_substeps)
    print(json.dumps(report, indent=2))
    return 0 if report["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
