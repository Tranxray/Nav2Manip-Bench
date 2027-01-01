"""Inspect one packaged problem without a simulator, assets or model weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from long_horizon_vla.benchmark.config import file_sha256, read_json


def replay_kind(directory: Path, problem: dict[str, Any]) -> str:
    """Classify certificates by their starting state before launching physics."""
    cert = problem["certificate"]
    files = directory / "certificate"
    if cert.get("certification_type") == "evaluation_only":
        if set(cert) != {"certification_type", "initial_state_sha256", "reference_path_m"}:
            raise ValueError(f"{directory.name}: unexpected evaluation metadata")
        if {p.name for p in files.iterdir()} != {"benchmark.json"}:
            raise ValueError(f"{directory.name}: expected evaluation rules only")
        return "evaluation_only"
    if cert.get("certification_type") == "feasibility" and cert.get("expert_certificate") is False:
        if not (files / "feasibility.json").is_file():
            raise ValueError(f"{directory.name}: missing static feasibility certificate")
        return "feasibility"
    if not (files / "commands.h5").is_file():
        raise ValueError(f"{directory.name}: missing expert commands")
    recorded = read_json(files / "certify.json")["initial_state_sha256"]
    if recorded and recorded == cert["initial_state_sha256"]:
        return "expert"
    heading = problem.get("heading_variant") or {}
    if (heading.get("version") == "heading_variant_v1" and heading.get("delta_deg")
            and recorded and recorded == heading.get("old_initial_state_sha256")):
        return "old_heading"
    raise ValueError(f"{directory.name}: unexplained expert initial state mismatch")


def _trace(path: Path, digest: str, states: int):
    from long_horizon_vla.benchmark.state_io import load_trace

    if file_sha256(path) != digest:
        raise ValueError(f"Trace digest mismatch in {path}")
    arrays = load_trace(path)
    for key in ("qpos", "qvel", "time"):
        if arrays[key].shape[:1] != (states,):
            raise ValueError(f"Wrong number of {key} records in {path}")
    return arrays


def inspect_problem(directory: Path) -> dict[str, Any]:
    """Check the archived state and certificate. No physics is executed."""
    from long_horizon_vla.benchmark import state_io

    problem = read_json(directory / "problem.json")
    kind = replay_kind(directory, problem)
    _, model, snapshot, context = state_io.load_state(directory)
    if context["integration_state_sha256"] != problem["certificate"]["initial_state_sha256"]:
        raise ValueError("Packaged initial state differs from problem metadata")
    result = {
        "problem_id": problem["problem_id"], "split": problem["split"], "track": problem["track"],
        "certificate": kind, "replay_eligible": kind == "expert", "model_arrays": len(model),
        "rigid_bodies": len(snapshot.rigid_body_state_index.prim_paths),
        "joints": len(snapshot.current_joint_states[0].names),
    }
    root = directory / "certificate"
    if kind == "evaluation_only":
        return dict(result, reference_path_m=problem["certificate"]["reference_path_m"])
    if kind == "feasibility":
        read_json(root / "feasibility.json")
        return result

    cert = read_json(root / "certify.json")
    metadata = read_json(root / "commands.meta.json")
    steps = cert["steps"]
    tail = cert.get("tail") or {}
    extra = tail.get("steps", 0)
    if any(type(n) is not int or n < 0 for n in (steps, extra)):
        raise ValueError("Invalid certificate step count")
    if metadata != cert["commands"] or metadata["command_count"] != steps + extra:
        raise ValueError("Command metadata differs from the certificate")
    commands = state_io.load_commands(root)
    # The first state precedes command 0. The tail starts after the terminal
    # state and contains one additional state per recorded settling command.
    trace = _trace(root / "trace.npz", cert["trace_sha256"], steps + 1)
    if extra:
        _trace(root / "tail_trace.npz", tail["trace_sha256"], extra)
    return dict(result, commands=len(commands), steps=steps, states=len(trace["time"]), tail_steps=extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path, help="Directory containing problem.json")
    args = parser.parse_args()
    try:
        result = inspect_problem(args.problem)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
