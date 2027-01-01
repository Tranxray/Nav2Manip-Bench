"""Replay an expert certificate with public MuJoCo bindings and a trusted compiled scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from long_horizon_vla.benchmark import records, state_io
from long_horizon_vla.benchmark.capture import MODEL_FIELDS, sha256_array
from long_horizon_vla.benchmark.config import file_sha256, read_json
from long_horizon_vla.benchmark.native_format import FILES, FORMAT, INPUTS, STATE_INPUTS, bind_surface
from long_horizon_vla.runtime.clearance import ClearanceGrid
from long_horizon_vla.runtime import cylinder


def _check_files(root, expected, names):
    if set(expected) != set(names):
        raise ValueError("Incomplete or unknown scene manifest entries")
    for name in names:
        if file_sha256(root / name) != expected[name]:
            raise ValueError(f"Scene binding mismatch for {name}")


def _restore(model, state, arrays):
    import mujoco as mj

    if set(arrays) != set(MODEL_FIELDS):
        raise ValueError("Incomplete initial model arrays")
    for name, a in arrays.items():
        field = getattr(model, name)
        if (a.dtype != field.dtype or a.shape != field.shape
                or not np.array_equal(a, field)):
            raise ValueError(f"Compiled model mismatch for {name}")
    spec = mj.mjtState.mjSTATE_INTEGRATION
    if state.shape != (mj.mj_stateSize(model, spec),) or state.dtype != np.float64:
        raise ValueError("Invalid integration state layout")
    data = mj.MjData(model)
    mj.mj_setState(model, data, state, spec)
    mj.mj_forward(model, data)
    mj.mj_setState(model, data, state, spec)
    actual = np.empty_like(state)
    mj.mj_getState(model, data, actual, spec)
    if actual.tobytes() != state.tobytes():
        raise ValueError("Failed to restore the initial integration state")
    return data


def _prefix(scene, manifest, *, online=False):
    rules = cylinder.CylinderRules(**manifest["rules"])
    if online:
        rules = cylinder.closed_loop_rules(rules, 0.05)
    grid = ClearanceGrid(np.load(scene / "clearance.npy", allow_pickle=False),
                         manifest["origin"], manifest["resolution"], manifest["obstacles"])
    boxes = {key: (np.asarray(low), np.asarray(high))
             for key, (low, high) in manifest["movables"].items()}
    geometry = cylinder.CylinderMap(grid.clearance_at, rules.radius_m,
                                    rules.grid_resolution_m, boxes, (rules.z_min_m, rules.z_max_m))
    return cylinder.Prefix(geometry, rules)


def compare(reference, actual, start):
    """Report first differing state and maximum absolute error for each recorded array."""
    report = {}
    first = None
    for name in ("qpos", "qvel", "time"):
        a, b = reference[name], actual[name]
        if (a.shape != b.shape or a.dtype != b.dtype or a.dtype != np.float64
                or a.ndim != (1 if name == "time" else 2) or not len(a)):
            raise ValueError(f"Inconsistent {name} trace layout")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite {name} trace")
        changed = (np.ascontiguousarray(a).view(np.uint64) !=
                   np.ascontiguousarray(b).view(np.uint64)).reshape(len(a), -1)
        rows = np.flatnonzero(changed.any(axis=1))
        item = {"max_abs": float(np.max(np.abs(a - b)))}
        if len(rows):
            row = int(rows[0])
            col = int(np.flatnonzero(changed[row])[0])
            item.update(first_state=start + row, component=col,
                        reference=float(np.ravel(a[row])[col]), actual=float(np.ravel(b[row])[col]))
            first = min(start + row, first) if first is not None else start + row
        report[name] = item
    return {"bitwise_identical": first is None, "first_difference": first,
            "states": len(actual["time"]), "arrays": report}


VIOLATIONS = {
    "max_rotation_deg": 5.0, "max_translation_m": 0.01,
    "robot_contact_exempt_bodies": ["wheel"], "robot_contact_max_penetration_m": 0.01,
}


def evaluate(problem: Path, scene: Path, commands, *, on_step=None) -> dict:
    """Evaluate a sequence of 40 Hz joint commands without reading a certificate.

    Stop at the first task outcome. Exhausting a sequence before that point
    leaves task_success false. on_step receives (one_based_step, diagnostics).
    """
    report, _ = _run(problem, scene, list(commands), record=False, on_step=on_step)
    return report


def _run(problem, scene, commands, *, record, on_step, online=False):
    import mujoco as mj
    from long_horizon_vla.benchmark.native_control import ControlFailure, NativeControl
    from long_horizon_vla.benchmark.replay_command import ROBOT_CONTACTS_OFF, eval_command
    from long_horizon_vla.benchmark.violations import NativeViolationMonitor
    from long_horizon_vla.runtime.pick_geometry import PickGeometry
    from long_horizon_vla.runtime.pick_success import PickJudge
    from long_horizon_vla.runtime.self_collision import native_checker

    info = read_json(problem / "problem.json")
    manifest = read_json(scene / "scene.json")
    if manifest["format"] != FORMAT or manifest["problem_id"] != info["problem_id"]:
        raise ValueError("Incompatible scene or problem ID")
    if record:
        _check_files(problem, manifest["inputs"], INPUTS)
    else:
        _check_files(problem, {k: manifest["inputs"][k] for k in STATE_INPUTS}, STATE_INPUTS)
    _check_files(scene, manifest["files"], FILES)
    state, arrays, snapshot, context = state_io.load_state(problem)
    task = bind_surface(context["task_info"], manifest["support_surface"])
    if mj.__version__ != manifest["mujoco"]:
        raise ValueError(f"Scene requires MuJoCo {manifest['mujoco']}")
    model = mj.MjModel.from_binary_path(str(scene / "model.mjb"))
    if model.nplugin or model.opt.enableflags & int(getattr(mj.mjtEnableBit, "mjENBL_SLEEP", 0)):
        raise ValueError("Plugins and sleeping islands are unsupported")
    if model.opt.timestep != 0.0005:
        raise ValueError("Expected 2000 Hz physics")
    data = _restore(model, state, arrays)
    stamped = online or any(c and c.metadata.get(ROBOT_CONTACTS_OFF) for c in commands)
    prefix = _prefix(scene, manifest, online=online) if stamped else None
    monitor = NativeViolationMonitor(model, data, manifest["robot_prim_path"], task)
    geometry = PickGeometry(model, data, task, manifest["robot_prim_path"])
    judge = PickJudge(task, snapshot)
    checker = native_checker(model, data, manifest["root_body_name"])

    def check():
        checker.check_runtime()
        if not online and checker.failure is not None:
            raise ControlFailure("self_collision")

    control = NativeControl(model, data, {**manifest, "cylinder": prefix}, after_substep=check)
    trace = {"qpos": [], "qvel": [], "time": []}

    def capture():
        trace["qpos"].append(data.qpos.copy())
        trace["qvel"].append(data.qvel.copy())
        trace["time"].append(data.time)

    if record:
        capture()
    final = {}
    try:
        check()
        if online:
            commands = commands.stream(model, data, manifest["robot_prim_path"])
        for i, raw in enumerate(commands):
            command = control.step(eval_command(raw), 100 if online else 50, online=online)
            if record:
                capture()
            if judge.done:
                # A successful certificate may include additional settling commands.
                continue
            final = judge.step(geometry.sample(), command)
            monitor.step(i)
            if on_step is not None:
                on_step(judge.steps, final.copy())
            if judge.done and not (record and final["success"]):
                break
    except ControlFailure as error:
        if judge.done:
            raise  # Interrupted settling trace
        final = dict(final, success=False, failure_reason=str(error))
    finally:
        control.close()

    violations = monitor.summary(VIOLATIONS)
    if online:
        violations["self_collision_detected"] = checker.failure is not None
        violations["violated"] |= violations["self_collision_detected"]
    success = bool(final.get("success"))
    report = {
        "problem_id": info["problem_id"], "mujoco": mj.__version__, "pick_rules": "v5",
        "initial_integration_match": True, "steps": judge.steps,
        "task_success": success, "success_step": judge.steps if success else None,
        "outcome": "success" if success else final.get("failure_reason") or "commands_exhausted",
        "final_info": final, "self_collision": checker.summary(), "violations": violations,
        "cylinder": prefix.stats() if prefix else None,
        "pass": bool(success and not violations["violated"] and not (prefix and prefix.violations())),
    }
    return report, {k: np.asarray(v) for k, v in trace.items()} if record else None


def replay(problem: Path, scene: Path, *, on_step=None) -> dict:
    """Run expert commands, then compare the observed endpoint and recorded states."""
    info = read_json(problem / "problem.json")
    if records.replay_kind(problem, info) != "expert":
        raise ValueError("Certificate does not match this initial state")
    root = problem / "certificate"
    commands = state_io.load_commands(root)
    report, actual = _run(problem, scene, commands, record=True, on_step=on_step)

    summary = records.inspect_problem(problem)
    cert = read_json(root / "certify.json")
    if cert["status"] != "certified" or cert["steps"] < 1 or cert["commands"]["control_dt_s"] != 0.025:
        raise ValueError("Expected a certified 40 Hz trajectory")
    _, arrays, _, _ = state_io.load_state(problem)
    if {k: sha256_array(a) for k, a in arrays.items()} != cert["initial_model_state_sha256"]:
        raise ValueError("Initial model digest mismatch")
    final = report["final_info"]
    checks = {
        "success_step": report["success_step"] == cert["steps"],
        "final_info": all(k in final and final[k] == v for k, v in cert["final_info"].items()),
        "violations": report["violations"] == cert["violations"],
        "cylinder": report["cylinder"] == cert.get("cylinder"),
    }
    main = tail = None
    if checks["success_step"]:
        n = report["steps"] + 1
        main = compare(state_io.load_trace(root / "trace.npz"), {k: a[:n] for k, a in actual.items()}, 0)
        if summary["tail_steps"]:
            tail = compare(state_io.load_trace(root / "tail_trace.npz"), {k: a[n:] for k, a in actual.items()}, n)
    return dict(report, commands=len(commands), certificate_checks=checks, main=main, tail=tail,
                match=bool(report["pass"] and all(checks.values()) and main["bitwise_identical"]
                           and (not tail or tail["bitwise_identical"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True, help="Directory containing problem.json")
    parser.add_argument("--scene", type=Path, required=True, help="Trusted compiled scene directory")
    args = parser.parse_args()
    try:
        report = replay(args.problem, args.scene)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
