"""Export one trusted scene on the equipped simulator machine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from long_horizon_vla.benchmark import binding, evalworld, records, state_io
from long_horizon_vla.benchmark.config import file_sha256, read_json, write_json
from long_horizon_vla.benchmark.native_format import FILES, FORMAT, INPUTS, support_surface
from long_horizon_vla.benchmark.native_scene import clear_source_paths
from long_horizon_vla.utils import momanip_chassis_cylinder as cylinder


def export(problem: Path, bundle: Path, out: Path) -> dict:
    """Freeze the compiled model and navigation geometry before any command runs."""
    info = read_json(problem / "problem.json")
    kind = records.replay_kind(problem, info)
    if kind not in ("expert", "evaluation_only"):
        raise ValueError("Export requires a certificate matching the packaged initial state")
    if problem.name != info["problem_id"] or problem.parent.name != "problems":
        raise ValueError("Expected PACKAGE/problems/ID")
    if out.exists():
        raise FileExistsError(out)
    if not binding.check(info["asset_binding"], bundle)["checked"]:
        raise ValueError("The package does not bind its assets by file")
    state, arrays, _, _ = state_io.load_state(problem)
    dataset = problem.parent.parent / "datasets" / problem.name
    seed = info["seed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp)
        links = evalworld.bind(dataset, bundle=bundle, runtime=temp / "runtime",
                               scene=info["scene"]["registry_key"], split=info["split"])
        world = evalworld.build(links, dataset, seed=seed, max_steps=10)
        try:
            evalworld.restore(world, seed=seed)
            if not np.array_equal(evalworld.integration_state(world.env), state):
                raise ValueError("Restored integration state differs from package")
            actual = evalworld.model_state(world.env)
            if set(actual) != set(arrays) or any(not np.array_equal(a, actual[k]) for k, a in arrays.items()):
                raise ValueError("Restored model differs from package")
            folder = temp / "scene"
            folder.mkdir()
            inputs = tuple(name for name in INPUTS if kind == "expert" or name != "certificate/certify.json")
            manifest = _save(world, problem, folder, inputs)
            write_json(folder / "scene.json", manifest)
        finally:
            world.env.close()
        folder.rename(out)
    return manifest


def _save(world, problem, folder, inputs):
    import mujoco

    env = world.env
    sim = env._require_simulator()
    model = sim.model._model
    robot = sim.get_robot(env.robot_prim_path)
    if model.nplugin:
        raise ValueError("Scenes with plugins cannot be exported")
    mujoco.mj_saveModel(model, str(folder / "model.mjb"), None)
    clear_source_paths(model, folder / "model.mjb")
    rules = evalworld.cylinder_rules(read_json(problem / "certificate" / "benchmark.json"))
    task = world.task.task_info
    grid, movables = cylinder.world_geometry(env, world.episode.episode_init, task, rules)
    np.save(folder / "clearance.npy", grid._static_clearance, allow_pickle=False)
    return {
        "format": FORMAT,
        "support_surface": support_surface(world.task),
        "problem_id": problem.name,
        "mujoco": mujoco.__version__,
        "robot_prim_path": str(env.robot_prim_path),
        "root_body_name": str(robot.root_body_name),
        "target_prim_path": task.get("target_prim_path"),
        "rules": rules.to_json(),
        "resolution": grid.resolution,
        "origin": grid.world_min_xy,
        "obstacles": grid._dynamic_obbs,
        "movables": movables,
        "files": {name: file_sha256(folder / name) for name in FILES},
        "inputs": {name: file_sha256(problem / name) for name in inputs},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("problem", "bundle", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    manifest = export(args.problem.resolve(), args.bundle.resolve(), args.out.resolve())
    print(json.dumps({"problem_id": manifest["problem_id"], "files": manifest["files"]}))


if __name__ == "__main__":
    main()
