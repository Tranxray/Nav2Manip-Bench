"""Bind the shared chassis motion rules to a live scene and navigation grid."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from long_horizon_vla.runtime.cylinder import (
    CylinderMap, CylinderRules, Prefix, body_owners, chassis_xy, exact_command,
    prim_aabb, prim_obb, robot_overlaps,
    closed_loop_rules as closed_loop_rules,
    _targets as _targets, _widths as _widths,
)


def mounted_path(path: Path | str) -> Path:
    """A recorded asset path in the mounted package (MOMANIP_ASSET_BUNDLE_ROOT).

    Episodes and scene configs record the package's authored absolute paths; a
    copy of the package reads its own
    files. On the package itself the path is unchanged.
    """
    from long_horizon_vla.common.asset_bundle import configured_bundle

    bundle = configured_bundle()
    return Path(bundle.rebase_path(str(path)) if bundle is not None else path)


def cleanup_file(cleanup: dict[str, Any], kind: str) -> Path:
    """A cleanup variant's ``usd`` or ``mjcf``: the one the evaluator's binding verified.

    Use the materialized files from the verified binding when available.
    The recorded path may refer to a cache outside the package.
    """
    binding = os.environ.get("MOMANIP_EVAL_ASSET_BINDING")
    if binding and cleanup.get("variant_id"):
        audit = json.loads(Path(binding).read_text())
        files = audit.get("cleanup_files") or {}
        if audit.get("cleanup_variant") == cleanup["variant_id"] and files.get(kind):
            return mounted_path(files[kind])
    return mounted_path(cleanup[kind])


def navigation_mjcf(episode_init: dict[str, Any], scene_config_path: Path | str | None) -> Path:
    """The scene MJCF the planner's freemap was built from (the cleanup variant when enabled)."""
    cleanup = episode_init.get("scene_cleanup") or {}
    if cleanup.get("enabled") and cleanup.get("mjcf"):
        return cleanup_file(cleanup, "mjcf")
    if scene_config_path is None:
        raise RuntimeError("chassis cylinder needs the scene config or the recorded cleanup MJCF")
    from long_horizon_vla.task.momanip.traversability_grid import MujocoTraversabilityGrid

    return mounted_path(MujocoTraversabilityGrid.source_mjcf_from_scene_config(scene_config_path))


_GRIDS: dict[tuple, Any] = {}


def scene_grid(source_mjcf: Path, rules: CylinderRules):
    """The planner's grid class on the same MJCF; one per process and scene."""
    from long_horizon_vla.task.momanip.traversability_grid import MujocoTraversabilityGrid

    key = (Path(source_mjcf).resolve().as_posix(), rules.grid_resolution_m, rules.z_min_m, rules.z_max_m)
    if key not in _GRIDS:
        _GRIDS.clear()  # one large scene model at a time
        _GRIDS[key] = MujocoTraversabilityGrid(source_mjcf=Path(source_mjcf), resolution=rules.grid_resolution_m,
                                               collision_z_min=rules.z_min_m, collision_z_max=rules.z_max_m)
    return _GRIDS[key]


# --- MuJoCo geometry ------------------------------------------------------

def world_geometry(env, episode_init: dict[str, Any], task_info: dict[str, Any], rules: CylinderRules):
    """The planner's map for this episode: scene grid plus the live platforms; movable objects apart."""
    sim = env._require_simulator()
    model, data = sim.model._model, sim.data._data
    owners = body_owners(model)
    grid = scene_grid(navigation_mjcf(episode_init, getattr(env, "scene_config_path", None)), rules)
    platforms = sorted({str(p["prim_path"]) for p in task_info.get("platforms") or [] if p.get("prim_path")}
                       | ({str(task_info["active_platform"]["prim_path"])}
                          if (task_info.get("active_platform") or {}).get("prim_path") else set()))
    obbs = [obb for obb in (prim_obb(model, data, owners, p, rules) for p in platforms) if obb is not None]
    grid.set_dynamic_obbs(obbs)
    objects = [str(o["prim_path"]) for o in task_info.get("objects") or [] if o.get("prim_path")]
    movables = {p: box for p in objects if (box := prim_aabb(model, data, owners, p)) is not None}
    return grid, movables


def world_map(env, episode_init: dict[str, Any], task_info: dict[str, Any], rules: CylinderRules) -> CylinderMap:
    grid, movables = world_geometry(env, episode_init, task_info, rules)
    return CylinderMap(clearance=grid.clearance_at,
                       radius_m=rules.radius_m, step_m=rules.grid_resolution_m, movables=movables,
                       z_band=(rules.z_min_m, rules.z_max_m))


class ClosedLoop:
    """The sliding cylinder while an episode is generated (training data).

    The evaluator's rule (``benchmark.evalworld.execute``) on the planner's live
    commands: while the planner drives its ghost VLN prefix (``ghost()``, the
    state a replay reads from the contacts-off stamp) the chassis target becomes
    where the cylinder can go. The first command that moves anything else, or
    the end of the ghost, switches to exact geometry; an overlap there, a
    handoff lag or a movable object passed through sets ``failure`` and the env
    ends the episode. The env records the planner's command before this
    filter, so the recorded action is the expert's and the state the slid one.
    """

    def __init__(self, env, ghost: Callable[[], bool], rules: CylinderRules | None = None) -> None:
        self.env, self.ghost = env, ghost
        self.rules = rules or CylinderRules()
        self.prefix: Prefix | None = None
        self.index = 0
        self.contacts_restored = False
        self.failure: str | None = None

    def command(self, command):
        index, self.index = self.index, self.index + 1
        if command is None or self.failure is not None:
            return command
        ghost = bool(self.ghost())
        if self.prefix is None:
            if not ghost:
                return command
            task_info = self.env.task.task_info
            self.prefix = Prefix(world_map(self.env, task_info, task_info, self.rules), self.rules)
        prefix = self.prefix
        sim = self.env._require_simulator()
        model, data = sim.model._model, sim.data._data
        if prefix.switched_at is None and (not ghost or prefix.moves_other_parts(command)):
            if ghost:  # the planner still drives the prefix: exact geometry from here, as a replay
                switched = self.env.set_robot_collision_enabled(True)
                if not switched.get("ok"):
                    raise RuntimeError(f"robot contacts did not switch at command {index}: {switched}")
                self.contacts_restored = True
            prefix.switched_at = index
            prefix.switch_overlaps = robot_overlaps(
                model, data, body_owners(model), str(self.env.robot_prim_path),
                ignore_prims=[self.env.task.task_info.get("target_prim_path")],
                tolerance_m=self.rules.switch_overlap_tolerance_m)
            violations = prefix.violations()
            if violations:
                self.failure = violations[0]
                return command
        if prefix.switched_at is None:
            return prefix.apply(command, chassis_xy(model, data), index)
        return exact_command(command) if ghost else command

    def stats(self) -> dict[str, Any] | None:
        if self.prefix is None:
            return None
        return {**self.prefix.stats(), "closed_loop": True, "failure": self.failure,
                "contacts_restored_during_ghost": self.contacts_restored}
