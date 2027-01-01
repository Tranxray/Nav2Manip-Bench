"""Per-draw cleanup selection and synchronized live scene switching.

Only the winning removal set gets full visuals and native physics. Navigation
probes are disposable, cheap freemap worlds. The existing task owns retries.
"""

import hashlib
import json
import tempfile
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import replace
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path

import numpy as np
from shapely.geometry import shape

from long_horizon_vla.task.native_cleanup_selection import NativeCleanupSelector
from long_horizon_vla.task.native_scene_cleanup import NativeCleanupConfig
from long_horizon_vla.task.native_scene_variant import (
    cleared_freemap,
    converter,
    verify_scene_variant,
    write_variant_scene_config,
)
from long_horizon_vla.task.native_source_collision import build_scene_variant
from long_horizon_vla.task.native_support_layout import NativeLayoutSamplingError
from long_horizon_vla.task.native_support_runtime import (
    NativeSupportRuntime,
    native_line_of_sight,
)


def replace_scene_object(simulator, config):
    """Replace the scene registry entry and reattach sensors lost by rebuilding XML."""
    from long_horizon_vla.task.native_static_flex_cache import (
        release_static_flex_cache,
    )

    release_static_flex_cache()
    old = simulator._get_object_entry(config.prim_path)

    def finish_rebuild():
        with simulator.lock:
            for entry in simulator._sensors.values():
                entry["instance"]._attach_to_parent()
            # reset clears simulator.model/data, but registered objects retain
            # their bindings until initialize has compiled the replacement.
            # The detached scene also survives here for rollback. Release only
            # runtime handles; config/XML and instances remain reconstructible.
            instances = [old["instance"]]
            for store in (*simulator._object_stores(), simulator._sensors):
                instances.extend(entry["instance"] for entry in store.values())
            for instance in instances:
                for field in ("model", "data"):
                    if hasattr(instance, field):
                        setattr(instance, field, None)
            simulator.reset(reload_world=True)

    try:
        simulator.remove_object(config.prim_path)
        simulator.add_object(config)
        finish_rebuild()
    except Exception:
        if simulator.has_object(config.prim_path):
            simulator.remove_object(config.prim_path)
        simulator.add_object(old["config"], object_instance=old["instance"])
        finish_rebuild()
        raise


class AutomaticNativeCleanup:
    def __init__(self, task, env):
        if task._native_scene_variant is not None:
            raise ValueError(
                "Automatic cleanup requires the original scene, not a prepared variant"
            )
        self.task = task
        self.original_runtime = task._native_runtime
        self.original_scene_config = Path(env.scene_config_path).resolve()
        self.scene = json.loads(self.original_scene_config.read_text())
        obj = next(
            o
            for o in self.scene["objects"]
            if o.get("semantic_label") == "astranavsim_scene"
        )
        self.source = Path(obj["usd_path"]).parent.parent
        self.source_mjcf = Path(obj["mjcf_path"])
        self.original_navmesh = task.config.navmesh_path
        self.original_obstacles = task.config.scene_obstacle_aabbs_path
        self.original_inventory_root = task.config.native_support_inventory_root
        self.original_object_config = (
            env._require_simulator()
            ._get_object_entry(obj["prim_path"])["config"]
            .model_copy(deep=True)
        )
        self.freemap = np.load(scene_file(self.source, 'freemap'))
        self.root = Path(task.config.native_cleanup_cache_root).resolve()
        if self.root.is_relative_to(self.source.resolve()):
            raise ValueError("Cleanup cache must be outside the original scene")
        self.root.mkdir(parents=True, exist_ok=True)
        self.cleanup_config = (
            NativeCleanupConfig(
                clear_workspace=True,
                max_surface_instances=12,
                max_approach_removals=6,
                max_approach_candidates=8,
                approach_distance_m=1.5,
            )
            if task.config.native_cleanup_policy == "workspace"
            else NativeCleanupConfig()
        )
        self.selector = NativeCleanupSelector(self.original_runtime, self.cleanup_config)
        self.grids = OrderedDict()
        self.live_grids = OrderedDict()
        self.variants = {}
        self.variant_paths = {}

    def _grid(self, surfaces=(), chairs=()):
        from .momanip.traversability_grid import MujocoTraversabilityGrid

        key = tuple(sorted((*surfaces, *chairs)))
        if key in self.grids:
            self.grids.move_to_end(key)
            return self.grids[key]
        source = self.source_mjcf
        if key:
            # Unique private directories: concurrent collection workers never
            # consume half-written navigation products from another worker.
            output = Path(tempfile.mkdtemp(prefix="navigation-", dir=self.root))
            (output / "SceneMeta").mkdir()
            mjcf = output / "Mujoco"
            mjcf.mkdir()
            free, _ = cleared_freemap(
                self.freemap, self.original_runtime.index.meshes, key
            )
            np.save(output / "SceneMeta/freemap.npy", free, allow_pickle=False)
            conv, cfg = converter(), converter().CleanerConfig()
            collisions = conv._export_occupancy_floor(output, mjcf, cfg)
            collisions += conv._export_freemap_obstacles(output, mjcf)
            source = conv.write_mjcf(
                mjcf,
                "cleanup_navigation_probe",
                {"collisions": collisions, "visual_chunks": []},
            )
        c = self.task.config
        grid = MujocoTraversabilityGrid(
            source_mjcf=source,
            resolution=c.vln_traversability_grid_resolution_m,
            collision_z_min=c.vln_traversability_collision_z_min_m,
            collision_z_max=c.vln_traversability_collision_z_max_m,
        )
        self.grids[key] = grid
        while len(self.grids) > 8:
            self.grids.popitem(last=False)
        return grid

    def _navigation_checker(self, targets):
        task, cfg = self.task, self.task.config
        baseline = self._grid()
        footprint = task._rectangle_perimeter_points_xy(
            front=cfg.no_far_spawn_wall_route_envelope_front,
            back=cfg.no_far_spawn_wall_route_envelope_back,
            half_width=cfg.no_far_spawn_wall_route_envelope_half_width,
            step=cfg.no_far_spawn_wall_route_envelope_step,
        )
        center = np.mean([o.center_xyz[:2] for o in targets.objects], axis=0)
        ghost = bool(cfg.vln_ghost_global_navigation)
        route_radius = max(cfg.vln_hard_clearance_m, cfg.vln_route_footprint_radius_m)
        starts = baseline.sample_positions(
            task._rng,
            count=4,
            footprint_radius=(
                route_radius
                if ghost
                else float(np.linalg.norm(footprint, axis=1).max())
            ),
            obstacle_clearance=cfg.vln_traversability_obstacle_clearance_m,
            target_xy=center,
            distance_min=cfg.vln_start_target_distance_min,
            distance_max=cfg.vln_start_target_distance_max,
            spacing=0.75,
        )
        deadline = time.monotonic() + cfg.native_cleanup_navigation_timeout_s

        def check(surfaces, chairs, layout):
            if time.monotonic() >= deadline:
                return {"status": "budget_exhausted"}
            if not starts:
                # Chairs next to the table cannot justify inventing a distant
                # spawn. This draw is uncertain; let normal resampling proceed.
                return {"status": "no_sampled_start"}
            grid = self._grid(surfaces, chairs)
            task._vln_traversability = grid
            old_target = task._target_prim_path
            old_stand_guide = getattr(task, "_native_stand_filter_override", None)
            uncertain = False
            failures = Counter()
            stand_count = 0
            try:
                if getattr(task, "agent", None) is not None:
                    from long_horizon_vla.task.native_stand_clearance import (
                        make_native_stand_clearance,
                    )

                    # The new layout is published only after this check. Bind
                    # its actual remaining geometry explicitly; consulting
                    # task._native_layout here can skip stow validation or use
                    # the previous draw's support instead.
                    patch = self.original_runtime.sampler.patch_map[
                        layout.target_support_id
                    ]
                    remaining = self.original_runtime.index.excluding_instances(
                        set(surfaces) | set(chairs)
                    )
                    task._native_stand_filter_override = make_native_stand_clearance(
                        task, patch, remaining
                    )
                for start in starts:
                    routes = []
                    for target in layout.objects:
                        task._target_prim_path = target.prim_path
                        stands = task._vln_pick_goal_candidates(
                            target_xy=np.asarray(target.center_xyz[:2]),
                            start_xy=start,
                            placement_mode=target.support_instance_path,
                            footprint_radius=cfg.furniture_footprint_radius,
                            deadline=deadline,
                        )
                        stand_count += len(stands)
                        if not stands:
                            failures["no_workspace_guide_stand"] += 1
                        found = None
                        for stand in stands:
                            if time.monotonic() >= deadline:
                                return {"status": "budget_exhausted"}
                            goal = np.asarray(stand["goal_xy"])
                            yaw = float(
                                stand.get(
                                    "robot_yaw",
                                    np.arctan2(
                                        *(np.asarray(target.center_xyz[:2]) - goal)[
                                            ::-1
                                        ]
                                    ),
                                )
                            )
                            if ghost:
                                # Match the production distant prefix. A coarse
                                # cleanup probe must not impose physical SE(2)
                                # turning constraints on kinematic ghost motion.
                                # The candidate still passes the task's exact
                                # stand-pose check; the existing reset/online
                                # planner validates the physical local suffix.
                                route = grid.plan_path(
                                    start,
                                    goal,
                                    footprint_radius=route_radius,
                                    obstacle_clearance=cfg.vln_traversability_obstacle_clearance_m,
                                    clearance_cost_weight=cfg.vln_clearance_cost_weight,
                                    preferred_clearance=cfg.vln_preferred_clearance_m,
                                    heuristic_weight=cfg.vln_heuristic_weight,
                                )
                            else:
                                route = grid.plan_path_se2_rectangle(
                                    start,
                                    goal,
                                    footprint_local_xy=footprint,
                                    final_yaw=yaw,
                                    start_yaw=0.0,
                                    deadline=min(deadline, time.monotonic() + 2.0),
                                )
                            if route is not None:
                                found = {
                                    "target": target.object_id,
                                    "start": start.tolist(),
                                    "start_yaw": None if ghost else 0.0,
                                    "goal": goal.tolist(),
                                    "goal_yaw": yaw,
                                    "metrics": dict(grid.last_path_metrics),
                                }
                                break
                            failures[
                                grid.last_path_metrics.get("failure_reason", "unknown")
                            ] += 1
                            if grid.last_path_metrics.get("failure_reason") in {
                                "timeout",
                                "deadline_exceeded",
                                "se2_timeout",
                            }:
                                uncertain = True
                        if found is None:
                            break
                        routes.append(found)
                    if len(routes) == len(layout.objects):
                        return {
                            "status": "passed",
                            "routes": routes,
                            "ghost_global_navigation": ghost,
                            "validation_scope": "global_route_and_guide_stand",
                            "physical_local_suffix_validated": False,
                            "robot_execution_validated": False,
                        }
                return {
                    "status": "budget_exhausted" if uncertain else "blocked",
                    "sampled_starts": [p.tolist() for p in starts],
                    "checked_stands": stand_count,
                    "failures": dict(failures),
                }
            finally:
                task._target_prim_path = old_target
                task._native_stand_filter_override = old_stand_guide

        return check

    def _target_pose_filter(self, patch, proposal):
        """Guide placement retries without blacklisting supports or choosing cleanup.

        The optimistic map may clear every eligible chair during this hint only.
        Actual selection still enforces the configured removal budget and checks
        the fixed A/B poses together. A hint timeout falls back to ordinary draws.
        """
        task = self.task
        grid = self._grid(
            tuple(item.path for item in proposal.surface_items),
            tuple(item.path for item in proposal.approach_candidates),
        )
        bounds = np.asarray(shape(patch["support_polygon"]).bounds)
        obb = ((bounds[:2] + bounds[2:]) / 2, np.eye(2), (bounds[2:] - bounds[:2]) / 2)
        deadline = time.monotonic() + min(
            10.0, task.config.native_cleanup_navigation_timeout_s
        )
        diagnostics = {"checked": 0, "rejected_poses": 0, "unchecked_after_timeout": 0}
        task.task_info["native_target_pose_guidance"] = diagnostics
        from long_horizon_vla.task.native_stand_clearance import (
            make_native_stand_clearance,
        )

        preparation_started = time.monotonic()
        removed = {
            item.path
            for item in (*proposal.surface_items, *proposal.approach_candidates)
        }
        optimistic_index = self.original_runtime.index.excluding_instances(removed)
        guide = (
            make_native_stand_clearance(
                task,
                patch,
                optimistic_index,
            )
            if getattr(task, "agent", None) is not None
            else None
        )
        diagnostics["preparation_seconds"] = time.monotonic() - preparation_started

        stand_cache = {}

        def check_hint_budget():
            from long_horizon_vla.task.native_pose_guidance import (
                exhausted_occluded_pose_draw,
            )

            if time.monotonic() < deadline:
                return False
            if getattr(
                task.config, "native_retry_exhausted_pose_hints", False
            ) and exhausted_occluded_pose_draw(diagnostics):
                diagnostics["budget_outcome"] = "retry_current_layout_draw"
                raise NativeLayoutSamplingError(
                    "native_pose_hint_draw_budget",
                    {
                        "support_id": patch["patch_id"],
                        "scope": "one_layout_draw",
                        **diagnostics,
                    },
                )
            return True

        def stands_for(asset, xy):
            key = asset.object_id, *map(float, xy)
            if key in stand_cache:
                return stand_cache[key]
            if check_hint_budget():
                diagnostics["unchecked_after_timeout"] += 1
                return None
            attrs = {
                "_vln_traversability": grid,
                "_active_platform_obb": obb,
                "_active_platform_access_axis": None,
                "_active_platform_access_dir_xy": None,
                "_target_prim_path": asset.prim_path,
                "_native_stand_filter_override": guide,
            }
            previous = {name: getattr(task, name, None) for name in attrs}
            try:
                for name, value in attrs.items():
                    setattr(task, name, value)
                stands = task._vln_pick_goal_candidates(
                    target_xy=np.asarray(xy),
                    start_xy=obb[0],
                    placement_mode=patch["instance_path"],
                    footprint_radius=task.config.furniture_footprint_radius,
                    deadline=deadline,
                )
                visible_stands = []
                for stand in stands:
                    if check_hint_budget():
                        # Keep an unchecked stand as uncertain; no permanent
                        # rejection follows from a bounded visibility probe.
                        visible_stands.append(stand)
                        continue
                    visible, report = native_line_of_sight(
                        optimistic_index,
                        [
                            *stand["goal_xy"],
                            task.config.vln_visibility_observer_height_m,
                        ],
                        [
                            *xy,
                            patch["z"]
                            + task.config.vln_visibility_target_height_offset_m,
                        ],
                    )
                    visibility_key = "visible_stands" if visible else "occluded_stands"
                    diagnostics[visibility_key] = diagnostics.get(visibility_key, 0) + 1
                    if visible:
                        visible_stands.append(stand)
                    else:
                        diagnostics["last_occluder"] = report.get("hit_instance_path")
                stands = visible_stands
                diagnostics["checked"] += 1
                diagnostics["rejected_poses"] += not bool(stands)
                stand_cache[key] = stands
                return stands
            finally:
                for name, value in previous.items():
                    setattr(task, name, value)

        from long_horizon_vla.task.momanip.grasp_library import load_grasp_library
        from long_horizon_vla.task.native_pose_guidance import NativeTargetPoseGuide

        def library(asset):
            cache = task._grasp_library_cache
            if asset.object_id not in cache:
                cache[asset.object_id] = load_grasp_library(
                    asset.object_id, root=task.config.grasp_library_root
                )
            return cache[asset.object_id]

        return NativeTargetPoseGuide(
            stands_for,
            library,
            safe_width=task.config.grasp_max_gripper_width
            - max(0.0, task.config.grasp_width_safety_margin),
            align_orientation=task.config.use_grasp_library
            and task.config.platform_wall_spawn_align_object_yaw_for_grasp,
        )

    def _materialize(self, selection):
        key = (
            selection.targets.target_support_id,
            selection.surface_paths,
            selection.approach_paths,
        )
        if not selection.surface_paths and not selection.approach_paths:
            return None, self.original_scene_config, self.original_runtime
        if key not in self.variants:
            if key in self.variant_paths:
                path = self.variant_paths[key]
                output = path.parent
                manifest = verify_scene_variant(output / "variant.json")
            else:
                # Isolate concurrent workers and publish a reusable path only
                # after every artifact has been built and verified.
                parent = Path(tempfile.mkdtemp(prefix="selected-", dir=self.root))
                output = parent / "scene"
                manifest = build_scene_variant(
                    self.source,
                    self.original_runtime.inventory,
                    key[0],
                    key[1],
                    key[2],
                    output,
                    cleanup_config=self.cleanup_config,
                )
                path = write_variant_scene_config(self.scene, manifest, output)
                self.variant_paths[key] = path
            runtime = NativeSupportRuntime(
                output / "inventory/scenes/scene.json",
                manifest["visual_usd"],
                self.original_runtime.asset_specs,
                self.task._native_config,
                radius=self.task.config.native_collision_radius_m,
                max_triangles=self.task.config.native_collision_max_triangles,
                shared_assets=self.original_runtime.assets,
                shared_scene_index=(self.original_runtime.index
                    if getattr(self.task.config, 'native_share_scene_geometry', False) else None),
                compact_candidate_dofs=getattr(
                    self.task.config, 'native_compact_candidate_dofs', False),
                collision_backend=self.task.config.native_collision_backend,
                static_flex_cache=getattr(
                    self.task.config, "native_static_flex_cache", False
                ),
            )
            self.variants[key] = (manifest, path, runtime)
            # Runtime indexes are substantial. Disk artifacts remain replayable;
            # do not retain every historical variant in a long collection job.
            if len(self.variants) > 2:
                self.variants.pop(next(iter(self.variants)))
        result = self.variants[key]
        verify_scene_variant(Path(result[1]).parent / "variant.json")
        return result

    def _release_inactive_compiled_models(self, live_model):
        # NativeSupportRuntime.install only reuses a model when it is the live
        # simulator model. Keeping old models in the geometry/variant cache
        # cannot avoid compilation, but can retain multiple large flex worlds.
        runtimes = [self.original_runtime]
        runtimes.extend(entry[2] for entry in self.variants.values())
        for runtime in runtimes:
            if runtime.model is not live_model:
                runtime.model = None

    def _activate(self, env, manifest, path, runtime):
        from .momanip.navmesh_sampler import MomanipNavmeshSampler

        task, simulator = self.task, env._require_simulator()
        if Path(env.scene_config_path).resolve() != path.resolve():
            config = self.original_object_config.model_copy(deep=True)
            if manifest is not None:
                config.usd_path, config.mjcf_path = (
                    Path(manifest["visual_usd"]),
                    Path(manifest["mjcf"]),
                )
            # Replacement releases registry bindings and reset clears simulator
            # handles before compiling. Runtime caches must release theirs
            # first too, otherwise the old large world survives that compilation.
            # Same-world reuse does not enter this branch. On rollback these
            # cache entries remain invalid; the simulator rebuilds the old world.
            self._release_inactive_compiled_models(None)
            # This cache's identity key is also a strong model reference.
            # A replacement (including rollback) recompiles the world, so its
            # navigation geometry must be regenerated on the next install.
            task._native_navigation_geometry = None
            replace_scene_object(simulator, config)
            for i, obj in enumerate(simulator.config.scene_config.objects):
                if obj.prim_path == config.prim_path:
                    simulator.config.scene_config.objects[i] = config
            env.scene_config_path = path
        # Scene replacement succeeded; its old model is no longer reusable.
        # Leave the live model intact for same-world target assignment reuse.
        self._release_inactive_compiled_models(simulator.model._model)
        task.config.navmesh_path = (
            manifest["navmesh"] if manifest else self.original_navmesh
        )
        task.config.native_support_inventory_root = (
            manifest["inventory_root"] if manifest else self.original_inventory_root
        )
        task.config.scene_obstacle_aabbs_path = (
            str(path.parent / "Mujoco/scene_obstacle_aabbs.json")
            if manifest
            else self.original_obstacles
        )
        state = deepcopy(task._navmesh_sampler._rng.bit_generator.state)
        task._navmesh_sampler = MomanipNavmeshSampler(
            task.config.navmesh_path,
            seed=task.config.seed,
            footprint_radius=task.config.floor_footprint_radius,
            obstacle_clearance=task.config.nav_obstacle_clearance,
        )
        task._navmesh_sampler._rng.bit_generator.state = state
        task._scene_obstacle_aabbs_xyz = task._load_scene_obstacle_aabbs(
            task.config.scene_obstacle_aabbs_path
        )
        task._navmesh_sampler.set_static_obstacle_aabbs(task._scene_obstacle_aabbs_xyz)
        task._native_runtime = runtime
        task._native_scene_variant = (
            None
            if manifest is None
            else {
                **{
                    k: manifest[k]
                    for k in (
                        "variant_id",
                        "target_support_id",
                        "removed_surface",
                        "removed_approach",
                        "visual_usd",
                        "mjcf",
                        "navmesh",
                        "variant_scan_fingerprint",
                    )
                },
                "manifest_path": str(path.parent / "variant.json"),
            }
        )
        self._bind_live_navigation(env)

    def _bind_live_navigation(self, env):
        """Reuse the full immutable scene model, never a cleanup probe model."""
        from .momanip.traversability_grid import MujocoTraversabilityGrid

        task = self.task
        source = MujocoTraversabilityGrid.source_mjcf_from_scene_config(
            env.scene_config_path
        ).resolve()
        cfg = task.config
        key = (
            str(source),
            cfg.vln_traversability_grid_resolution_m,
            cfg.vln_traversability_collision_z_min_m,
            cfg.vln_traversability_collision_z_max_m,
        )
        grid = self.live_grids.get(key)
        if grid is None:
            # The unmodified navigation checker already compiled this exact
            # source with the same task config. Removal probes have a different
            # MJCF and must never replace the full scene's ray/projection model.
            original = self.grids.get(())
            if (
                original is not None
                and original.source_mjcf.resolve() == source
                and original.resolution == max(float(key[1]), 0.01)
                and original.collision_z_min == float(key[2])
                and original.collision_z_max == float(key[3])
            ):
                grid = original
            else:
                task._vln_traversability_source_mjcf = None
                task._bind_vln_traversability(env)
                grid = task._vln_traversability
            self.live_grids[key] = grid
            while len(self.live_grids) > 2:
                self.live_grids.popitem(last=False)
        self.live_grids.move_to_end(key)
        grid.set_dynamic_obbs([])
        task._vln_traversability = grid
        task._vln_traversability_source_mjcf = str(source)
        task.task_info["vln_traversability_source_mjcf"] = str(source)

    def restore_original(self, env):
        """A new added-platform group starts from the unmodified scene.

        Snapshot replay never calls this hook: A/B and recovery retain the same
        variant and collision model for their captured native group.
        """
        self._activate(env, None, self.original_scene_config, self.original_runtime)
        self.task._native_cleanup_selection = None

    def sample_and_activate(self, env):
        task = self.task
        task._native_cleanup_selection = None
        task._native_runtime = self.original_runtime
        targets, proposal = self.selector.draw_targets(
            task._rng,
            task._native_group_choice,
            target_support_id=getattr(task.config, "native_validation_support_id", None),
            pose_filter_factory=self._target_pose_filter,
        )
        task._bind_native_supports(targets)
        task._vln_traversability = self._grid()
        task._set_vln_active_platform_obstacle()
        try:
            selection = self.selector.select(
                targets, proposal, self._navigation_checker(targets)
            )
        except NativeLayoutSamplingError as exc:
            report = {
                "target_draw": targets.payload(),
                "failure": exc.reason,
                "diagnostics": exc.diagnostics,
            }
            task.task_info["native_cleanup_selection_failure"] = report
            (
                self.root / f"failed-draw-{targets.layout_id}-{time.time_ns()}.json"
            ).write_text(json.dumps(report, indent=2))
            raise
        manifest, path, runtime = self._materialize(selection)
        # Recheck against the final geometry and sample background after chair
        # selection: no object can be placed on a chair that is then deleted.
        for obj in targets.objects:
            _, reason = runtime.sampler.geometry.check(
                obj.support_id,
                runtime.assets[obj.object_id],
                obj.yaw_deg,
                obj.center_xyz[:2],
            )
            if reason:
                raise NativeLayoutSamplingError(
                    "cleanup_final_pose_mismatch", {"reason": reason}
                )
        background = runtime.sampler.sample_background(
            task._rng,
            existing_objects=targets.objects,
            excluded_support_ids=(targets.target_support_id,),
        )
        diagnostics = Counter(dict(targets.sampling_diagnostics))
        diagnostics.update(dict(background.sampling_diagnostics))
        layout = replace(
            targets,
            scan_fingerprint=runtime.inventory["scan_fingerprint"],
            objects=(*targets.objects, *background.objects),
            requested_background_count=background.requested_count,
            eligible_support_count=background.eligible_support_count,
            sampling_diagnostics=tuple(sorted(diagnostics.items())),
        )
        self._activate(env, manifest, path, runtime)
        task._native_cleanup_selection = selection.payload()
        task._native_cleanup_selection["layout_id"] = layout.layout_id
        digest = hashlib.sha256(
            json.dumps(task._native_cleanup_selection, sort_keys=True).encode()
        ).hexdigest()
        (self.root / f"selection-{digest}.json").write_text(
            json.dumps(
                {
                    **task._native_cleanup_selection,
                    "scene_config": str(path),
                    "layout": layout.payload(),
                },
                indent=2,
            )
        )
        return layout
