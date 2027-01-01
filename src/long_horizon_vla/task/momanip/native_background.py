"""Native background object lifecycle, recording, and cleanup-world retention."""
from copy import deepcopy
from dataclasses import replace

from shapely.geometry import shape
from shapely.ops import unary_union
from uuid import NAMESPACE_URL, uuid5

from long_horizon_vla.task.native_background_layout import background_sampler, sample_per_support_background, discover_background_inventory
from long_horizon_vla.task.native_support_layout import NativePlacementGeometry
from long_horizon_vla.app.task.momanip.native_support_surfaces import DiscoveryConfig
from .momanip_clutter_layout import ClutterObjectPlacement, ClutterPlatformPlacement


class NativeBackgroundMixin:
    native_background_visual_only = True

    def _object_payload(self, spec, *, is_target):
        payload = super()._object_payload(spec, is_target=is_target)
        audit = getattr(self, '_native_background_sampling', None) or {}
        source_id = audit.get('instance_source_object_ids', {}).get(spec.object_id)
        if source_id is not None:
            payload['source_object_id'] = source_id
        return payload

    def _requires_unique_classes_on_support(self, support_prim):
        # Backgrounds need not be mutually distinguishable; all possible
        # targets on the selected platform retain the old language contract.
        return support_prim == self._active_platform_spec.prim_path

    def _candidate_prim_paths(self):
        return super()._candidate_prim_paths() | {
            spec.prim_path for spec in getattr(self, '_native_background_specs', ())}

    def _native_background_geometry(self, runtime=None):
        runtime = runtime or self._native_runtime
        cached = getattr(runtime, '_background_geometry', None)
        if cached is None:
            inventory = self._native_background_inventory(runtime)
            cached = runtime._background_geometry = NativePlacementGeometry(
                [*runtime.inventory['patches'], *inventory['patches']], runtime.index,
                DiscoveryConfig(**inventory['config']))
        return cached

    def _native_background_inventory(self, runtime):
        original = self._native_cleanup.original_runtime
        full = discover_background_inventory(original)
        owners = {m.instance_path for m in runtime.index.meshes}
        return {**full, 'patches': [p for p in full['patches'] if p['instance_path'] in owners]}

    def _native_patch(self, support_id):
        # Background support IDs deliberately need not occur in reviewed targets.
        reviewed = self._native_runtime.sampler.patch_map
        return reviewed[support_id] if support_id in reviewed else self._native_background_geometry().patches[support_id]

    def _sample_native_background(self):
        self._native_background_specs = []
        self._native_background_assets = {}
        self._native_background_sampling = None
        if self.config.native_background_objects_max == 0 or self.config.native_single_target:
            return
        runtime = self._native_runtime
        inventory = self._native_background_inventory(runtime)
        target_patch = runtime.sampler.patch_map[self._native_layout.target_support_id]
        # Use all faces of the target furniture, not just the selected patch.
        exclusion_polygon = unary_union([shape(target_patch['support_polygon']), *[
            shape(p['support_polygon']) for p in inventory['patches']
            if p['instance_path'] == target_patch['instance_path']]])
        # Props must survive EVERY existing cleanup option. Filter props rather
        # than deleting or reranking task plans to accommodate decoration.
        removed = {path for selection in self._native_cleanup_candidates
                   for path in (*selection.surface_paths, *selection.approach_paths)}
        inventory = {**inventory, 'patches': [p for p in inventory['patches']
                                            if p['instance_path'] not in removed]}
        sampler = background_sampler(runtime, inventory)
        objects, audit = sample_per_support_background(
            sampler, deepcopy(self._rng), self._native_layout,
            minimum=self.config.native_background_objects_min,
            maximum=self.config.native_background_objects_max,
            target_patch=target_patch,
            exclusion_distance_m=self.config.native_background_exclusion_distance_m,
            exclusion_polygon=exclusion_polygon)
        # Fixed visual props sit on the surface; they do not simulate a drop.
        objects = tuple(replace(obj, position=(obj.position[0], obj.position[1],
            obj.position[2] - sampler.config.furniture_drop_offset)) for obj in objects)
        geometries = []
        for selection in self._native_cleanup_candidates:
            removed = set(selection.surface_paths) | set(selection.approach_paths)
            patches = [p for p in inventory['patches'] if p['instance_path'] not in removed]
            geometries.append(NativePlacementGeometry(patches,
                self._native_cleanup.original_runtime.index.excluding_instances(removed),
                DiscoveryConfig(**runtime.inventory['config'])))
        rejected = {o.object_id for o in objects if any(
            self._native_pose_geometry_reason(g, replace(o, object_id=
                audit['instance_source_object_ids'][o.object_id])) for g in geometries)}
        objects = tuple(o for o in objects if o.object_id not in rejected)
        for row in audit['surfaces']:
            retained = sum(o.support_id == row['support_id'] for o in objects)
            if retained != row['placed_count']:
                row['failures']['visual_cleanup_geometry_rejected'] = row['placed_count'] - retained
                row.update(placed_count=retained, status='placement_shortfall')
        audit['instance_source_object_ids'] = {k:v for k,v in audit['instance_source_object_ids'].items()
                                               if k not in rejected}
        audit.update(placed_count=len(objects), collision_policy='visual_only',
                     physics_policy='fixed_noncolliding', rng_policy='copied_task_rng')
        audit['inventory_fingerprint'] = self._native_background_inventory(runtime)['scan_fingerprint']
        audit['supports'] = list(sampler.patches)
        self._native_background_sampling = audit
        sources = {s.object_id: s for s in self._object_specs}
        for obj in objects:
            source_id = audit['instance_source_object_ids'][obj.object_id]
            source = sources[source_id]
            spec = replace(source, object_id=obj.object_id, prim_path=obj.prim_path,
                           asset_uuid=str(uuid5(NAMESPACE_URL, obj.object_id)))
            asset = runtime.assets[source_id]
            self._native_background_specs.append(spec)
            self._native_background_assets[obj.object_id] = replace(
                asset, geometry=replace(asset.geometry, object_id=obj.object_id), prim_path=obj.prim_path)
            self._spec_by_prim[spec.prim_path] = spec

        runtime.assets.update(self._native_background_assets)
        layout = replace(self._native_layout, objects=(*self._native_layout.objects, *objects),
                         requested_background_count=audit['requested_count'])
        candidates = [replace(selection, targets=layout) for selection in self._native_cleanup_candidates]
        selected = replace(self._native_selected_cleanup, targets=layout)
        self._native_layout = layout
        self._native_cleanup_candidates = candidates
        self._native_selected_cleanup = selected
        self._native_cleanup_selection = selected.payload()
        # Native furniture already exists in the scene: publish metadata only,
        # never spawn an extra platform or include backgrounds as A/B targets.
        by_prim = {o.support_instance_path: self._native_spec_for_patch(sampler.patch_map[o.support_id])
                   for o in objects}
        self._context_platform_specs = list(by_prim.values())
        self._context_platform_placements = [ClutterPlatformPlacement(
            p, 'context', (0., 0., 0., 0., 0., 0., 1.)) for p in by_prim]
        self._platform_spec_by_prim.update(by_prim)

    @staticmethod
    def _background_scene_configs(env, sim):
        scenes, seen = [], set()
        for scene in (env.scene_config, env.physics_config.scene_config,
                      env.render_config.scene_config, sim.config.scene_config):
            if scene is not None and id(scene) not in seen:
                scenes.append(scene)
                seen.add(id(scene))
        return scenes

    def _clear_native_background(self, env):
        specs = getattr(self, '_native_background_specs', ())
        if not specs:
            return
        sim = env._require_simulator()
        prims = {s.prim_path for s in specs}
        if getattr(env, 'renderer', None) is not None:
            from long_horizon_vla.app.render.momanip.native_scene_replay import apply_native_background_objects
            with env.renderer.lock:
                apply_native_background_objects(env.renderer, {}, scene_configs=self._background_scene_configs(env, sim))
        changed = False
        for spec in specs:
            if sim.has_object(spec.prim_path):
                # remove_object rebuilds the entire XML registry each time.
                # Batch the same operation for potentially hundreds of props.
                sim._pop_object_entry(spec.prim_path)
                changed = True
            self._spec_by_prim.pop(spec.prim_path, None)
        for scene in self._background_scene_configs(env, sim):
            scene.objects = [o for o in scene.objects if o.prim_path not in prims]
        runtimes = [self._native_runtime]
        if self._native_cleanup is not None:
            runtimes += [self._native_cleanup.original_runtime,
                         *(v[2] for v in self._native_cleanup.variants.values())]
        for runtime in runtimes:
            if runtime is not None:
                for spec in specs:
                    runtime.assets.pop(spec.object_id, None)
        self._native_background_specs = []
        self._native_background_assets = {}
        self._native_background_sampling = None
        if changed:
            from long_horizon_vla.task.native_static_flex_cache import release_static_flex_cache
            release_static_flex_cache()
            sim._rebuild_world_from_registry()
            for entry in sim._sensors.values():
                entry['instance']._attach_to_parent()
            sim.reset(reload_world=True)

    def _install_native_background(self, env):
        """Register bodies and visuals before native collision compilation."""
        specs = getattr(self, '_native_background_specs', ())
        if not specs:
            return
        from types import SimpleNamespace
        from long_horizon_vla.env.momanip_env import MomanipSceneEnv
        sim = env._require_simulator()
        temporary = SimpleNamespace(config=SimpleNamespace(object_specs=specs, platform_specs=[]))
        configs = MomanipSceneEnv._extra_scene_objects_from_task(temporary)
        sources = self._native_background_sampling['instance_source_object_ids']
        for config, spec in zip(configs, specs, strict=True):
            config.info['source_object_id'] = sources[spec.object_id]
        self._native_background_sampling['object_configs'] = [c.model_dump(mode='json') for c in configs]
        for config in configs:
            if not sim.has_object(config.prim_path):
                sim.add_object(config)
        for scene in self._background_scene_configs(env, sim):
            prims = {c.prim_path for c in configs}
            scene.objects = [o for o in scene.objects if o.prim_path not in prims] + [
                c.model_copy(deep=True) for c in configs]
        # add_object merges XML without removing sensors. Reattaching them here
        # would duplicate MJCF names. Native install now compiles/rebinds it.
        self._native_runtime.assets.update(self._native_background_assets)
        if getattr(env, 'renderer', None) is not None:
            from long_horizon_vla.app.render.momanip.native_scene_replay import apply_native_background_objects
            with env.renderer.lock:
                apply_native_background_objects(env.renderer,
                    {'native_background_sampling': self._native_background_sampling},
                    scene_configs=(env.render_config.scene_config,))

    def _annotation_clutter_placements(self):
        placements = list(super()._annotation_clutter_placements())
        layout = getattr(self, '_native_layout', None)
        if layout is not None:
            existing = {p.spec.prim_path for p in placements}
            for obj in layout.objects:
                if obj.role == 'scene_background' and obj.prim_path not in existing:
                    spec = self._spec_by_prim[obj.prim_path]
                    placements.append(ClutterObjectPlacement(spec, obj.support_instance_path,
                        obj.role, obj.position, obj.quaternion_xyzw, self._object_planar_radius(spec)))
        return placements

    def _place_additional_episode_entities(self, simulator):
        for obj in self._native_layout.objects:
            if obj.role == 'scene_background':
                simulator.get_object(obj.prim_path).set_world_pose(
                    [*obj.position, *obj.quaternion_xyzw])
        super()._place_additional_episode_entities(simulator)

    def _admit_native_background(self, simulator):
        from .native_background_validation import probe_backgrounds, retained_background_layout
        failures = probe_backgrounds(self, simulator)
        old = self._native_layout
        layout, audit = retained_background_layout(old, self._native_background_sampling, failures)
        self._native_background_sampling = audit
        if not failures:
            return
        # Retain the compiled geometry coverage (a safe superset) and park the
        # rejected bodies in the inactive pool. No target/start state is changed.
        self._native_runtime.retain_layout_subset(simulator, old, layout)
        self._native_layout = layout
        self._native_cleanup_candidates = [replace(s, targets=layout) for s in self._native_cleanup_candidates]
        self._native_selected_cleanup = replace(self._native_selected_cleanup, targets=layout)
        self._native_cleanup_selection = self._native_selected_cleanup.payload()
        self._clutter_object_placements = [p for p in self._clutter_object_placements
                                           if p.spec.prim_path not in failures]
        for i, prim in enumerate(failures):
            simulator.get_object(prim).set_world_pose([1000. + i, 1000., -10., 0., 0., 0., 1.])
        self._restore_native_candidate_physics(self._bound_env, layout)
        active_supports = {o.support_instance_path for o in layout.objects if o.role == 'scene_background'}
        self._context_platform_specs = [s for s in self._context_platform_specs if s.prim_path in active_supports]
        self._context_platform_placements = [p for p in self._context_platform_placements
                                            if p.prim_path in active_supports]
        env = self._bound_env
        for scene in self._background_scene_configs(env, simulator):
            scene.objects = [c for c in scene.objects if c.prim_path not in failures]
        if getattr(env, 'renderer', None) is not None:
            from long_horizon_vla.app.render.momanip.native_scene_replay import apply_native_background_objects
            with env.renderer.lock:
                apply_native_background_objects(env.renderer,
                    {'native_background_sampling': audit}, scene_configs=(env.render_config.scene_config,))
