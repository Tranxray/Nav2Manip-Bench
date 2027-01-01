"""Switch synchronized VLNVerse scene variants only between fresh layouts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time

import numpy as np

from long_horizon_vla.utils.collection_paths import scene_cleanup_cache_directory
from .scene_cleanup import usd_inventory, cleanup_groups, choose_cleanup_sets, build_variant, file_hash, verify_variant_metadata


def persistent_source_path(path, shared):
    # Compact scene configs already reference the persistent physical bundle.
    # Its outer storage directory is not a legacy runtime-view component.
    configured_bundle = os.environ.get('MOMANIP_ASSET_BUNDLE')
    if configured_bundle:
        bundle = Path(configured_bundle).resolve()
        source = Path(path).resolve()
        if source.is_relative_to(bundle):
            state = json.loads((bundle / 'bundle_paths.json').read_text())
            if state.get('layout') == 'compact-v1':
                file_hash(source)  # Fail here if the canonical source is absent.
                return source
    # A sealed bundle can itself live under project/storage. Resolve relative
    # to its payload storage, not that outer directory, then verify the view.
    parts = Path(path).parts
    index = max(i for i, part in enumerate(parts) if part == 'storage')
    target = Path(shared).joinpath(*parts[index:])
    if file_hash(path) != file_hash(target):
        raise ValueError('Staged cleanup source differs from persistent source')
    return target.resolve()


class SceneCleanupRuntime:
    def __init__(self, task, env):
        self.task, self.env = task, env
        sim = env._require_simulator()
        self.original = sim._get_object_entry(env.focus_object_prim_path)['config'].model_copy(deep=True)
        self.obstacle_path = Path(task.config.scene_obstacle_aabbs_path).resolve()
        self.source_usd = Path(self.original.usd_path).resolve()
        self.source_mjcf = Path(self.original.mjcf_path).resolve()
        self.cache_root = scene_cleanup_cache_directory(task.config)
        if task.config.scene_cleanup_shared_project_parts:
            # Components are not rewritten to worker-local /tmp paths by MPI
            # staging. Exported scene references must survive worker teardown.
            shared = Path(*task.config.scene_cleanup_shared_project_parts)
            source_parts = getattr(task.config, 'scene_cleanup_source_project_parts', ())
            asset_source = Path(*source_parts) if source_parts else shared
            # Physics Python lacks USD on some workers; load the pinned
            # standalone wheel here only, never into Isaac's renderer process.
            from long_horizon_vla.utils.pinned_usd import ensure_pxr
            ensure_pxr(shared)
            def persistent(path):
                return persistent_source_path(path, asset_source)
            self.source_usd = persistent(self.source_usd)
            self.source_mjcf = persistent(self.source_mjcf)
            self.obstacle_path = persistent(self.obstacle_path)
        self.obstacles = json.loads(self.obstacle_path.read_text())['aabbs']
        self.inventory = None
        self.current = None
        self.variants = {}
        self._model_lifecycle_events = []
        identity_hook = getattr(task, 'capture_compiled_model_identity', None)
        self._initial_model_identity = identity_hook(env) if identity_hook is not None else None
        self.original_obstacles = deepcopy(task._scene_obstacle_aabbs_xyz)
        self.original_sampler = task._navmesh_sampler
        self.candidate_floor = None

    def choices(self, seed):
        if self.inventory is None:
            self.inventory = usd_inventory(self.source_usd)
            # Visual-only furniture cannot release physical clearance. Filter
            # before choosing/building a variant, rather than aborting reset.
            from xml.etree import ElementTree as ET
            from .scene_cleanup import instance_name
            physical = {
                instance_name(g.get('mesh', '')) or instance_name(g.get('name', ''))
                for g in ET.parse(self.source_mjcf).iter('geom')
            }
            groups = cleanup_groups(self.inventory)
            self.groups = [g for g in groups if g['root'] in physical]
            self.unmapped_roots = [g['root'] for g in groups if g['root'] not in physical]
        draw_seed = seed if seed is not None else int(self.task._rng.integers(0, 2**63-1))
        rng = np.random.default_rng(draw_seed)
        radius = float(self.task.config.furniture_footprint_radius)
        spec = self.task._active_platform_spec
        if spec is not None and self.task._active_platform_spawn_mode == 'offstage_fallback':
            radius = max(float(self.task.config.platform_spawn_footprint_radius),
                         .5*float(np.hypot(*spec.dimensions[:2]))+.15)
        triangles = self.original_sampler._triangles_xy
        if self.task.config.scene_cleanup_reclaim_space_enabled and self.candidate_floor is None:
            import mujoco
            from .scene_cleanup_freemap import furniture_cell_geometry
            model = mujoco.MjModel.from_xml_path(str(self.source_mjcf))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            self.candidate_floor = furniture_cell_geometry(model, data, set())['floor']
            if self.candidate_floor.is_empty:
                raise ValueError('Cleanup space search requires physical floor geometry')
        choices = choose_cleanup_sets(triangles, self.obstacles, self.groups, rng, radius=radius,
                                      candidate_floor=self.candidate_floor)
        self.choice_diagnostics = {"platform_radius": radius, "fallback_to_stand_radius": False,
                                   "gain_is_upper_bound": self.candidate_floor is not None}
        stand_radius = float(self.task.config.furniture_footprint_radius)
        if not choices and radius > stand_radius:
            # A long or wall-adjacent platform need not fit its circumscribed
            # disk. Clearance gain at robot scale can still enable a valid
            # platform + stand; the full reset must establish that afterwards.
            choices = choose_cleanup_sets(triangles, self.obstacles, self.groups, rng, radius=stand_radius,
                                          candidate_floor=self.candidate_floor)
            self.choice_diagnostics["fallback_to_stand_radius"] = True
            self.choice_diagnostics["stand_radius"] = stand_radius
        return choices

    def switch(self, selection, *, force=False):
        env, task = self.env, self.task
        if env.renderer is not None:
            raise RuntimeError('Scene cleanup currently requires offline rendering')
        key = tuple(selection['instances']) if selection else None
        if key == self.current and not force:
            return
        manifest = None
        config = self.original.model_copy(deep=True)
        if selection:
            if key not in self.variants:
                self.variants[key] = build_variant(
                    self.source_usd, self.source_mjcf,
                    self.obstacle_path, self.inventory, selection,
                    self.cache_root,
                    reclaim_space=task.config.scene_cleanup_reclaim_space_enabled)
            manifest = self.variants[key]
            config.usd_path, config.mjcf_path = manifest['usd'], manifest['mjcf']
        # Prepare the replacement before mutating the simulator. Loading errors
        # must leave the current scene and sampling domain paired.
        sampler = self.original_sampler
        if manifest and manifest.get('navmesh'):
            from .navmesh_sampler import MomanipNavmeshSampler
            sampler = MomanipNavmeshSampler(
                manifest['navmesh'], footprint_radius=self.original_sampler.footprint_radius,
                footprint_n_samples=self.original_sampler.footprint_n_samples,
                max_attempts=self.original_sampler.max_attempts,
                obstacle_clearance=self.original_sampler._obstacle_clearance)
        sampler._rng = task._navmesh_sampler._rng
        sim = env._require_simulator()
        old = sim._get_object_entry(config.prim_path)
        def rebuild(new_config, instance=None):
            sim.remove_object(new_config.prim_path)
            sim.add_object(new_config, object_instance=instance)
            for entry in sim._sensors.values():
                entry['instance']._attach_to_parent()
            sim.reset(reload_world=True)
            self._model_lifecycle_events.append({
                'operation': 'scene_registry_rebuild_v1', 'scene_prim_path': str(new_config.prim_path),
                'mjcf': str(new_config.mjcf_path),
                'sequence': ['remove_object', 'registry_rebuild', 'add_object', 'reset_reload_world']})
            baseline_hook = getattr(task, 'capture_compiled_model_baseline', None)
            if baseline_hook is not None:
                try:
                    self._model_lifecycle_events[-1]['compiled_baseline'] = baseline_hook(env)
                except Exception as exc:  # provenance must not trigger the physical rollback/rebuild below
                    self._model_lifecycle_events[-1]['compiled_baseline_error'] = f'{type(exc).__name__}: {exc}'
        try:
            rebuild(config)
        except Exception:
            if not sim.has_object(config.prim_path):
                sim.add_object(old['config'], object_instance=old['instance'])
                for entry in sim._sensors.values():
                    entry['instance']._attach_to_parent()
                sim.reset(reload_world=True)
            else:
                rebuild(old['config'], old['instance'])
            raise
        # Recording reads both the registry and env.scene_config; keep them
        # aligned before an episode starts. Snapshot siblings retain this world.
        for scene in [env.scene_config, env.physics_config.scene_config, env.render_config.scene_config, sim.config.scene_config]:
            if scene is not None:
                scene.objects = [config.model_copy(deep=True) if o.prim_path == config.prim_path else o for o in scene.objects]
        obstacles = (task._load_scene_obstacle_aabbs(manifest['obstacles'])
                     if manifest else deepcopy(self.original_obstacles))
        task._scene_obstacle_aabbs_xyz = obstacles
        task._navmesh_sampler = sampler
        task._navmesh_sampler.clear_obstacle_aabbs()
        task._navmesh_sampler.set_static_obstacle_aabbs(obstacles)
        env._latest_snapshot = sim.get_physics_snapshot()
        self.current = key

    def model_lifecycle(self):
        """Observed events only; null scene metadata does not imply a fresh model."""
        return {'schema': 'momanip_model_lifecycle_v1',
                'events': deepcopy(self._model_lifecycle_events),
                'initial_identity': deepcopy(self._initial_model_identity)}

    def restore_model_profile(self, capture):
        """Replay an explicitly recorded registry sequence; never infer from size."""
        if capture.get('schema') not in ('momanip_model_capture_v1', 'momanip_model_capture_v2'):
            raise ValueError('unsupported model capture profile')
        if capture.get('profile') != 'registry_rebuild_v1':
            raise ValueError('model profile does not authorize registry rebuild')
        lifecycle = capture.get('lifecycle') or {}
        events = lifecycle.get('events')
        if lifecycle.get('schema') != 'momanip_model_lifecycle_v1' or not events:
            raise ValueError('registry rebuild profile lacks observed lifecycle')
        sequence = ['remove_object', 'registry_rebuild', 'add_object', 'reset_reload_world']
        if any(e.get('operation') != 'scene_registry_rebuild_v1' or e.get('sequence') != sequence
               or e.get('scene_prim_path') != str(self.original.prim_path) for e in events):
            raise ValueError('registry rebuild lifecycle differs')
        # Existing switch implements the exact remove/rebuild/add order and
        # preserves the currently selected geometry variant.
        selection = None if self.current is None else {
            'instances': list(self.current), 'roots': self.variants[self.current]['roots']}
        self.switch(selection, force=True)

    def restore_metadata(self, metadata):
        if metadata is None:
            raise ValueError('Frozen cleanup context has no scene identity')
        if metadata.get('variant_id') is None:
            self.switch(None)
            return
        verify_variant_metadata(metadata)
        key = tuple(metadata['removed'])
        # Identical removal lists can refer to different geometry builders or
        # raster versions. Reusing the active model would bind the new metadata
        # to the old collision/sampling domain.
        previous = self.variants.get(key)
        force = (self.current == key and previous is not None
                 and any(previous.get(k) != metadata.get(k)
                         for k in ('variant_id', 'mjcf', 'navmesh')))
        self.variants[key] = deepcopy(metadata)
        try:
            self.switch({'instances': list(key), 'roots': metadata['roots']}, force=force)
        except Exception:
            if previous is None:
                self.variants.pop(key, None)
            else:
                self.variants[key] = previous
            raise

    def restore_candidate_physics(self, context):
        # MuJoCo snapshots do not contain model contact parameters or collision
        # masks. Reapply them after a scene rebuild, before recovery validation.
        active = context.get('attrs', {}).get('_episode_active_candidate_prims')
        if active is None:
            raise ValueError('Frozen cleanup context lacks active candidate physics')
        self.task._episode_active_candidate_prims = set(active)
        self.task._configure_candidate_pool(self.env)
        targets = context.get('task_info', {}).get('target_candidate_prim_paths', [])
        if not targets:
            raise ValueError('Frozen cleanup context lacks target contact identities')
        self.task._target_contact_params.apply_to_targets(self.env._require_simulator(), targets)

    def metadata(self):
        if self.current is None:
            return {'enabled': True, 'variant_id': None, 'removed': [], 'scene_prim_path': str(self.original.prim_path), 'usd': str(self.source_usd), 'mjcf': str(self.source_mjcf), 'files': {}}
        manifest = self.variants[self.current]
        path = str(Path(manifest['mjcf']).parent/'manifest.json')
        return {**{k: manifest[k] for k in ('freemap', 'navmesh') if k in manifest},
                'scene_prim_path': str(self.original.prim_path), 'manifest_path': path,
                'manifest_sha256': file_hash(path), **{k: deepcopy(manifest[k]) for k in ['variant_id', 'roots', 'removed', 'files', 'usd', 'mjcf', 'obstacles']}}


def spatial_reset_failure(error):
    message = str(error)
    return any(text in message for text in (
        'requires a target support platform', 'Failed to sample a robot spawn position',
        'Unable to sample a v0.5 target placement with feasible',
        'spatial_platform_no_footprint_region', 'spatial_platform_sampling_exhausted',
        'platform_access_sampling_failed:',
        'initial_robot_scene_collision:',
        'Unable to sample a shared A/B robot start with navigation clearance',
    ))
