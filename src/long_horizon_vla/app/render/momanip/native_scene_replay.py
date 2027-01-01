"""Per-episode native scene references for the existing offline renderer."""

from pathlib import Path
import json

from long_horizon_vla.utils.momanip_native_metadata import (
    NATIVE_TASK_VERSIONS,
    validate_native_metadata,
)


def scene_composition_errors(stage):
    """Read composition errors with both standalone and Isaac's older USD."""
    getter = getattr(stage, "GetCompositionErrors", None)
    if getter is not None:
        return list(getter())
    # Older USD exposes errors on prim indices and layer stacks instead of
    # Stage. Include inactive prims and instance prototypes; a valid default
    # prim alone does not prove that its referenced assets actually loaded.
    from pxr import Usd

    errors = []
    stacks = set()

    def collect(index):
        errors.extend(index.localErrors)
        pending = [index.rootNode]
        while pending:
            node = pending.pop()
            if not node:
                continue  # Synthetic prototype roots have no composition node.
            stack = node.layerStack
            if stack not in stacks:
                stacks.add(stack)
                errors.extend(stack.localErrors)
            pending.extend(node.children)

    collect(stage.GetPseudoRoot().GetPrimIndex())
    for prim in stage.TraverseAll():
        collect(prim.GetPrimIndex())
    for prototype in stage.GetPrototypes():
        for prim in Usd.PrimRange.AllPrims(prototype):
            collect(prim.GetPrimIndex())
    return errors


class NativeSceneReplay:
    def __init__(self, scene_config):
        scenes = [
            obj
            for obj in scene_config.objects
            if getattr(obj, "semantic_label", None) == "astranavsim_scene"
        ]
        self.original = scenes[0].model_copy(deep=True) if len(scenes) == 1 else None
        self.current = None

    def apply(self, stage, episode_init, *, scene_configs=()):
        if episode_init.get("task_version") not in NATIVE_TASK_VERSIONS:
            return {"changed": False, "enabled": False}
        validate_native_metadata(episode_init)
        if self.original is None:
            raise ValueError(
                "Native rendering requires exactly one original Astra scene"
            )
        variant = episode_init.get("native_scene_variant")
        visual, physics = self.original.usd_path, self.original.mjcf_path
        if variant is not None:
            from long_horizon_vla.task.native_scene_variant import verify_scene_variant

            manifest = verify_scene_variant(variant["manifest_path"])
            for key in (
                "variant_id",
                "visual_usd",
                "mjcf",
                "variant_scan_fingerprint",
                "removed_surface",
                "removed_approach",
            ):
                if variant.get(key) != manifest.get(key):
                    raise ValueError(f"Native renderer variant mismatch: {key}")
            visual, physics = manifest["visual_usd"], manifest["mjcf"]
        visual, physics = Path(visual).resolve(), Path(physics).resolve()
        changed = self.current != visual
        if changed:
            from pxr import Sdf, Usd

            source = Usd.Stage.Open(str(visual))
            if (
                source is None
                or not source.GetDefaultPrim().IsValid()
                or scene_composition_errors(source)
            ):
                raise ValueError("Native renderer scene is not a valid reference asset")
            root = stage.GetPrimAtPath(self.original.prim_path)
            if not root.IsValid():
                raise ValueError("Native renderer scene root is absent")
            # Author in the render stage's session layer, never in source USD.
            # The registered root Xform remains stable for snapshot replay.
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                root.GetReferences().SetReferences([Sdf.Reference(str(visual))])
            self.current = visual
        for config in scene_configs:
            if config is None:
                continue
            for obj in config.objects:
                if obj.prim_path == self.original.prim_path:
                    obj.usd_path, obj.mjcf_path = visual, physics
        return {
            "enabled": True,
            "changed": changed,
            "scene_prim_path": self.original.prim_path,
            "visual_usd": str(visual),
            "variant_id": variant.get("variant_id") if variant else None,
        }


def apply_native_background_objects(renderer, episode_init, *, scene_configs=()):
    """Recreate per-episode props absent from the run-level scene configuration.

    Caller holds renderer.lock. The native metadata audit runs before this in
    offline replay; online collection supplies its just-created object configs.
    """
    from long_horizon_vla.runtime.scene_config import MeshConfig, InteractionType

    raw = (episode_init.get('native_background_sampling') or {}).get('object_configs') or []
    configs = [MeshConfig(**item) for item in raw]
    signature = json.dumps(raw, sort_keys=True)
    renderer_config = renderer.config.scene_config
    previous = getattr(renderer, '_momanip_background_prims', None)
    if previous is None:
        previous = {prim for prim in renderer._objects
                    if prim.startswith('/World/MomanipBackground_')}
    changed = getattr(renderer, '_momanip_background_signature', None) != signature
    if changed:
        renderer._momanip_background_prims = set(previous)
        for prim in list(previous):
            renderer.remove_object(prim)
            # Runtime clones are not part of the initial scene asset registry.
            # Remove their old lazy entries when switching episode layouts.
            getattr(renderer, '_momanip_lazy_payloads', {}).pop(prim, None)
            getattr(renderer, '_momanip_active_payload_paths', set()).discard(prim)
            renderer._momanip_background_prims.discard(prim)
        for config in configs:
            config.interaction_type = InteractionType.GHOST
            if getattr(renderer, '_momanip_lazy_payloads_enabled', False):
                # Register through the same payload path as initial assets so
                # activation loads them and the completeness check sees them.
                renderer._add_momanip_lazy_payload_mesh(config)
            else:
                renderer.add_object(config)
            renderer._momanip_background_prims.add(config.prim_path)
        renderer._momanip_background_signature = signature
    seen = set()
    for scene in (renderer_config, *scene_configs):
        if scene is None or id(scene) in seen:
            continue
        seen.add(id(scene))
        scene.objects = [o for o in scene.objects
                         if not o.prim_path.startswith('/World/MomanipBackground_')] + [
                             c.model_copy(deep=True) for c in configs]
    return dict(changed=changed, object_count=len(configs))


def apply_native_render_scene(replay, renderer, episode_init, *, scene_configs):
    if episode_init.get("task_version") not in NATIVE_TASK_VERSIONS:
        return
    import isaacsim.core.utils.stage as stage_utils

    with renderer.lock:
        result = replay.apply(
            stage_utils.get_current_stage(), episode_init, scene_configs=scene_configs
        )
        result['background'] = apply_native_background_objects(
            renderer, episode_init, scene_configs=scene_configs)
        if result["changed"]:
            path = result["scene_prim_path"]
            renderer._disable_rigid_body_physics(path)
            renderer._disable_collision_physics(path)
            renderer._enable_visibility(path)
    return result
