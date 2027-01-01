"""Apply each episode's frozen furniture variant before offline rendering."""
import json
import os
from pathlib import Path


def verified_by_binding(metadata):
    """Whether the evaluator binding of this process verified this cleanup variant.

    Binding a variant checks its manifest digest, identity, sources and files
    (momanip_eval_assets._scene_cleanup; materialize for a packaged problem) and
    names the files it verified, which cleanup_file renders. The recorded
    manifest_path is the producer's variant cache, outside a package: a release
    records it under /momanip-release/scene_cleanup/.
    """
    binding = os.environ.get('MOMANIP_EVAL_ASSET_BINDING')
    if not binding or not metadata.get('variant_id'):
        return False
    audit = json.loads(Path(binding).read_text())
    return (audit.get('cleanup_variant') == metadata['variant_id']
            and bool((audit.get('cleanup_files') or {}).get('usd')))


def apply_scene_cleanup(scene, episode_init):
    """Bind the verified variant before opening the single-episode renderer."""
    metadata = episode_init.get("scene_cleanup")
    if not metadata or not metadata.get("enabled", True):
        return
    from long_horizon_vla.utils.momanip_chassis_cylinder import cleanup_file

    if not verified_by_binding(metadata):
        from long_horizon_vla.task.momanip.scene_cleanup import verify_variant_metadata
        verify_variant_metadata(metadata)
    roots = [obj for obj in scene.objects if obj.prim_path == metadata["scene_prim_path"]]
    if len(roots) != 1:
        raise ValueError("Expected exactly one cleanup scene root")
    roots[0].usd_path = cleanup_file(metadata, "usd").resolve(strict=True)
    roots[0].mjcf_path = cleanup_file(metadata, "mjcf").resolve(strict=True)
