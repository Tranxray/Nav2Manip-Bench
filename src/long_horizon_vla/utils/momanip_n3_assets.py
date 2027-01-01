"""Pinned N3 supplement outside the immutable scene/object bundle (no simulator imports)."""
import hashlib
import json
from pathlib import Path


# Version of the inertia correction applied to "fallback" MJCFs of this pool
# (scene_config._n3_mesh_inertia_mjcf_path). Bound into the
# problem metadata, certificate and evaluation audit so every stage uses it.
INERTIA_CORRECTION = 'n3_mesh_inertia_v1'


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def catalog(root, *, verify=False):
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('format') != 'n3_galbot_simready_v1':
        raise ValueError('Unsupported N3 supplement manifest')
    result = {}
    for row in manifest['assets']:
        aid, version = row['asset_id'], row['version_id']
        base = (root / aid / version).resolve()
        if not base.is_relative_to(root):
            raise ValueError('N3 asset escapes supplement')
        if verify:
            for record in row['files']:
                path = (base / record['path']).resolve()
                if not path.is_relative_to(base) or sha256(path) != record['sha256']:
                    raise ValueError(f'N3 asset hash mismatch: {path}')
        oid = 'galbot_n3_' + aid.replace('-', '_')
        if oid in result:
            raise ValueError(f'Duplicate N3 object: {oid}')
        result[oid] = {'config': str(base / 'simready_asset/config.json'), 'row': row}
    return result


def descriptor(root):
    root = Path(root).resolve()
    return {'root': str(root), 'manifest_sha256': sha256(root / 'manifest.json'),
            'inertia_correction': INERTIA_CORRECTION}


def verify_descriptor(binding):
    root = Path(binding['root'])
    # A binding without the field predates the correction (step-1 problems use
    # only assets whose MJCF has a real inertia, which the correction leaves alone).
    correction = binding.get('inertia_correction')
    if correction is not None and correction != INERTIA_CORRECTION:
        raise ValueError(f'N3 inertia correction changed: {correction} != {INERTIA_CORRECTION}')
    if sha256(root / 'manifest.json') != binding['manifest_sha256']:
        raise ValueError('N3 supplement manifest changed')
    return catalog(root, verify=True)


def validate_objects(metadata, entries):
    """External objects must be declared members and non-target occluders."""
    used = set()
    for meta in metadata:
        for obj in meta['episode_init']['objects']:
            oid = obj['object_id']
            if not oid.startswith('galbot_n3_'):
                continue
            entry = entries.get(oid)
            if entry is None or str(Path(obj.get('asset_config_path', '')).resolve()) != entry['config']:
                raise ValueError(f'Unbound N3 external object: {oid}')
            if obj.get('is_target') or obj.get('role') != 'benchmark_occluder':
                raise ValueError(f'N3 external object must be an occluder: {oid}')
            used.add(oid)
    return used
