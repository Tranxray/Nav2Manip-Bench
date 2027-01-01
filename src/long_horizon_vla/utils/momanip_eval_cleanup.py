"""Verify and materialize suite-owned cleanup assets without original host paths."""
from pathlib import Path
import json
import hashlib


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contained(root, relative):
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ValueError('Package path must be relative')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Package path escapes root')
    return path


def materialize(c, *, dataset_root, bundle, runtime, source_mjcf, source_sha256):
    if dataset_root is None:
        raise ValueError('Packaged cleanup requires dataset_root')
    dataset_root = Path(dataset_root).resolve()
    root = next((p for p in [dataset_root, *dataset_root.parents]
                 if (p / 'evaluation_package.json').is_file()), None)
    if root is None:
        raise ValueError('Missing evaluation_package.json')
    package = json.loads((root / 'evaluation_package.json').read_text())
    if package.get('format') != 'momanip_eval_package_v1':
        raise ValueError('Unknown evaluation package format')
    manifest_path = contained(root, c['package_path'])
    if digest(manifest_path) != c['manifest_sha256']:
        raise ValueError('Cleanup manifest changed')
    manifest = json.loads(manifest_path.read_text())
    for key in ('variant_id', 'roots', 'removed', 'usd', 'mjcf', 'obstacles', 'files', 'navmesh', 'freemap'):
        if manifest.get(key) != c.get(key):
            raise ValueError(f'Cleanup identity mismatch: {key}')
    # A staged collection recorded its node-local package copy; the suite builder
    # verified those sources against the package and recorded that exact root.
    old_bundle = Path(c.get('recorded_asset_root') or package['source_bundle'])
    sources = {}
    for original, expected in manifest['sources'].items():
        try:
            relative = Path(original).relative_to(old_bundle)
        except ValueError as exc:
            raise ValueError('Cleanup source outside original bundle') from exc
        path = contained(bundle, relative)
        if digest(path) != expected:
            raise ValueError(f'Cleanup source changed: {relative}')
        sources[path] = expected
    if sources.get(Path(source_mjcf).resolve()) != source_sha256:
        raise ValueError('Cleanup was not derived from the latest scene collision asset')
    old_variant = Path(c['manifest_path']).parent
    target = Path(runtime) / 'scene_cleanup' / c['manifest_sha256']
    payloads = {}
    for original, expected in manifest['files'].items():
        try:
            relative = Path(original).relative_to(old_variant)
        except ValueError as exc:
            raise ValueError('Cleanup artifact outside variant') from exc
        path = contained(manifest_path.parent, relative)
        if digest(path) != expected:
            raise ValueError(f'Cleanup artifact changed: {relative}')
        payloads[original] = (path, contained(target, relative))
    result = dict(c)
    for key in ('usd', 'mjcf', 'obstacles', 'navmesh', 'freemap'):
        if c.get(key):
            if c[key] not in payloads:
                raise ValueError(f'Unverified cleanup reference: {key}')
            result[key] = str(payloads[c[key]][1])
    # Only location strings change; immutable originals and hashes stay in the package.
    for source, destination in payloads.values():
        content = source.read_bytes()
        if source.suffix in ('.usda', '.xml', '.json', '.obj'):
            content = content.decode().replace(str(old_bundle), str(Path(bundle).resolve())).replace(
                str(old_variant), str(target.resolve())).encode()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    result['materialized_files'] = {str(dst): digest(dst) for _, dst in payloads.values()}
    return result
