"""Resolve explicitly portable collection templates without rewriting their files."""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import sys


def scene_cleanup_cache_directory(config) -> Path:
    """Explicit output placement wins over the legacy shared-code default."""
    get = config.get if isinstance(config, dict) else lambda key, default=None: getattr(config, key, default)
    explicit = get('scene_cleanup_cache_root')
    if explicit:
        return Path(explicit).expanduser().resolve()
    shared = get('scene_cleanup_shared_project_parts', ())
    if not shared:
        raise ValueError('Scene cleanup requires an explicit cache or shared project root')
    return (Path(*shared) / 'outputs/v068_scene_cleanup_cache').resolve()


def control_version_directory(config: dict, *, project_root: Path) -> Path | None:
    """Shared filesystem coordination, keyed by the durable dataset destination."""
    value = config.get('control_root')
    if not value:
        return None
    root = Path(str(value)).expanduser()
    if not root.is_absolute():
        root = project_root / root
    staging = config.get('staging') or {}
    output = staging.get('publish_output_root') if staging.get('enabled', False) else None
    output = Path(output or config['output_root']).expanduser()
    if not output.is_absolute():
        output = project_root / output
    key = hashlib.sha256(str(output.resolve()).encode()).hexdigest()
    version = str(config['version_id'])
    if not version or version in {'.', '..'} or '/' in version:
        raise ValueError(f'Invalid collection version_id: {version!r}')
    return root.resolve() / key / version


def resolve_collection_paths(config: dict, *, project_root: Path) -> dict:
    if config.get('portable_paths') != 1:
        return config
    root = Path(project_root).resolve()
    output = Path(os.environ.get('MOMANIP_OUTPUT_ROOT', root / 'outputs')).expanduser().resolve()
    cache = Path(os.environ.get('MOMANIP_CACHE_ROOT', root / '.cache/momanip')).expanduser().resolve()
    values = {
        'PROJECT_ROOT': str(root),
        'OUTPUT_ROOT': str(output),
        'CACHE_ROOT': str(cache),
        'PYTHON': os.environ.get('MOMANIP_COLLECTION_PYTHON_BIN', sys.executable),
        'USER_HOME': str(Path.home()),
    }

    def visit(value):
        if isinstance(value, dict):
            return {key: visit(child) for key, child in value.items()}
        if isinstance(value, list):
            return [visit(child) for child in value]
        if isinstance(value, str):
            for name, path in values.items():
                value = value.replace('${' + name + '}', path)
            if '${' in value:
                raise ValueError(f'Unknown collection path placeholder: {value}')
        return value

    result = visit(copy.deepcopy(config))
    asset_view = os.environ.get('MOMANIP_ASSET_VIEW_ROOT')
    if asset_view and not result.get('asset_bundle_root'):
        result['asset_view_root'] = str(Path(asset_view).expanduser().resolve())
    gpu_ids = os.environ.get('MOMANIP_GPU_IDS')
    if gpu_ids is not None:
        tokens = [token.strip() for token in gpu_ids.split(',')]
        if not tokens or any(not token.isdigit() for token in tokens):
            raise ValueError('MOMANIP_GPU_IDS must be comma-separated GPU indices')
        ids = [int(token) for token in tokens]
        if len(set(ids)) != len(ids):
            raise ValueError('MOMANIP_GPU_IDS contains duplicate indices')
        result.setdefault('resources', {})['gpu_ids'] = ids
    task = result.get('task', {}).get('config', {})
    if 'scene_cleanup_shared_project_parts' in task:
        task['scene_cleanup_shared_project_parts'] = list(root.parts)
        if result.get('asset_view_root'):
            task['scene_cleanup_source_project_parts'] = list(
                source_asset_root(result, project_root=root).parts)
    return result


def source_asset_root(config: dict, *, project_root: Path) -> Path:
    if config.get('asset_bundle_root'):
        root = Path(config['asset_bundle_root']).expanduser()
        root = (root if root.is_absolute() else project_root / root).resolve()
        os.environ['MOMANIP_ASSET_BUNDLE_ROOT'] = str(root)
        os.environ['MOMANIP_ASSET_BUNDLE'] = str(root)
        return root
    value = config.get('asset_view_root')
    if not value:
        return project_root
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else project_root / path).resolve()
