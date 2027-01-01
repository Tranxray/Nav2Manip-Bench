"""Read the compact asset package directly; never materialize a runtime view."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


# Development opt-in: read a package that is still being built (BUILD_IN_PROGRESS,
# no manifest). Its contents may still change; production refuses this variable.
ALLOW_UNSEALED_ENV = 'MOMANIP_ALLOW_UNSEALED_ASSET_BUNDLE'
# A release package names the asset package <this>/<package directory name>
# (benchmark/portable.py).
RELEASE_ASSETS_ROOT = Path('/momanip-release/assets')


def unsealed_allowed(environ=os.environ) -> bool:
    value = environ.get(ALLOW_UNSEALED_ENV, '')
    if value not in ('', '0', '1'):
        raise ValueError(f'{ALLOW_UNSEALED_ENV} must be 0 or 1')
    return value == '1'


class AssetBundle:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.sealed = (self.root / 'manifest.json').is_file() and not (self.root / 'BUILD_IN_PROGRESS').exists()
        if not self.sealed and not unsealed_allowed():
            if (self.root / 'BUILD_IN_PROGRESS').exists():
                raise ValueError(f'Asset package is not sealed: {self.root} '
                                 f'(development runs only: {ALLOW_UNSEALED_ENV}=1)')
            raise ValueError(f'Asset package has no manifest: {self.root}')
        state = json.loads((self.root / 'bundle_paths.json').read_text())
        if state.get('layout') != 'compact-v1':
            raise ValueError(f'Unsupported asset package layout: {self.root}')
        self.authored_root = Path(state.get('root', self.root))
        self.registry = json.loads((self.root / 'config/registry.json').read_text())
        self._rows = {}
        for kind in ('scenes', 'objects', 'platforms'):
            rows = self.registry[kind]
            index = {row['id']: row for row in rows}
            if len(index) != len(rows):
                raise ValueError(f'Duplicate {kind} identifiers in asset registry')
            self._rows[kind] = index

    def rebase_path(self, value: str) -> str:
        """Resolve authored absolute metadata paths against this mounted package."""
        candidate = Path(value)
        if candidate.is_absolute() and candidate.is_relative_to(self.authored_root):
            return str(self.path(candidate.relative_to(self.authored_root)))
        # A packaged problem's episode_init names the placeholder root (v011-smoke2: the
        # chassis cylinder grid opened it as written).
        for name in {self.root.name, self.authored_root.name}:
            if candidate.is_relative_to(RELEASE_ASSETS_ROOT / name):
                return str(self.path(candidate.relative_to(RELEASE_ASSETS_ROOT / name)))
        return value

    def rebase_metadata(self, value):
        if isinstance(value, dict):
            return {key: self.rebase_metadata(child) for key, child in value.items()}
        if isinstance(value, list):
            return [self.rebase_metadata(child) for child in value]
        return self.rebase_path(value) if isinstance(value, str) else value

    def path(self, relative: str | Path) -> Path:
        relative = Path(relative)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Asset path must be relative to the package: {relative}')
        return self.root / relative

    def record(self, kind: str, identifier: str) -> dict:
        return self._rows[kind][identifier]

    def file(self, kind: str, identifier: str, label: str) -> Path:
        return self.path(self.record(kind, identifier)['files'][label]['path'])

    def scene_paths(self, scene: str) -> dict[str, Path]:
        row = self.record('scenes', scene)
        if row['family'] != 'astra':
            raise ValueError(f'Unsupported scene family: {row["family"]}')
        return {
            'scene_root': self.path(row['asset_root']),
            'source_root': self.file('scenes', scene, 'usd').parent,
            'generated_root': self.file('scenes', scene, 'mjcf_scene.xml').parent,
            'scene_config': self.file('scenes', scene, 'scene_config'),
            'usd': self.file('scenes', scene, 'usd'),
            'mjcf': self.file('scenes', scene, 'mjcf_scene.xml'),
            'navmesh': self.file('scenes', scene, 'navmesh.obj'),
            'obstacles': self.file('scenes', scene, 'scene_obstacle_aabbs.json'),
            'freemap': self.file('scenes', scene, 'freemap.npy'),
        }


@lru_cache(maxsize=4)
def open_bundle(root: str) -> AssetBundle:
    return AssetBundle(root)


def configured_bundle() -> AssetBundle | None:
    # Explicit opt-in. No old-path probing, reconstruction, copying or links.
    root = os.environ.get('MOMANIP_ASSET_BUNDLE_ROOT')
    return open_bundle(root) if root else None


def scene_file(scene_dir: str | Path, kind: str) -> Path:
    """Locate an input in a package scene or a generated scene variant.

    Generated cleanup variants have their own output format; package inputs
    always use compact-v1 paths and are never reconstructed in that format.
    """
    root = Path(scene_dir)
    compact = root.parent.name == 'astra' and root.parent.parent.name == 'scenes'
    paths = {
        'usd': ('render/start_result_navigation.usd', 'SceneData/start_result_navigation.usd'),
        'freemap': ('navigation/freemap.npy', 'SceneMeta/freemap.npy'),
        'mjcf': ('physics/mjcf_scene.xml', 'Mujoco/mjcf_scene.xml'),
        'manifest': ('physics/conversion_manifest.json', 'Mujoco/conversion_manifest.json'),
        'navmesh': ('navigation/navmesh.obj', 'Mujoco/navmesh.obj'),
        'obstacles': ('navigation/scene_obstacle_aabbs.json', 'Mujoco/scene_obstacle_aabbs.json'),
    }
    return root / paths[kind][0 if compact else 1]
