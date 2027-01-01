"""Bounded VLNVerse furniture cleanup with immutable visual/physics variants."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT_CATEGORIES = frozenset({'table', 'desk', 'dining_table', 'night_stand', 'chair', 'stool', 'sofa', 'couch', 'bench'})
PORTABLE_CATEGORIES = frozenset({'book', 'bowl', 'cup', 'plate', 'chopstick', 'spoon', 'fork', 'knife', 'kitchenware', 'cookware', 'decorative_box', 'office_supply', 'ornament', 'toy', 'bathroom_product', 'bottle', 'flower', 'vase', 'cosmetic', 'tray', 'tea_set', 'wine_set', 'fruit', 'pillow', 'throw_pillow', 'picture_frame', 'kettle', 'basket', 'cloth', 'bag', 'cushion', 'table_lamp', 'blanket',
                                 # infiniscene residential Manipulands and DecorTabletop assets
                                 'tabletop_item'})

# Infiniscene residential stages place assets at
# /Root/PlacedAssets/<class>/[<group>/]<room>/unit_<room>[_<8 hex>]_<asset>/Payload (some rooms
# carry no hash, e.g. unit_bed2_desk), and the converter names their collision geoms after that
# asset prim, plus _partNNNN per hull.
RESIDENTIAL_INSTANCE = re.compile(r'(?:col_|collision_)?(unit_[A-Za-z0-9_]+?)(?:_part\d{4})?')
RESIDENTIAL_QUALIFIERS = frozenset({'unit', 'north', 'south', 'east', 'west', 'left', 'right', 'upper', 'lower',
                                    'main', 'primary', 'master', 'living', 'dining', 'kitchen', 'foyer'})
RESIDENTIAL_PAIRS = {('dining', 'table'): 'dining_table', ('night', 'stand'): 'night_stand',
                     ('floor', 'lamp'): 'floor_lamp'}
RESIDENTIAL_HEADS = {'chair': 'chair', 'armchair': 'chair', 'table': 'table', 'desk': 'desk',
                     'nightstand': 'night_stand', 'sofa': 'sofa', 'couch': 'couch', 'bench': 'bench',
                     'stool': 'stool', 'lamp': 'table_lamp'}


def residential_category(scope, asset):
    """Cleanup category of a residential asset; unknown names keep their own (blocking) name."""
    if scope[0] == 'Manipulands' or scope[:2] == ('Decoration', 'DecorTabletop'):
        return 'tabletop_item'
    name = re.sub(r'^unit_.*?_[0-9a-f]{8}_', '', asset) if re.search(r'_[0-9a-f]{8}_', asset) else asset
    words = [w for w in name.split('_') if not re.fullmatch(r'\d+|bed\d+', w)]
    pair = tuple(words[-2:])
    if pair in RESIDENTIAL_PAIRS:
        return RESIDENTIAL_PAIRS[pair]
    heads = [w for w in words if w not in RESIDENTIAL_QUALIFIERS]
    # A lamp standing on furniture is a table lamp whatever the scene called it.
    return RESIDENTIAL_HEADS.get(heads[-1], name) if heads else name


@lru_cache(maxsize=16384)
def _cached_file_hash(path, identity):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_hash(path):
    path = Path(path).resolve()
    for attempt in range(3):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        value = _cached_file_hash(str(path), identity)
        after = path.stat()
        observed = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        if identity == observed:
            return value
        # A remote filesystem may refresh metadata during the first read.
        # Retry hashing only; the caller still compares against the immutable
        # manifest digest. A continuously changing source must remain an error.
        if attempt < 2:
            time.sleep(.05)
    raise RuntimeError(f'Cleanup source changed while hashing: {path}; {identity} -> {observed}')


def verify_variant_metadata(metadata):
    if metadata.get('variant_id') is None:
        return
    path = metadata['manifest_path']
    if file_hash(path) != metadata['manifest_sha256']:
        raise ValueError('Cleanup manifest changed')
    manifest = json.loads(Path(path).read_text())
    for key in ('variant_id', 'roots', 'removed', 'usd', 'mjcf', 'obstacles', 'files'):
        if metadata[key] != manifest[key]:
            raise ValueError(f'Cleanup manifest identity mismatch: {key}')
    for key in ('freemap', 'navmesh'):
        if metadata.get(key) != manifest.get(key):
            raise ValueError(f'Cleanup manifest identity mismatch: {key}')
    for path, expected in {**manifest['sources'], **manifest['files']}.items():
        if file_hash(path) != expected:
            raise ValueError(f'Cleanup source or artifact changed: {path}')


def instance_name(name):
    match = RESIDENTIAL_INSTANCE.fullmatch(name)
    if match:
        return match[1]
    match = re.fullmatch(r'(?:col_|collision_)?([A-Za-z_]+_\d{4})(?:_\d{4}_\d{3,})?', name)
    return match[1] if match else None


def cleanup_groups(instances):
    """Conservative dependency closure; ambiguous/structural loads block removal."""
    groups = []
    for name, item in sorted(instances.items()):
        lo, hi = np.asarray(item['min']), np.asarray(item['max'])
        if item['category'] not in ROOT_CATEGORIES or lo[2] > .15 or hi[2] > 1.5:
            continue
        members, pending, blocked = {name}, [name], False
        while pending and not blocked:
            owner = instances[pending.pop()]
            a, b = np.asarray(owner['min']), np.asarray(owner['max'])
            for other, child in instances.items():
                if other in members:
                    continue
                c, d = np.asarray(child['min']), np.asarray(child['max'])
                overlap = np.maximum(np.minimum(b[:2], d[:2])-np.maximum(a[:2], c[:2]), 0)
                if np.prod(overlap) <= 1e-5 or not a[2]+.05 < c[2] <= b[2]+.06:
                    continue
                if child['category'] not in PORTABLE_CATEGORIES:
                    blocked = True
                    break
                members.add(other)
                pending.append(other)
        if not blocked:
            groups.append({'root': name, 'instances': sorted(members)})
    return groups


def usd_inventory(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    if stage.GetCompositionErrors():
        raise ValueError('Incomplete USD composition')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    result = {}
    # VLNVerse uses /Root/Meshes/<room>/<instance>, residential stages the asset prim above
    # each PlacedAssets Payload. Never infer identities from nested asset mesh names, which
    # repeat the outer instance name.
    for prim in stage.Traverse():
        parts = str(prim.GetPath()).split('/')
        if len(parts) == 5 and parts[2] == 'Meshes':
            name = prim.GetName()
            category = re.sub(r'_\d+$', '', name)
        elif len(parts) > 6 and parts[2] == 'PlacedAssets' and parts[-1] == 'Payload':
            prim = prim.GetParent()
            name = prim.GetName()
            category = residential_category(tuple(parts[3:-2]), name)
        else:
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            continue
        lo, hi = list(bounds.GetMin()), list(bounds.GetMax())
        if not np.isfinite([lo, hi]).all():
            raise ValueError('Nonfinite instance bounds')
        if name in result:
            old = result[name]
            old['paths'].append(str(prim.GetPath()))
            old['category'] = 'ambiguous_instance'
            old['min'] = np.minimum(old['min'], lo).tolist()
            old['max'] = np.maximum(old['max'], hi).tolist()
        else:
            result[name] = {'path': str(prim.GetPath()), 'paths': [str(prim.GetPath())],
                            'category': category, 'min': lo, 'max': hi}
    if not result:
        raise ValueError('No supported VLNVerse instance hierarchy')
    return result


def choose_cleanup_sets(triangles, obstacles, groups, rng, *, max_roots=2, limit=2, radius=.8,
                        candidate_floor=None):
    """Spatially diverse candidates with measurable clearance gain, not fixed sites."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    floor = (unary_union([Polygon(t) for t in triangles])
             if candidate_floor is None else candidate_floor).buffer(-radius)
    if floor.is_empty:
        return []
    lo, hi = np.asarray(floor.bounds[:2]), np.asarray(floor.bounds[2:])
    x, y = np.meshgrid(np.arange(lo[0]+.05, hi[0], .15), np.arange(lo[1]+.05, hi[1], .15))
    points = np.c_[x.ravel(), y.ravel()]
    inside = shapely.contains_xy(floor, points[:, 0], points[:, 1])
    blocked = {}
    for o in obstacles:
        if candidate_floor is not None and (o.get('category') == 'freemap_obstacle'
                                            or 'freemap_obstacle' in o['name']):
            # Optimistic candidate selection only. The builder releases cells
            # using exact floor/ownership/retained-collision checks, followed
            # by the normal full layout and navigation checks.
            continue
        name = instance_name(o['name']) or o['name']
        a, b = np.asarray(o['min'][:2])-radius-.05, np.asarray(o['max'][:2])+radius+.05
        blocked[name] = blocked.get(name, np.zeros(len(points), bool)) | np.all((points >= a) & (points <= b), axis=1)
    count = sum((m.astype(int) for m in blocked.values()), np.zeros(len(points), int))
    baseline = inside & (count == 0)
    candidates = []
    for n in range(1, max_roots+1):
        for selected in itertools.combinations(groups, n):
            removed = set().union(*(set(g['instances']) for g in selected))
            freed = sum((blocked[k].astype(int) for k in removed if k in blocked), np.zeros(len(points), int))
            gain = inside & (count-freed == 0) & ~baseline
            if gain.sum() < 2:
                continue
            candidates.append({'roots': [g['root'] for g in selected], 'instances': sorted(removed),
                               'gain_m2': float(gain.sum()*.15**2),
                               'gain_is_upper_bound': candidate_floor is not None})
    # Randomize alternatives at each budget; no global best-room cache.
    result = []
    for n in range(1, max_roots+1):
        available = [c for c in candidates if len(c['roots']) == n]
        if available:
            result.append(available[int(rng.integers(len(available)))])
    return result[:limit]


def build_variant(usd, mjcf, obstacle_path, inventory, selection, cache_root, *, reclaim_space=False):
    """Deactivate exact USD roots and remove every matching MJCF collision geom."""
    from pxr import Usd
    usd, mjcf, obstacle_path = map(lambda p: Path(p).resolve(), (usd, mjcf, obstacle_path))
    removed = set(selection['instances'])
    if not removed or not removed <= inventory.keys():
        raise ValueError('Unknown/empty removal set')
    groups = cleanup_groups(inventory)
    eligible = {g['root']: set(g['instances']) for g in groups}
    if not 1 <= len(selection['roots']) <= 2 or any(r not in eligible for r in selection['roots']):
        raise ValueError('Invalid furniture roots')
    if removed != set().union(*(eligible[r] for r in selection['roots'])):
        raise ValueError('Incomplete dependency closure')
    source_stage = Usd.Stage.Open(str(usd))
    sources = {str(Path(layer.realPath).resolve()): file_hash(layer.realPath)
               for layer in source_stage.GetUsedLayers() if layer.realPath}
    sources.update({str(p): file_hash(p) for p in (mjcf, obstacle_path)})
    ownership_bounds = None
    if reclaim_space:
        from . import scene_cleanup_freemap
        freemap_path = mjcf.parent.parent/'SceneMeta/freemap.npy'
        sources[str(freemap_path)] = file_hash(freemap_path)
        occupancy_path = freemap_path.with_name('occupancy.json')
        if occupancy_path.is_file():
            sources[str(occupancy_path)] = file_hash(occupancy_path)
            ownership_bounds = scene_cleanup_freemap.generated_map_ownership(
                json.loads(occupancy_path.read_text()), inventory, removed)
    source_xml = ET.parse(mjcf).getroot()
    compiler = source_xml.find('compiler')
    meshdir = compiler.get('meshdir', '.') if compiler is not None else '.'
    for mesh in source_xml.findall('./asset/mesh'):
        if mesh.get('file'):
            path = (mjcf.parent/meshdir/mesh.get('file')).resolve()
            sources[str(path)] = file_hash(path)
    identity = {'sources': sources, 'removed': sorted(removed), 'builder': file_hash(__file__)}
    if reclaim_space:
        # Code hashes identify the builder, but replay must not depend on a
        # mutable source checkout. Only immutable asset inputs are reverified.
        identity['space_builder'] = file_hash(scene_cleanup_freemap.__file__)
    variant_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(cache_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=variant_id[:12]+'-', dir=root))
    visual = output/'scene.usda'
    stage = Usd.Stage.CreateNew(str(visual)); stage.GetRootLayer().subLayerPaths = [str(usd)]
    stage.SetDefaultPrim(stage.GetPrimAtPath(source_stage.GetDefaultPrim().GetPath()))
    for name in removed:
        stage.OverridePrim(inventory[name]['path']).SetActive(False)
    stage.GetRootLayer().Save()
    for name, item in inventory.items():
        for path in item.get('paths', [item['path']]):
            prim = stage.GetPrimAtPath(path)
            if bool(prim and prim.IsActive()) != (name not in removed):
                raise RuntimeError('USD instance removal mismatch')
    tree = ET.parse(mjcf); xml = tree.getroot()
    compiler = xml.find('compiler')
    if compiler is not None:
        for key in ('meshdir', 'texturedir'):
            compiler.set(key, str((mjcf.parent/compiler.get(key, '.')).resolve()))
    # Relative include and asset paths must still resolve from the source tree.
    for item in xml.iter():
        if 'file' in item.attrib and item.tag in {'include', 'hfield', 'skin'}:
            item.set('file', str((mjcf.parent/item.get('file')).resolve()))
    counts = dict.fromkeys(removed, 0)
    for parent in xml.iter():
        for child in list(parent):
            if child.tag != 'geom':
                continue
            owner = instance_name(child.get('mesh', '')) or instance_name(child.get('name', ''))
            if owner in removed:
                parent.remove(child); counts[owner] += 1
    # Some small visual objects have no collision mesh; they still disappear
    # from USD. Every selected root must have a removed physical representation.
    if any(counts[root] == 0 for root in selection['roots']):
        raise ValueError('Selected furniture has no mapped collision geom')
    obstacles = json.loads(obstacle_path.read_text())
    obstacles['aabbs'] = [o for o in obstacles['aabbs'] if instance_name(o['name']) not in removed]
    space = {}
    if reclaim_space:
        obstacles, space = scene_cleanup_freemap.rebuild_cleanup_space(
            mjcf, tree, obstacles, freemap_path, removed, output,
            ownership_bounds=ownership_bounds)
        space['cell_ownership_policy'] = ('collision_and_generated_instance_bounds'
                                          if ownership_bounds is not None else 'collision_projection')
    physics_dir = output/'Mujoco' if reclaim_space else output
    physics = physics_dir/'scene.xml'; tree.write(physics, encoding='utf-8', xml_declaration=True)
    obstacle_output = physics_dir/'scene_obstacle_aabbs.json'; obstacle_output.write_text(json.dumps(obstacles, indent=2))
    if reclaim_space:
        import mujoco
        mujoco.MjModel.from_xml_path(str(physics))
    manifest = {**identity, 'variant_id': variant_id, 'roots': selection['roots'], 'usd': str(visual), 'mjcf': str(physics), 'obstacles': str(obstacle_output), 'collision_geoms_removed': counts,
                **space,
                'navmesh_policy': ('synchronized_owned_furniture_cells' if reclaim_space else 'unchanged_floor_geometry; all_remaining_obstacles_checked'),
                'files': {str(p): file_hash(p) for p in output.rglob('*') if p.is_file()}}
    (physics_dir/'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
