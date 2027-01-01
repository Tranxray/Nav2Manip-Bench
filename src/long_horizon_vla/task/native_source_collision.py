"""Preserve published scene colliders and replace only their local overlap."""
from copy import deepcopy
from long_horizon_vla.common.asset_bundle import scene_file
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def is_source_collider(name):
    leaf = name.rsplit('/', 1)[-1]
    return (leaf.startswith('collision_')
            and not leaf.startswith(('collision_floor_', 'collision_freemap_obstacle_'))
            and '_native_residual_' not in leaf)


def source_records(scene, instances, removed):
    """Use published geometry, including repaired hulls; never reconvert it."""
    path = scene_file(scene, 'mjcf')
    root = ET.parse(path).getroot()
    world = root.find('worldbody')
    if world is None or world.findall('body') or root.findall('include'):
        raise ValueError('Native cleanup requires a flat, self-contained Astra MJCF')
    compiler = root.find('compiler')
    meshdir = path.parent / (compiler.get('meshdir', '.') if compiler is not None else '.')
    assets = {a.get('name'): a for a in root.findall('asset/mesh')}
    labels = {}
    for instance in instances:
        labels.setdefault(instance.rsplit('/', 1)[-1], set()).add(instance)
    rows, dependencies = [], {path.resolve()}
    for geom in world.findall('geom'):
        if not is_source_collider(geom.get('name', '')):
            continue
        if int(geom.get('contype', '1')) == 0 and int(geom.get('conaffinity', '1')) == 0:
            continue
        name = geom.get('name')[len('collision_'):]
        matches = [label for label in labels if name == label or name.startswith(label + '_')]
        owners = labels[max(matches, key=len)] if matches else set()
        if owners & removed and (len(owners) != 1):
            raise ValueError(f'Ambiguous source collider ownership: {geom.get("name")}')
        mesh = deepcopy(assets[geom.get('mesh')]) if geom.get('mesh') else None
        source = (meshdir / mesh.get('file')).resolve() if mesh is not None else None
        if source is not None:
            dependencies.add(source)
        rows.append({'geom': deepcopy(geom), 'mesh': mesh, 'file': source,
                     'owners': sorted(owners), 'removed': bool(owners & removed)})
    return rows, dependencies


def append_source_colliders(mjcf, rows):
    """Copy immutable mesh bytes into the variant and preserve XML attributes."""
    mjcf = Path(mjcf)
    root = ET.parse(mjcf).getroot()
    asset, world = root.find('asset'), root.find('worldbody')
    mesh_names = {m.get('name') for m in asset.findall('mesh')}
    kept, removed = [], []
    for row in rows:
        geom = deepcopy(row['geom'])
        entry = {'geom': geom.get('name'), 'instances': row['owners']}
        if row['removed']:
            removed.append(entry)
            continue
        mesh = deepcopy(row['mesh'])
        if mesh is not None and mesh.get('name') not in mesh_names:
            relative = Path('source_collision_meshes') / (mesh.get('name') + row['file'].suffix)
            target = mjcf.parent / relative
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(row['file'], target)
            mesh.set('file', relative.as_posix())
            asset.append(mesh)
            mesh_names.add(mesh.get('name'))
        world.append(geom)
        kept.append(entry)
    ET.ElementTree(root).write(mjcf, encoding='utf-8', xml_declaration=True)
    return {'retained': kept, 'removed': removed, 'policy': 'published_source_colliders'}


def _convex_hull(vertices):
    # Work near the origin so scene placement does not worsen conditioning.
    scale = max(float(np.ptp(vertices, axis=0).max()), 1e-12)
    return ConvexHull((vertices - vertices.mean(axis=0)) / scale, qhull_options='Qx')


def _halfspace(vertices, axis, bound, upper):
    """Clip a convex solid by an axis plane, retaining its true convex shape."""
    signed = (vertices[:, axis] - bound) * (1 if upper else -1)
    inside = signed <= 0
    if inside.all():
        return vertices
    if not inside.any():
        return None
    hull = _convex_hull(vertices)
    edges = np.unique(np.sort(np.concatenate([hull.simplices[:, [0, 1]],
        hull.simplices[:, [1, 2]], hull.simplices[:, [2, 0]]]), axis=1), axis=0)
    crossed = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
    a, b = crossed[:, 0], crossed[:, 1]
    fractions = signed[a] / (signed[a] - signed[b])
    points = np.vstack([vertices[inside], vertices[a] + fractions[:, None] * (vertices[b] - vertices[a])])
    # Plane intersections can produce vertices only a few nanometres apart.
    # A 10 nm grid removes numerical slivers, far below the 1 mm native skin.
    points = np.unique(np.round(points, 8), axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0], tol=1e-8) < 3:
        return None
    return points[_convex_hull(points).vertices]


def subtract_convex_boxes(vertices, boxes):
    """Disjoint convex pieces of a source hull outside the local coverage union."""
    pieces = [np.unique(np.round(vertices, 8), axis=0)]
    for lo, hi in boxes:
        result = []
        for vertices in pieces:
            if np.any(vertices.max(axis=0) <= lo) or np.any(vertices.min(axis=0) >= hi):
                result.append(vertices)
                continue
            core = vertices
            for axis in range(3):
                for bound, outside_upper in ((lo[axis], True), (hi[axis], False)):
                    if core is None:
                        break
                    outside = _halfspace(core, axis, bound, outside_upper)
                    if outside is not None:
                        result.append(outside)
                    core = _halfspace(core, axis, bound, not outside_upper)
        pieces = result
    return pieces


def replace_source_overlap(spec, model, data, coverage, attributes):
    """Split static source colliders; keep all outside volume and material values."""
    disabled, residuals = [], 0
    for geom in list(spec.geoms):
        if not is_source_collider(geom.name or '') or not (geom.contype or geom.conaffinity):
            continue
        gid = model.geom(geom.name).id
        bid = int(model.geom_bodyid[gid])
        ancestor = bid
        while ancestor and not (model.body_jntnum[ancestor] or model.body_mocapid[ancestor] >= 0):
            ancestor = int(model.body_parentid[ancestor])
        if ancestor:
            continue  # Robot and spawned rigid bodies are not scene proxies.
        rotation = data.geom_xmat[gid].reshape(3, 3)
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            local = model.mesh_vert[start:start + count]
        elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            from itertools import product
            local = np.array(list(product((-1., 1.), repeat=3))) * model.geom_size[gid]
        else:
            raise ValueError(f'Unsupported static source collider: {geom.name}')
        vertices = local @ rotation.T + data.geom_xpos[gid]
        if not any(np.all(vertices.max(axis=0) > lo) and np.all(vertices.min(axis=0) < hi) for lo, hi in coverage):
            continue
        props = {key: np.array(getattr(geom, key), copy=True) for key in attributes}
        geom.contype = geom.conaffinity = 0
        disabled.append(geom.name)
        body = spec.worldbody if bid == 0 else spec.body(model.body(bid).name)
        inverse = data.xmat[bid].reshape(3, 3)
        for i, piece in enumerate(subtract_convex_boxes(vertices, coverage)):
            name = f'{geom.name}_native_residual_{i}'
            local = (piece - data.xpos[bid]) @ inverse
            center = local.mean(axis=0)
            # Mesh vertices are stored as float32 by MuJoCo. Center each piece
            # before conversion so thin boundary slabs keep their thickness.
            spec.add_mesh(name=name, uservert=(local - center).reshape(-1).tolist())
            residual = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                                     meshname=name, pos=center)
            for key, value in props.items():
                setattr(residual, key, value)
            residuals += 1
    return {'disabled_source_colliders': disabled, 'source_residual_parts': residuals,
            'source_clip_vertex_resolution_m': 1e-8}


def clip_triangles_to_boxes(triangles, owners, boxes):
    """Restrict native surfaces to the same volume removed from source proxies."""
    output, output_owners = [], []
    # Coverage boxes may overlap. Make their union disjoint first.
    from .native_support_runtime import subtract_boxes
    disjoint = []
    for lo, hi in boxes:
        disjoint.extend(subtract_boxes(lo, hi, disjoint))
    mins, maxs = triangles.min(axis=1), triangles.max(axis=1)
    for lo, hi in disjoint:
        ids = np.flatnonzero(np.all(maxs >= lo, axis=1) & np.all(mins <= hi, axis=1))
        inside = np.all(mins[ids] >= lo, axis=1) & np.all(maxs[ids] <= hi, axis=1)
        # Keep interior triangles in contiguous blocks instead of constructing
        # a separate NumPy view object for every triangle in a large scene.
        if inside.any():
            output.append(triangles[ids[inside]])
        output_owners.extend(owners[idx] for idx in ids[inside])
        for idx in ids[~inside]:
            polygon = triangles[idx]
            for axis in range(3):
                for bound, sign in ((lo[axis], -1), (hi[axis], 1)):
                    if not len(polygon):
                        break
                    clipped = []
                    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                        da, db = sign * (a[axis] - bound), sign * (b[axis] - bound)
                        if da <= 0:
                            clipped.append(a)
                        if (da <= 0) != (db <= 0):
                            clipped.append(a + da / (da - db) * (b - a))
                    polygon = np.asarray(clipped)
            for i in range(1, len(polygon) - 1):
                triangle = np.array([polygon[0], polygon[i], polygon[i + 1]])
                if np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])) > 1e-12:
                    output.append(triangle[None, :, :])
                    output_owners.append(owners[idx])
    result = (output[0] if len(output) == 1 else np.concatenate(output)) if output else np.empty((0, 3, 3))
    return result, output_owners


def build_scene_variant(source_scene, inventory, support_id, surface_paths,
                        approach_paths, output, *, cleanup_config=None):
    """Extend the frozen cleanup decision builder with published collision data.

    Offline audit decisions and their code certificates remain unchanged. This
    runtime builder signs a new identity including the published collision files.
    """
    import hashlib
    import json
    from .native_furniture_variant import build_scene_variant as build_visual_variant
    from .native_scene_variant import sha256, converter
    from long_horizon_vla.app.task.momanip.native_support_surfaces import read_usd_geometry

    source_scene, output = Path(source_scene).resolve(), Path(output).resolve()
    if output.is_relative_to(source_scene):
        raise ValueError('Variant output must be outside the original scene tree')
    meshes, _ = read_usd_geometry(scene_file(source_scene, 'usd'))
    rows, dependencies = source_records(
        source_scene, {m.instance_path for m in meshes}, set(surface_paths) | set(approach_paths))
    obstacle_path = scene_file(source_scene, 'obstacles')
    if obstacle_path.exists():
        dependencies.add(obstacle_path)
    fingerprints = {str(path): sha256(path) for path in sorted(dependencies)}
    manifest = build_visual_variant(source_scene, inventory, support_id,
        surface_paths, approach_paths, output, cleanup_config=cleanup_config)
    # Each worker owns a private output directory. Publish only the completed
    # collision-aware manifest, excluding the earlier manifest from its hashes.
    (output / 'variant.json').unlink()
    report = append_source_colliders(manifest['mjcf'], rows)
    if obstacle_path.exists():
        kept = {row['geom'] for row in report['retained']}
        extra = [row for row in json.loads(obstacle_path.read_text())['aabbs']
                 if 'collision_' + row['name'] in kept]
        variant_obstacles = output / 'Mujoco/scene_obstacle_aabbs.json'
        obstacles = json.loads(variant_obstacles.read_text())
        obstacles['aabbs'].extend(extra)
        variant_obstacles.write_text(json.dumps(obstacles, indent=2))
    manifest['sources'].update(fingerprints)
    manifest['builder_sha256'] = hashlib.sha256(
        (manifest['builder_sha256'] + sha256(__file__)).encode()).hexdigest()
    identity = {key: manifest[key] for key in ('schema', 'builder_sha256',
        'sources', 'support_id', 'removed_surface', 'removed_approach', 'proposal_id')}
    variant_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    scan = hashlib.sha256((inventory['scan_fingerprint'] + variant_id).encode()).hexdigest()
    inv_path = Path(manifest['inventory_root']) / 'scenes' / f'{output.name}.json'
    filtered = json.loads(inv_path.read_text())
    filtered.update(scan_fingerprint=scan, scene_variant_id=variant_id)
    inv_path.write_text(json.dumps(filtered, indent=2))
    manifest.update(variant_id=variant_id, variant_scan_fingerprint=scan,
        source_collisions=report, physics_mode='published_source_colliders_with_native_local_replacement')
    relative = Path('src/long_horizon_vla/task/native_source_collision.py')
    destination = output / 'code' / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(Path(__file__).read_bytes())
    manifest['generated_files'] = converter()._generated_files(output)
    if any(sha256(path) != expected for path, expected in manifest['sources'].items()):
        raise RuntimeError('Source changed while building collision-aware variant')
    manifest.pop('manifest_sha256', None)
    manifest['manifest_sha256'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (output / 'variant.json').write_text(json.dumps(manifest, indent=2))
    return manifest
