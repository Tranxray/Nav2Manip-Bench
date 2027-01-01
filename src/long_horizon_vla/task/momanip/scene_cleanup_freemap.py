"""Select furniture-owned raster cells after an authorized scene cleanup.

This does not modify scene assets or perform navigation checks. A caller must
update collision obstacles and the sampling mesh together before using the map.
"""
import numpy as np
import shapely


def generated_map_ownership(metadata, inventory, removed):
    """Use instance bounds only for maps declaring that generation method."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    if (metadata.get('generated') is not True or metadata.get('generation_method')
            != 'floor_mesh_room_polygons_and_object_bounds'):
        return None
    owned, retained = [], []
    for name, item in inventory.items():
        lo, hi = np.asarray(item['min']), np.asarray(item['max'])
        if (lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all()
                or np.any(hi < lo)):
            raise ValueError('Invalid source instance bounds')
        if name.startswith(('floor_', 'ceiling_')):
            continue
        polygon = box(*lo[:2], *hi[:2])
        if name in removed:
            owned.append(polygon)
        elif hi[2] >= .05 and lo[2] <= 1.65:
            retained.append(polygon)
    return unary_union(owned), unary_union(retained)


def remaining_obstacle_rectangles(bounds, freed_cells, x_edges, y_edges):
    """Clip an axis-aligned obstacle only inside released raster cells.

    Preserve the original obstacle boundary, including the converter's inset.
    Re-exporting occupancy boxes would move that boundary outside the released
    cells. Return non-overlapping rectangles, or fail if the supplied raster
    edges cannot describe the exact difference.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (4,) or not np.all(np.isfinite(bounds))
            or np.any(bounds[2:] <= bounds[:2])):
        raise ValueError("Invalid obstacle bounds")
    if not freed_cells.is_valid:
        raise ValueError("Invalid released-cell geometry")
    original = box(*bounds)
    remaining = original.difference(freed_cells)
    if remaining.equals(original):
        return [tuple(bounds)]
    if remaining.is_empty:
        return []
    axes = []
    for edges, low, high in zip((x_edges, y_edges), bounds[:2], bounds[2:]):
        edges = np.asarray(edges, dtype=float)
        if edges.ndim != 1 or not np.all(np.isfinite(edges)):
            raise ValueError("Invalid raster edges")
        axes.append(np.unique(np.r_[low, edges[(edges > low) & (edges < high)], high]))
    xs, ys = axes
    xx, yy = np.meshgrid((xs[:-1]+xs[1:])/2, (ys[:-1]+ys[1:])/2)
    mask = shapely.contains_xy(remaining, xx, yy)
    rectangles = []
    for row in range(mask.shape[0]):
        col = 0
        while col < mask.shape[1]:
            if not mask[row, col]:
                col += 1
                continue
            end = col+1
            while end < mask.shape[1] and mask[row, end]:
                end += 1
            bottom = row+1
            while bottom < mask.shape[0] and np.all(mask[bottom, col:end]):
                bottom += 1
            rectangles.append((xs[col], ys[row], xs[end], ys[bottom]))
            mask[row:bottom, col:end] = False
            col = end
    actual = unary_union([box(*rect) for rect in rectangles])
    if actual.symmetric_difference(remaining).area > 1e-9:
        raise ValueError("Released geometry does not follow supplied raster edges")
    return rectangles


def _cell_edges(centers):
    centers = np.asarray(centers, dtype=float)
    delta = np.diff(centers)
    if (len(centers) < 2 or not np.all(np.isfinite(centers))
            or not (np.all(delta > 0) or np.all(delta < 0))):
        raise ValueError("Freemap coordinates must be finite and strictly monotonic")
    return np.r_[centers[0]-delta[0]/2, (centers[:-1]+centers[1:])/2,
                 centers[-1]+delta[-1]/2]


def reclaim_furniture_cells(freemap, *, floor, removed_collision, remaining_collision,
                            ownership_bounds=None):
    """Return a copied freemap and a mask of cells that may be released.

    Inputs are physical floor and projected convex collision geometry, including
    every retained structure in the navigation height band. Optional bounds must
    come from a map explicitly generated from instance bounds, and include both
    removed and retained instances. Only original value-0 cells can change.
    A whole cell must have floor and
    must not even touch retained collision. Value 1 and exterior value 2 remain
    unchanged. Object/robot clearance still requires full placement checks.
    """
    array = np.asarray(freemap)
    if array.ndim != 2 or min(array.shape) < 3:
        raise ValueError("Invalid freemap shape")
    xe, ye = _cell_edges(array[0, 1:]), _cell_edges(array[1:, 0])
    values = array[1:, 1:]
    if not np.all(np.isin(values, (0, 1, 2))):
        raise ValueError("Unsupported freemap occupancy value")
    if floor.is_empty or any(not g.is_valid for g in (floor, removed_collision, remaining_collision)):
        raise ValueError("Missing or invalid collision geometry")
    rows, columns = np.where(values == 0)
    cells = shapely.box(np.minimum(xe[columns], xe[columns+1]),
                        np.minimum(ye[rows], ye[rows+1]),
                        np.maximum(xe[columns], xe[columns+1]),
                        np.maximum(ye[rows], ye[rows+1]))
    owned = shapely.area(shapely.intersection(removed_collision, cells)) > 1e-10
    if ownership_bounds is not None:
        removed_bounds, retained_bounds = ownership_bounds
        if not removed_bounds.is_valid or not retained_bounds.is_valid:
            raise ValueError("Invalid map ownership bounds")
        owned |= ((shapely.area(shapely.intersection(removed_bounds, cells)) > 1e-10)
                  & shapely.disjoint(retained_bounds, cells))
    supported = shapely.covers(floor.buffer(1e-7), cells)
    clear = shapely.disjoint(remaining_collision, cells)
    eligible = owned & supported & clear
    changed = np.zeros(values.shape, dtype=bool)
    changed[rows[eligible], columns[eligible]] = True
    result = array.copy()
    result[1:, 1:][changed] = 1
    return result, changed


def collision_projection(model, data, geom_id):
    """World convex vertices for the supported static scene collision types."""
    import itertools
    import mujoco

    kind = model.geom_type[geom_id]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        vertices = np.asarray(list(itertools.product((-1, 1), repeat=3))) * model.geom_size[geom_id]
    else:
        raise ValueError(f"Unsupported scene collision type: {model.geom(geom_id).name}")
    return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


def furniture_cell_geometry(model, data, removed):
    """Conservative floor/ownership/retained projections for cell release."""
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union
    from .scene_cleanup import instance_name

    floors, owned, retained = [], [], []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        name = model.geom(g).name
        if 'freemap_obstacle' in name:
            continue
        vertices = collision_projection(model, data, g)
        polygon = MultiPoint(vertices[:, :2]).convex_hull
        if polygon.area < 1e-10:
            continue
        owner = instance_name(name) or name
        if owner.startswith('floor_'):
            floors.append(polygon)
        elif vertices[:, 2].max() >= .05 and vertices[:, 2].min() <= 1.65:
            (owned if owner in removed else retained).append(polygon)
    return dict(floor=unary_union(floors), removed_collision=unary_union(owned),
                remaining_collision=unary_union(retained))


def write_sampling_mesh(freemap, path):
    """Write a rectangular triangulation of exactly the value-1 cells."""
    from pathlib import Path

    xs, ys = _cell_edges(freemap[0, 1:]), _cell_edges(freemap[1:, 0])
    mask = freemap[1:, 1:] == 1
    lines, count = ['# Cleanup sampling mesh: value-1 cells only'], 0
    for row in range(mask.shape[0]):
        col = 0
        while col < mask.shape[1]:
            if not mask[row, col]:
                col += 1
                continue
            end = col+1
            while end < mask.shape[1] and mask[row, end]:
                end += 1
            bottom = row+1
            while bottom < mask.shape[0] and np.all(mask[bottom, col:end]):
                bottom += 1
            x0, x1 = sorted((xs[col], xs[end]))
            y0, y1 = sorted((ys[row], ys[bottom]))
            lines.extend(f'v {x:.12g} {y:.12g} 0' for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)))
            lines.extend((f'f {count+1} {count+2} {count+3}', f'f {count+1} {count+3} {count+4}'))
            count += 4
            mask[row:bottom, col:end] = False
            col = end
    if not count:
        raise ValueError('Cleanup map has no free sampling cells')
    Path(path).write_text('\n'.join(lines)+'\n')


def rebuild_cleanup_space(source_mjcf, tree, obstacles, freemap_path, removed, output,
                          *, ownership_bounds=None):
    """Synchronize anonymous collision, freemap and sampler in a new variant.

    ``tree`` already excludes the authorized native furniture. Source files are
    immutable. Anonymous obstacles must be axis-aligned boxes; fail closed on
    other geometry. All untouched native geoms retain their XML definitions.
    """
    import mujoco
    import trimesh
    from pathlib import Path
    from xml.etree import ElementTree as ET
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union

    model = mujoco.MjModel.from_xml_path(str(source_mjcf))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    original = np.load(freemap_path)
    updated, changed = reclaim_furniture_cells(
        original, **furniture_cell_geometry(model, data, removed),
        ownership_bounds=ownership_bounds)
    xs, ys = _cell_edges(original[0, 1:]), _cell_edges(original[1:, 0])
    r, c = np.where(changed)
    freed = unary_union(shapely.box(np.minimum(xs[c], xs[c+1]), np.minimum(ys[r], ys[r+1]),
                                    np.maximum(xs[c], xs[c+1]), np.maximum(ys[r], ys[r+1])))
    output = Path(output)
    mjdir, metadir = output/'Mujoco', output/'SceneMeta'
    mjdir.mkdir(); metadir.mkdir(); (mjdir/'meshes').mkdir()
    np.save(metadir/'freemap.npy', updated)
    write_sampling_mesh(updated, mjdir/'navmesh.obj')
    xml = tree.getroot()
    asset = xml.find('asset')
    if asset is None:
        asset = ET.SubElement(xml, 'asset')
    world = xml.find('worldbody')
    new_obstacles = [o for o in obstacles['aabbs']
                     if o.get('category') != 'freemap_obstacle' and 'freemap_obstacle' not in o['name']]
    modified = 0
    for parent in list(xml.iter()):
        for geom in list(parent):
            if geom.tag != 'geom' or 'freemap_obstacle' not in geom.get('name', ''):
                continue
            gid = model.geom(geom.get('name')).id
            vertices = collision_projection(model, data, gid)
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            bounds = (*lo[:2], *hi[:2])
            polygon = MultiPoint(vertices[:, :2]).convex_hull
            if abs(polygon.area-np.prod(hi[:2]-lo[:2])) > 1e-8:
                raise ValueError('Anonymous obstacle is not an axis-aligned box')
            rectangles = remaining_obstacle_rectangles(bounds, freed, xs, ys)
            if rectangles == [bounds]:
                new_obstacles.append(dict(name=geom.get('name'), category='freemap_obstacle', min=lo.tolist(), max=hi.tolist()))
                continue
            modified += 1
            parent.remove(geom)
            for index, rect in enumerate(rectangles):
                low, high = np.r_[rect[:2], lo[2]], np.r_[rect[2:], hi[2]]
                name = geom.get('name')+f'_piece_{index:04d}'
                mesh_name = 'mesh_'+name
                path = (mjdir/'meshes'/f'{name}.stl').resolve()
                mesh = trimesh.creation.box(extents=high-low,
                    transform=trimesh.transformations.translation_matrix((low+high)/2))
                mesh.export(path)
                ET.SubElement(asset, 'mesh', name=mesh_name, file=str(path))
                attrs = dict(geom.attrib)
                for key in ('pos', 'quat', 'euler', 'axisangle', 'xyaxes', 'zaxis', 'size', 'fromto'):
                    attrs.pop(key, None)
                attrs.update(name=name, mesh=mesh_name, type='mesh')
                ET.SubElement(world, 'geom', attrs)
                new_obstacles.append(dict(name=name, category='freemap_obstacle', min=low.tolist(), max=high.tolist()))
    obstacles = {**obstacles, 'aabbs': new_obstacles}
    return obstacles, dict(freemap=str(metadir/'freemap.npy'), navmesh=str(mjdir/'navmesh.obj'),
                           reclaimed_cells=int(changed.sum()), anonymous_geoms_modified=modified)
