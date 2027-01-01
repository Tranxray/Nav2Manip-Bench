"""Optional reclamation for the single-producer native collection lifecycle.

MuJoCo's last-XML specification is process-global and separate from live models.
Call only when no consumer needs mj_saveLastXML and model loading is serialized.
The native collector rebuilds from simulator.world.get_xml(), not saveLastXML.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import mujoco


@lru_cache(maxsize=1)
def _release_function():
    bound = getattr(mujoco, 'mj_freeLastXML', None)
    if bound is not None:
        return bound
    library = Path(mujoco.__file__).parent / f'libmujoco.so.{mujoco.__version__}'
    if not library.is_file():
        raise RuntimeError(f'Cannot locate the loaded MuJoCo library: {library}')
    # Keep the GIL while releasing the global spec. The caller additionally
    # holds the simulator lock; this does not authorize concurrent XML loaders.
    release = ctypes.PyDLL(str(library)).mj_freeLastXML
    release.argtypes = []
    release.restype = None
    return release


def _rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    return None


def release_last_xml_cache():
    """Release compiler-only state; no mjModel/mjData or geometry edits.

    malloc_trim returns already-free allocator pages as well, so the recorded
    RSS delta is combined reclamation, not an exact XML-cache object size.
    """
    release = _release_function()
    before = _rss_bytes()
    release()
    after_release = _rss_bytes()
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
    return dict(rss_before_bytes=before, rss_after_release_bytes=after_release,
                rss_after_trim_bytes=_rss_bytes(), allocator_trim=trim is not None)


def share_scene_geometry_index(meshes, reference_index):
    """Reuse identical read-only geometry/bounds, retaining the new mesh order.

    ObstacleIndex already shares these arrays in excluding_instances(). Here
    the variant has still been independently loaded and validated from USD.
    Only byte-identical arrays with matching mesh metadata may share storage.
    Reported bytes are avoided array allocations, not a measurement of RSS.
    """
    from dataclasses import replace

    import numpy as np

    from long_horizon_vla.app.task.momanip.native_support_surfaces import ObstacleIndex

    def key(mesh):
        return (mesh.prim_path, mesh.instance_path, mesh.category,
                mesh.winding_sign, mesh.asset_part_digest)

    references = {}
    for i, mesh in enumerate(reference_index.meshes):
        identity = key(mesh)
        # Ambiguous identities are never used for sharing.
        references[identity] = None if identity in references else i

    def identical(a, b):
        if (a.shape != b.shape or a.dtype != b.dtype or
                not a.flags.c_contiguous or not b.flags.c_contiguous):
            return False
        # Bounded temporary comparison buffers; compare bits, including signed
        # zero, rather than accepting numerically equal but different arrays.
        return all(np.array_equal(a[i:i+65536].view(np.uint8),
                                  b[i:i+65536].view(np.uint8))
                   for i in range(0, len(a), 65536))

    index = object.__new__(ObstacleIndex)
    index.meshes, index.bounds = [], []
    report = dict(shared_meshes=0, total_meshes=0,
                  shared_triangle_bytes=0, shared_bound_bytes=0,
                  comparison='matching_metadata_and_exact_array_bytes')
    for mesh in meshes:
        if not len(mesh.triangles):
            continue
        report['total_meshes'] += 1
        i = references.get(key(mesh))
        if i is not None and identical(mesh.triangles, reference_index.meshes[i].triangles):
            triangles = reference_index.meshes[i].triangles
            lo, hi = reference_index.bounds[i]
            index.meshes.append(replace(mesh, triangles=triangles))
            report['shared_meshes'] += 1
            report['shared_triangle_bytes'] += triangles.nbytes
            report['shared_bound_bytes'] += lo.nbytes + hi.nbytes
        else:
            index.meshes.append(mesh)
            lo, hi = mesh.triangles.min(axis=1), mesh.triangles.max(axis=1)
        index.bounds.append((lo, hi))
    index.mins = np.asarray([lo.min(axis=0) for lo, hi in index.bounds])
    index.maxs = np.asarray([hi.max(axis=0) for lo, hi in index.bounds])
    return index, report
