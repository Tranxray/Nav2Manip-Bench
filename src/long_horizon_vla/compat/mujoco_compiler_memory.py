"""Release MuJoCo's retained XML specification at a completed reset boundary.

The compiled mjModel and mjData remain usable. This invalidates mj_saveLastXML
(including wrapper get_xml methods) until another XML load. Callers must opt in
only when their subsequent export path does not use that legacy API. Never call
concurrently with another MuJoCo model load or XML save.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import time


@lru_cache(maxsize=1)
def _native_releaser(library_path: str):
    library = ctypes.CDLL(library_path)
    release = library.mj_freeLastXML
    release.argtypes = []
    release.restype = None
    # Retain the library handle alongside its function pointer.
    return library, release


def release_last_xml() -> dict[str, object]:
    """Free the last compiler XML specification without changing model arrays.

    MuJoCo 3.4's Python bindings omit mj_freeLastXML. In that case use the
    library shipped with the imported package, never an arbitrary system copy.
    An unsupported or ambiguous package layout raises instead of reporting a
    successful release that did not happen.
    """
    import mujoco

    started = time.monotonic()
    release = getattr(mujoco, "mj_freeLastXML", None)
    backend = "python"
    if not callable(release):
        package = Path(mujoco.__file__).resolve().parent
        libraries = {
            path.resolve()
            for pattern in ("libmujoco.so*", "libmujoco*.dylib", "mujoco.dll")
            for path in package.glob(pattern)
            if path.is_file()
        }
        if len(libraries) != 1:
            raise RuntimeError(
                "Cannot identify the imported MuJoCo package's native library "
                f"for mj_freeLastXML: {sorted(map(str, libraries))}"
            )
        library_path = str(next(iter(libraries)))
        _, release = _native_releaser(library_path)
        backend = "bundled_native"
    release()
    return {
        "released": True,
        "backend": backend,
        "mujoco_version": mujoco.__version__,
        "elapsed_s": time.monotonic() - started,
    }


def release_last_xml_and_trim_heap() -> dict[str, object]:
    """Release the previous compiler specification before its replacement load.

    Use only at the same single-threaded, XML-export-safe boundaries as
    release_last_xml. Trimming is optional on platforms without malloc_trim;
    compiled models remain owned by their callers and are not deleted.
    """
    result = release_last_xml()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    result["heap_trim_available"] = trim is not None
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        result["heap_trim_result"] = int(trim(0))
    return result
