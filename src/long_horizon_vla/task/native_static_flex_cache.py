"""Opt-in, version-pinned cache for world-fixed MuJoCo flex geometry.

Build/preload happens before a worker starts. Registration is explicit and
limited to one live model/data pair per thread. Defaults never load the shim.

With the shim preloaded, MOMANIP_RECLAIM_STATIC_FLEX_ZERO_PAGES=1 enables
experimental Linux reclamation of verified-zero static-flex Jacobian pages at
data creation/reset/copy boundaries. Array sizes and contents stay unchanged;
nonzero spans, custom allocators and plugin models are skipped. This option is
off by default and is independent of cache registration.
"""

import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

_local = threading.local()


def build_cache_library(cache_root=None):
    import mujoco

    if mujoco.__version__ != "3.4.0":
        raise RuntimeError("Native static flex cache requires MuJoCo 3.4.0")
    package = Path(mujoco.__file__).parent
    engine = package / "libmujoco.so.3.4.0"
    compiler = shutil.which("gcc")
    if compiler is None or not engine.is_file():
        raise RuntimeError("Static flex cache needs gcc and libmujoco.so.3.4.0")
    source = Path(__file__).with_suffix(".c")
    files = [source, engine, *sorted((package / "include").rglob("*.h"))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    compiler_version = subprocess.check_output(
        [compiler, "--version"], text=True, timeout=10
    )
    identity = dict(files=hashes, compiler=compiler_version, flags="-O2 -Wall -Wextra")
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    from long_horizon_vla.common.private_cache import cache_file, private_cache

    root = private_cache("static-flex", cache_root)
    library = cache_file(root, f"cache-{digest}.so")
    manifest = cache_file(root, f"cache-{digest}.json")
    with cache_file(root, f"{digest}.lock").open("a") as lock:
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if library.exists() and manifest.exists():
            saved = json.loads(manifest.read_text())
            if (
                saved.get("library") != str(library)
                or saved.get("engine") != str(engine)
                or saved["library_sha256"]
                != hashlib.sha256(library.read_bytes()).hexdigest()
            ):
                raise RuntimeError("Cached static flex library identity changed")
        else:
            with tempfile.TemporaryDirectory(dir=root) as temporary:
                target = Path(temporary) / "cache.so"
                subprocess.run(
                    [
                        compiler,
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-fPIC",
                        "-shared",
                        str(source),
                        "-I",
                        str(package / "include"),
                        "-ldl",
                        "-o",
                        str(target),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                saved = dict(
                    **identity,
                    library=str(library),
                    engine=str(engine),
                    library_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    api_version=1,
                    mujoco_version=mujoco.__version__,
                )
                temporary_manifest = Path(temporary) / "manifest.json"
                temporary_manifest.write_text(json.dumps(saved, indent=2))
                target.chmod(0o700)
                temporary_manifest.chmod(0o600)
                target.replace(library)
                temporary_manifest.replace(manifest)
    return saved


def preload_environment(manifest, environment):
    result = dict(environment)
    entries = [manifest["library"], manifest["engine"]]
    if result.get("LD_PRELOAD"):
        entries.append(result["LD_PRELOAD"])
    result["LD_PRELOAD"] = ":".join(entries)
    result["MOMANIP_STATIC_FLEX_CACHE_MANIFEST"] = json.dumps(manifest)
    return result


def _api():
    api = getattr(_local, "api", None)
    if api is None:
        api = ctypes.CDLL(None)
        try:
            version = api.native_static_flex_cache_api_version()
        except AttributeError as exc:
            raise RuntimeError(
                "Static flex cache requested without worker preload"
            ) from exc
        if version != 1:
            raise RuntimeError("Unsupported static flex cache API")
        api.native_static_flex_cache_enable.argtypes = [ctypes.c_void_p] * 2
        api.native_static_flex_cache_enable.restype = ctypes.c_int
        api.native_static_flex_cache_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        _local.api = api
    return api


def release_static_flex_cache():
    """Drop strong references before replacing a live world; disabled is a no-op."""
    if getattr(_local, "registered", None) is not None:
        _api().native_static_flex_cache_enable(None, None)
        _local.registered = None


def attach_static_flex_cache(model, data):
    registered = getattr(_local, "registered", None)
    if registered is not None and registered[0] is model and registered[1] is data:
        stats = static_flex_cache_stats()
        if stats["signature_bytes"]:
            return stats
    release_static_flex_cache()
    manifest = json.loads(os.environ.get("MOMANIP_STATIC_FLEX_CACHE_MANIFEST", "null"))
    if manifest is None:
        raise RuntimeError("Static flex cache requires its build manifest")
    if not _api().native_static_flex_cache_enable(model._address, data._address):
        raise RuntimeError(
            "Static flex cache requires exclusively world-fixed rigid flexes"
        )
    # The C cache references their buffers. Keep exactly this pair alive until
    # explicit replacement; cache invalidation still handles resets and copies.
    _local.registered = (model, data)
    return dict(static_flex_cache_stats(), build=manifest)


def static_flex_cache_stats():
    if getattr(_local, "registered", None) is None:
        return None
    values = (ctypes.c_uint64 * 4)()
    _api().native_static_flex_cache_stats(values)
    return dict(
        zip(
            ("hits", "misses", "lifecycle_epoch", "signature_bytes"),
            values,
            strict=True,
        )
    )


def run_producer(argv):
    """Preload only the producer process, never its renderer/writer siblings."""
    if not argv:
        raise ValueError("Expected the producer Python script and its arguments")
    overrides = json.loads(os.environ.get("MOMANIP_TASK_OVERRIDES_JSON") or "{}")
    environment = dict(os.environ)
    # Isaac Sim carries its own USD runtime. Native layout discovery may use
    # isolated usd-core dependencies, but only the producer may import them.
    native_tasks = {"momanip_vln_pick_v1_5", "momanip_pick_v0_7"}
    native_pythonpath = environment.get("MOMANIP_NATIVE_PRODUCER_PYTHONPATH", "")
    if native_pythonpath and environment.get("DATAGEN_TASK") in native_tasks:
        environment["PYTHONPATH"] = os.pathsep.join(
            p for p in (environment.get("PYTHONPATH", ""), native_pythonpath) if p
        )
    if overrides.get("native_static_flex_cache", False):
        if (
            environment.get("DATAGEN_TASK") not in native_tasks
            or overrides.get("native_collision_backend", "prisms") != "rigid_flex"
        ):
            raise ValueError("Static flex cache requires a supported native rigid_flex producer")
        environment = preload_environment(build_cache_library(), environment)
    if wrapper := environment.get("MOMANIP_PHYSICS_ENTRY_WRAPPER"):
        if Path(argv[0]).name != "momanip_datagen_app.py" or not Path(wrapper).is_file():
            raise ValueError("Physics entry wrapper requires an existing wrapper and direct datagen script")
        argv = [wrapper, *argv]
    os.execvpe(sys.executable, [sys.executable, *argv], environment)


if __name__ == "__main__":
    run_producer(sys.argv[1:])
