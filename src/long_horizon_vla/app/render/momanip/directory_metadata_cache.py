"""Opt-in snapshot of directory entries for an immutable physical asset bundle.

Only names/inodes/cookies/types are cached in renderer memory. Asset contents,
file opens/stats and every other directory retain their normal filesystem I/O.
The operator must keep the published bundle unchanged for the process lifetime.
"""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _target_directory(environ):
    raw = environ.get("MOMANIP_ASSET_BUNDLE_ROOT")
    if not raw:
        raise ValueError("Directory metadata cache requires MOMANIP_ASSET_BUNDLE_ROOT")
    root = Path(raw).absolute()
    if root.resolve() != root or root.is_symlink():
        raise ValueError("Directory metadata cache requires a physical bundle path")
    manifest = root / "manifest.json"
    if (root / "BUILD_IN_PROGRESS").exists() or not manifest.is_file():
        raise ValueError("Directory metadata cache requires a completed published bundle")
    raw_manifest = manifest.read_bytes()
    if not isinstance(json.loads(raw_manifest), dict):
        raise ValueError("Invalid asset bundle manifest")
    target = root / "shared/materials/textures"
    if not target.is_dir() or target.resolve() != target:
        raise ValueError("Directory metadata cache requires the physical textures directory")
    return target, hashlib.sha256(raw_manifest).hexdigest()


def _build_library(source):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    from long_horizon_vla.common.private_cache import cache_file, private_cache

    cache = private_cache(f"readdir-{digest}")
    library = cache_file(cache, "cache.so")
    with cache_file(cache, "build.lock").open("a") as lock:
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as folder:
                temporary = Path(folder) / "cache.so"
                subprocess.run(
                    ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                     str(source), "-ldl", "-pthread", "-o", str(temporary)],
                    check=True, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                )
                temporary.chmod(0o700)
                temporary.replace(library)
    return library, digest


def enable_directory_metadata_cache():
    flag = os.environ.get("MOMANIP_RENDER_DIRECTORY_METADATA_CACHE", "0")
    if flag == "0":
        return
    if flag != "1":
        raise ValueError("MOMANIP_RENDER_DIRECTORY_METADATA_CACHE must be 0 or 1")
    target, manifest_hash = _target_directory(os.environ)
    source = Path(__file__).with_name("readdir_metadata_cache.c")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    token = hashlib.sha256(f"{digest}:{target}:{manifest_hash}".encode()).hexdigest()
    active = os.environ.get("MOMANIP_RENDER_READDIR_ACTIVE")
    if active:
        if active != token:
            raise RuntimeError("Renderer directory cache identity changed after exec")
        try:
            getter = ctypes.CDLL(None).momanip_readdir_cache_target
        except AttributeError as exc:
            raise RuntimeError("Renderer directory cache preload was not loaded") from exc
        getter.restype = ctypes.c_char_p
        if getter() != os.fsencode(target):
            raise RuntimeError("Renderer directory cache target mismatch")
        print(f"MOMANIP_RENDER_DIRECTORY_METADATA_CACHE target={target} manifest={manifest_hash}", flush=True)
        return
    library, _ = _build_library(source)
    environment = dict(os.environ)
    environment.update(MOMANIP_RENDER_READDIR_ACTIVE=token, MOMANIP_IMMUTABLE_READDIR=str(target))
    environment["LD_PRELOAD"] = str(library) + (
        " " + environment["LD_PRELOAD"] if environment.get("LD_PRELOAD") else ""
    )
    os.execvpe(sys.executable, [sys.executable, *sys.argv], environment)
