"""JSON and asset split helpers for released benchmarks."""
from __future__ import annotations

import errno
import hashlib
import json
import time
from pathlib import Path
from typing import Any

ROBOT_PROFILE = "g1_v230_a25"

READ_RETRIES = 4
READ_RETRY_SECONDS = 2.0


def read_json(path: Path) -> Any:
    for attempt in range(READ_RETRIES):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            if exc.errno != errno.EIO or attempt == READ_RETRIES - 1:
                raise
            time.sleep(READ_RETRY_SECONDS * (attempt + 1))


def write_json(path: Path, value: Any) -> None:
    """Atomic replace; never leaves a partial JSON document behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=_json_default).encode("utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


SPLITS = ("unseen", "seen", "train")


def asset_split_name(split: str | None) -> str:
    """The object/platform pool split of a benchmark split (None: unseen, older runs)."""
    split = split or "unseen"
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return "eval" if split == "unseen" else "train"


def runtime_versions():
    """Capture solver versions without importing GPU libraries before binding."""
    import os
    import platform
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for name in ("mujoco", "numpy", "jax", "jaxlib", "pyroki", "isaacsim", "trimesh", "rtree"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cpu = platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    except OSError:
        pass
    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    return {"packages": packages, "threads": {name: os.environ.get(name) for name in threads},
            "python": platform.python_version(), "cpu": cpu, "libc": list(platform.libc_ver())}
