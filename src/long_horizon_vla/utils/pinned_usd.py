"""usd-core for scene cleanup in a Python that has no pxr of its own.

Isaac's simulator Python only has pxr once Kit runs, so the cleanup runtime and
its tools load a standalone usd-core there. Variants are built with 25.5, the
version of the physics environment, so it is pinned. The wheel lives outside
git: ``requirements/momanip-scene-cleanup.txt`` installed with ``--target``
into a directory named by ``MOMANIP_USD_CORE_DIR``; a checkout that carries the
legacy ``outputs/_release7_python_deps/usd-core-25.5`` keeps working. A code
tree without either (a ``git archive`` of a tag) fails here with what to
install, instead of a layout attempt failing mid-run.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

USD_CORE_VERSION = "25.5"
ENV = "MOMANIP_USD_CORE_DIR"
LEGACY = Path("outputs") / "_release7_python_deps" / f"usd-core-{USD_CORE_VERSION}"


def is_usd_core_dir(path: Path) -> bool:
    """A ``pip install --target`` directory of usd-core at the pinned version."""
    path = Path(path)
    return (path / "pxr").is_dir() and (path / f"usd_core-{USD_CORE_VERSION}.dist-info").is_dir()


def usd_core_dir(project: Path | None = None) -> Path:
    """The pinned usd-core directory: ``MOMANIP_USD_CORE_DIR``, else ``<project>/outputs/...``."""
    configured = os.environ.get(ENV)
    if configured:
        if not is_usd_core_dir(Path(configured)):
            raise RuntimeError(f"{ENV}={configured} is not a usd-core {USD_CORE_VERSION} --target directory")
        return Path(configured).resolve()
    if project is not None and is_usd_core_dir(Path(project) / LEGACY):
        return (Path(project) / LEGACY).resolve()
    raise RuntimeError(
        f"Pinned USD dependency is unavailable: install requirements/momanip-scene-cleanup.txt with "
        f"'pip install --target DIR' and set {ENV}=DIR (no {LEGACY} under {project})")


def ensure_pxr(project: Path | None = None) -> None:
    """Make ``pxr`` importable, from the pinned usd-core when the interpreter has none."""
    if importlib.util.find_spec("pxr") is None:
        sys.path.insert(0, str(usd_core_dir(project)))
