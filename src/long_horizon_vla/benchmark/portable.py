"""Map host directories to package-relative placeholders and scan for host paths.

The evaluator resolves asset and scene paths against the selected bundle.
Keep placeholder names stable when relocating existing archives.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any, Iterable

FORMAT = "release_placeholders_v1"
ROOT = "/momanip-release"
# The suffixes materialize() relocates in a cleanup variant.
VARIANT_TEXT = (".usda", ".xml", ".json", ".obj")
DATASET_TEXT = (".json", ".jsonl")
_CODE_TREE = re.compile(r"/[^\s\"'<>@]*?/\.cache/benchmark_code/([^/\s\"'<>@]+)")
# A root starts where a path may start (as in HOST_PATH) and ends at a separator or a delimiter.
_PATH_START = r"(?<![\w.\-])"
_PATH_END = r"(?![\w.\-])"
HOST_PATH = re.compile(r"(?<![\w.\-])/(?:mnt|home|root|tmp|opt|workspace|cpfs|nas|dev/shm)/[^\s\"'<>@]*")


def asset_root(bundle: str | Path) -> str:
    return f"{ROOT}/assets/{Path(bundle).name}"


class Rewriter:
    """Host roots -> placeholders, then old cleanup digests -> new."""

    def __init__(self, *, assets: Iterable[str | Path], cleanup_caches: Iterable[str | Path] = (),
                 runs: Iterable[str | Path] = (), python_env: str | Path | None = None):
        roots = {}
        if python_env:
            prefix = str(python_env).rstrip("/")
            if not prefix or not Path(prefix).is_absolute():
                raise ValueError("Expected an absolute Python environment directory")
            roots[prefix] = f"{ROOT}/python"
        for kind, values in (("assets", assets), ("scene_cleanup", cleanup_caches), ("runs", runs)):
            for value in values:
                if not value:
                    continue
                for spelling in {str(value).rstrip("/"), str(Path(value).resolve())}:
                    roots[spelling] = (asset_root(value) if kind == "assets" else f"{ROOT}/scene_cleanup"
                                       if kind == "scene_cleanup" else f"{ROOT}/runs/{Path(value).name}")
        # Longest first: a cleanup cache lies inside a code tree, a run inside an output root.
        # Match complete roots so a path with a shared prefix stays unchanged.
        self.roots = [(re.compile(_PATH_START + re.escape(host) + _PATH_END), placeholder)
                      for host, placeholder in sorted(roots.items(), key=lambda item: -len(item[0]))]
        self.digests: dict[str, str] = {}

    def text(self, value: str) -> str:
        for host, placeholder in self.roots:
            value = host.sub(lambda _, placeholder=placeholder: placeholder, value)
        value = _CODE_TREE.sub(lambda m: f"{ROOT}/code/{m.group(1)}", value)
        for old, new in self.digests.items():
            value = value.replace(old, new)
        return value

    def json(self, value: Any) -> Any:
        return json.loads(self.text(json.dumps(value)))

    def file(self, path: Path) -> list[str]:
        """Rewrite one text file in place; returns the host paths left in it."""
        path = Path(path)
        packed = path.name.endswith(".json.gz")
        raw = gzip.decompress(path.read_bytes()) if packed else path.read_bytes()
        text = raw.decode("utf-8")
        new = self.text(text)
        if new != text:
            path.write_bytes(gzip.compress(new.encode("utf-8"), mtime=0) if packed else new.encode("utf-8"))
        return HOST_PATH.findall(new)

    def tree(self, root: Path) -> list[str]:
        left = []
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and (path.suffix in DATASET_TEXT or path.name.endswith(".json.gz")):
                left += [f"{path}: {p}" for p in self.file(path)]
        return left


def scan(root: Path, limit: int = 100) -> list[dict[str, str]]:
    """Host paths in a package's text files (the audit of a package with ``host_paths``)."""
    found = []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or not (path.suffix in DATASET_TEXT + VARIANT_TEXT or path.name.endswith(".json.gz")):
            continue
        raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".json.gz") else path.read_bytes()
        for match in HOST_PATH.findall(raw.decode("utf-8", errors="replace")):
            found.append({"file": path.relative_to(root).as_posix(), "path": match})
            if len(found) >= limit:
                return found
    return found
