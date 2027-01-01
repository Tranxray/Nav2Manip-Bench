#!/usr/bin/env python3
"""Verify a portable compact G1 asset bundle against its complete file index."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re


def inventory(root):
    """Enumerate regular files without following filesystem links."""
    with os.scandir(root) as entries:
        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                yield from inventory(path)
            elif entry.is_file(follow_symlinks=False):
                yield path
            else:
                raise ValueError(f"Unexpected link or special file: {path}")


def verify(bundle, *, expected_manifest=None, workers=8):
    root = Path(bundle).resolve(strict=True)
    manifest_file = root / "manifest.json"
    index_file = root / "checksums.jsonl"
    if (root / "BUILD_IN_PROGRESS").exists():
        raise ValueError("Asset bundle is still under construction")
    if manifest_file.is_symlink() or index_file.is_symlink():
        raise ValueError("Expected regular manifest and index files")
    raw = manifest_file.read_bytes()
    fingerprint = sha256(raw).hexdigest()
    if expected_manifest is not None and fingerprint != expected_manifest:
        raise ValueError("Unexpected manifest SHA-256")
    manifest = json.loads(raw)
    if manifest["format"] != "momanip_benchmark_asset_subset_v1":
        raise ValueError("Expected the portable benchmark asset subset")
    index = index_file.read_bytes()
    if sha256(index).hexdigest() != manifest["checksums_sha256"]:
        raise ValueError("File index SHA-256 mismatch")
    files = {}
    for line in index.splitlines():
        rec = json.loads(line)
        key, size, digest = rec["path"], rec["size"], rec["sha256"]
        path = Path(key)
        if (not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != key
                or "\\" in key or key in files or key in {"checksums.jsonl", "manifest.json"}):
            raise ValueError(f"Invalid or duplicate file path: {key!r}")
        if type(size) is not int or size < 0 or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid size or SHA-256 for {key}")
        files[key] = size, digest
    if files["config/registry.json"][1] != manifest["registry_sha256"]:
        raise ValueError("Registry SHA-256 mismatch")
    if manifest.get("distribution") == "evaluation_only":
        counts = Counter(key.split("/", 1)[0] for key in files)
        summary = manifest.get("summary")
        expected = {
            "files": len(files),
            "bytes": sum(size for size, _ in files.values()),
            "by_top": dict(counts),
            "shared_files": counts["shared"],
            "shared_bytes": sum(size for key, (size, _) in files.items() if key.startswith("shared/")),
        }
        if not isinstance(summary, dict) or any(summary.get(k) != v for k, v in expected.items()):
            raise ValueError("Asset summary differs from file index")
    found = {p.relative_to(root).as_posix() for p in inventory(root)}
    found -= {"manifest.json", "checksums.jsonl"}
    if found != files.keys():
        raise ValueError(f"Missing files: {sorted(files.keys() - found)[:3]}, "
                         f"unexpected files: {sorted(found - files.keys())[:3]}")

    def check(key):
        size, expected = files[key]
        with (root / key).open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != size or file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Asset contents differ: {key}")
        return size

    with ThreadPoolExecutor(workers) as pool:
        total = sum(pool.map(check, files))
    return {"manifest_sha256": fingerprint, "files": len(files), "bytes": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha256", help="Trusted digest of manifest.json, obtained separately")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    try:
        result = verify(args.bundle, expected_manifest=args.manifest_sha256, workers=args.workers)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
