"""Offline asset checks for the original bundle and relocated subsets."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from long_horizon_vla.benchmark import binding, config, package
from long_horizon_vla.utils import momanip_eval_assets as assets
from long_horizon_vla.utils.momanip_platform_instances import declarations


def _check_instances(meta, platforms):
    rows = declarations([meta])
    for instance in rows:
        name = instance["source_asset_id"]
        config_file = platforms[name]["files"]["asset_config_path"]
        if instance["source_asset_config_sha256"] != config_file["sha256"]:
            raise ValueError(f"Stale instance configuration for {name}")
    return len(rows)


def _cleanup_sources(root, variant, source_bundle, cache, required):
    """Check package-side metadata against the same identity used at materialization."""
    path = package.resolve_in(root, root, variant["package_path"])
    original = Path(variant.get("recorded_asset_root") or source_bundle)
    key = path, original
    if key not in cache:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        for source, digest in manifest["sources"].items():
            relative = Path(source).relative_to(original)
            if ".." in relative.parts or required.setdefault(relative.as_posix(), digest) != digest:
                raise ValueError(f"Invalid or conflicting cleanup source: {source}")
        cache[key] = hashlib.sha256(raw).hexdigest(), manifest
    checksum, manifest = cache[key]
    if variant["manifest_sha256"] != checksum:
        raise ValueError(f"Cleanup manifest changed: {path}")
    for field in ("variant_id", "roots", "removed", "usd", "mjcf", "obstacles", "files", "navmesh", "freemap"):
        if variant.get(field) != manifest.get(field):
            raise ValueError(f"Cleanup identity mismatch for {field}: {path}")


def _check_cleanup_index(bundle, required):
    """Compare digests without reading every mesh. The full verifier checks the bytes."""
    pending = set(required)
    if not pending:
        return
    with (bundle / "checksums.jsonl").open("rb") as index:
        for line in index:
            row = json.loads(line)
            name = row["path"]
            if name in required:
                if name not in pending or row["sha256"] != required[name]:
                    raise ValueError(f"Cleanup source index mismatch: {name}")
                pending.remove(name)
    if pending:
        raise ValueError(f"Missing cleanup source in asset index: {min(pending)}")



def audit(bundle: Path, packages: list[Path], workers: int = 4) -> dict:
    """Verify both certificate bindings and assets used by the restored episode."""
    bundle = bundle.resolve()
    profile = assets.robot_profile(config.ROBOT_PROFILE)
    registry = assets.read_bundle(bundle, profile)
    pools = {name: config.read_json(assets.checked_path(bundle, registry["pools"][name]))
             for name in ("object", "platform")}
    tables = {k: {row["id"]: row for row in registry[k]} for k in ("objects", "platforms")}
    groups = defaultdict(list)
    digests = {}
    extra_objects = {}
    variants, cleanup_sources, source_bundles = {}, {}, {}
    instance_count = 0
    ids = set()

    def require(path, digest):
        if digests.setdefault(path, digest) != digest:
            raise ValueError(f"Conflicting hashes for {path}")

    def read(entry):
        problem = entry.read_problem()
        meta = config.read_json(entry.dataset / "extras/episode_000000/ep_meta.json")
        if (problem["scene"]["registry_key"] != meta["scene"]
                or problem["asset_binding"]["scene_key"] != f"astra/{meta['scene']}"):
            raise ValueError(f"{entry.pid}: problem, binding or episode scene mismatch")
        return entry.root, problem, meta

    def verify(path):
        if config.file_sha256(package.resolve_in(bundle, bundle, path)) != digests[path]:
            raise ValueError(f"Asset hash mismatch for {path}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [entry for root in packages for entry in package.audit_entries(root)]
        if not tasks:
            raise ValueError("No problems found in package manifests")
        for root, problem, meta in pool.map(read, tasks):
            pid = problem["problem_id"]
            if pid in ids:
                raise ValueError(f"Duplicate problem {pid}")
            ids.add(pid)
            split = config.asset_split_name(problem["split"])
            groups[split, meta["scene"]].append(meta)
            declared = problem["asset_binding"]
            if declared.get("binding_version") != binding.BINDING_VERSION or declared.get("external_n3"):
                raise ValueError(f"{pid}: expected a per-file binding without external assets")
            files, scene_split = binding.bound_files(registry, declared)
            if scene_split != declared["scene_split"] or files != declared["files"]:
                raise ValueError(f"{pid}: asset registry differs from certificate")
            for path, digest in files.items():
                require(path, digest)
            objects, platforms, _ = assets._select_pool_assets(
                [meta], pools, object_split=split, platform_split=split)
            instance_count += _check_instances(meta, tables["platforms"])
            variant = meta.get("evaluation_scene_cleanup") or meta["episode_init"].get("scene_cleanup") or {}
            if variant.get("variant_id"):
                if root not in source_bundles:
                    source_bundles[root] = config.read_json(root / "evaluation_package.json")["source_bundle"]
                _cleanup_sources(root, variant, source_bundles[root], variants, cleanup_sources)
            extra = objects - set(declared["objects"])
            if extra:
                extra_objects[pid] = sorted(extra)
            for kind, names in (("objects", objects), ("platforms", platforms)):
                for name in names:
                    if name not in tables[kind]:
                        raise ValueError(f"{pid}: missing {kind} entry {name}")
                    for record in tables[kind][name]["files"].values():
                        require(record["path"], record["sha256"])

        _check_cleanup_index(bundle, cleanup_sources)
        for (split, scene), rows in groups.items():
            assets.validate_compact_episodes(rows, registry, profile=profile, bundle=bundle,
                                             scene=scene, object_split=split, platform_split=split)
        for _ in pool.map(verify, sorted(digests)):
            pass
    return {"problems": len(ids), "distinct_files": len(digests),
            "platform_instances": instance_count, "cleanup_manifests": len(variants),
            "cleanup_sources_in_index": len(cleanup_sources),
            "episode_objects_outside_binding": extra_objects}
