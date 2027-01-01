"""Load fixed asset pools without depending on the machine's storage location."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def read_pool(path: Path, expected_sha256: str) -> dict:
    raw = path.read_bytes()
    if not expected_sha256 or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Asset pool hash mismatch: {path}")
    pool = json.loads(raw)
    kind = "platforms" if "platforms" in pool else "objects"
    rows = pool[kind]
    if len(rows) != pool["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid asset count or duplicate IDs: {path}")
    for split in ("train", "eval"):
        if sum(r["split"] == split for r in rows) != pool[f"{split}_count"]:
            raise ValueError(f"Invalid split counts: {path}")
    if kind == "platforms":
        families = [{r["family"] for r in rows if r["split"] == s}
                    for s in ("train", "eval")]
        if families[0] & families[1]:
            raise ValueError("Platform families cross train/eval")
    return pool


def load_platform_specs(descriptor: dict, *, project_root: Path, storage_root: Path):
    from long_horizon_vla.task.momanip.scene_config import MomanipPlatformSpec

    pool = read_pool(project_root / descriptor["path"], descriptor["sha256"])
    split = descriptor["split"]
    if split not in ("train", "eval"):
        raise ValueError(f"Invalid platform split: {split}")
    from long_horizon_vla.common.asset_bundle import configured_bundle
    bundle = configured_bundle()
    # The original pool digest is bound by every certificate. A compact
    # subset may explicitly omit payloads that no episode selects.
    omitted = set(bundle.registry.get("omitted_platform_ids", ())) if bundle else set()
    if omitted:
        registered = {item["id"] for item in bundle.registry["platforms"]}
        if omitted & registered or not omitted <= {item["id"] for item in pool["platforms"]}:
            raise ValueError("Inconsistent omitted platform IDs")
    specs = []
    for row in pool["platforms"]:
        if row["split"] != split or row["id"] in omitted:
            continue
        values = dict(row["spec"])
        if bundle is not None:
            root = bundle.path(Path("platforms") / row["id"])
            values.update(source=str(root), asset_root=str(root))
            for key in ("asset_config_path", "usd_path", "mjcf_path"):
                values[key] = str(bundle.file("platforms", row["id"], key))
            thumbnail = root / "thumbnail.png"
            values["thumbnail_path"] = str(thumbnail) if thumbnail.is_file() else None
        else:
            for key in ("source", "asset_root", "asset_config_path", "usd_path", "mjcf_path", "thumbnail_path"):
                if not values.get(key):
                    continue
                relative = Path(values[key])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Pool paths must be relative to storage: {relative}")
                values[key] = str(storage_root / relative)
        for key in ("asset_config_path", "usd_path", "mjcf_path"):
            if not Path(values[key]).is_file():
                raise FileNotFoundError(values[key])
        specs.append(MomanipPlatformSpec(**values))
    return specs
