"""Integrity checks for portable assets, independent of the simulator and actual data."""
from hashlib import sha256
import json

import pytest

from tools.verify_asset_bundle import verify


def build(root, extra=()):
    records = []
    for name in ["config/registry.json", "scenes/room/mesh.stl"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"data")
        records.append(dict(path=name, size=4, sha256=sha256(b"data").hexdigest()))
    for name in extra:
        records.append(dict(records[0], path=name))
    index = "\n".join(map(json.dumps, records)).encode()
    (root / "checksums.jsonl").write_bytes(index)
    manifest = json.dumps(dict(format="momanip_benchmark_asset_subset_v1",
                               checksums_sha256=sha256(index).hexdigest(),
                               registry_sha256=records[0]["sha256"])).encode()
    (root / "manifest.json").write_bytes(manifest)
    return sha256(manifest).hexdigest()


def test_verifier_binds_manifest_index_and_payload(tmp_path):
    digest = build(tmp_path)
    assert verify(tmp_path, expected_manifest=digest) == dict(manifest_sha256=digest, files=2, bytes=8)
    with pytest.raises(ValueError, match="Unexpected manifest"):
        verify(tmp_path, expected_manifest="0" * 64)
    (tmp_path / "scenes/room/mesh.stl").write_bytes(b"edit")
    with pytest.raises(ValueError, match="mesh.stl"):
        verify(tmp_path)
    (tmp_path / "checksums.jsonl").write_text("")
    with pytest.raises(ValueError, match="index"):
        verify(tmp_path)


@pytest.mark.parametrize("name", ["../escape", "/outside", "", "./mesh", "dir//mesh",
                                  "config/registry.json", "manifest.json", "checksums.jsonl"])
def test_invalid_index(tmp_path, name):
    build(tmp_path, [name])
    with pytest.raises(ValueError, match="path"):
        verify(tmp_path)


def test_inventory_rejects_links_and_missing_or_unlisted_files(tmp_path):
    build(tmp_path)
    extra = tmp_path / "other"
    extra.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        verify(tmp_path)
    extra.unlink()
    extra.touch()
    with pytest.raises(ValueError, match="unexpected files"):
        verify(tmp_path)
    extra.unlink()
    (tmp_path / "config/registry.json").unlink()
    with pytest.raises(ValueError, match="Missing files"):
        verify(tmp_path)


@pytest.mark.parametrize("field", ["files", "bytes", "by_top", "shared_files", "shared_bytes", None])
def test_release_summary_includes_configuration(tmp_path, field):
    build(tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_bytes())
    summary = dict(files=2, bytes=8, by_top={"config": 1, "scenes": 1}, shared_files=0, shared_bytes=0)
    manifest.update(distribution="evaluation_only", summary=summary)
    if field:
        summary[field] = -1
    path.write_text(json.dumps(manifest))
    if field:
        with pytest.raises(ValueError, match="summary"):
            verify(tmp_path)
    else:
        assert verify(tmp_path)["files"] == 2
