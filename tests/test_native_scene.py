from types import SimpleNamespace

import pytest

from long_horizon_vla.benchmark.native_scene import clear_source_paths


def model(paths):
    return SimpleNamespace(paths=paths, npaths=len(paths))


def test_remove_only_the_model_path_table(tmp_path):
    paths = b"/mnt/asset.usd\0/home/name/test.obj\0"
    file = tmp_path / "model.mjb"
    file.write_bytes(b"header" + paths + b"mesh")
    clear_source_paths(model(paths), file)
    assert file.read_bytes() == b"header" + bytes(len(paths)) + b"mesh"


@pytest.mark.parametrize("blob", [b"absent", b"file\0file\0"])
def test_ambiguous_or_missing_path_tables_fail_closed(tmp_path, blob):
    file = tmp_path / "model.mjb"
    file.write_bytes(blob)
    with pytest.raises(ValueError, match="unique"):
        clear_source_paths(model(b"file\0"), file)
    assert file.read_bytes() == blob


def test_other_local_filenames_block_export(tmp_path):
    file = tmp_path / "model.mjb"
    file.write_bytes(b"/mnt/private\0file\0")
    with pytest.raises(ValueError, match="local path"):
        clear_source_paths(model(b"file\0"), file)
