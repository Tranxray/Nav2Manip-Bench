"""Test the documented download and extraction workflows with tiny local archives."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest


@pytest.fixture
def setup_archives(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "tools/prepare_data.sh"
    script.parent.mkdir()
    shutil.copyfile(root / "tools/prepare_data.sh", script)
    pins = tmp_path / "config/release/data.sha256"
    pins.parent.mkdir(parents=True)
    archives = tmp_path / "downloads"
    lines = []
    example = tmp_path / "sample"
    example.write_text("example")
    for line in (root / "config/release/data.sha256").read_text().splitlines():
        name = line.split()[1]
        file = archives / name
        file.parent.mkdir(exist_ok=True, parents=True)
        with tarfile.open(file, "w") as archive:
            archive.add(example, arcname=name + ".sample")
        lines.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {name}\n")
    pins.write_text("".join(lines))
    return script, archives, tmp_path / "data"


@pytest.mark.parametrize("tasks_only", [True, False])
def test_download_inventory(setup_archives, tasks_only, tmp_path):
    script, archives, dest = setup_archives
    mock = tmp_path / "uv"
    mock.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LOG"\n')
    mock.chmod(0o700)
    log = tmp_path / "args"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", LOG=str(log))
    options = ["--tasks-only"] if tasks_only else []
    command = ["bash", script, *options, "--repo", "owner/name", archives, dest]
    subprocess.run(command, env=env, check=True)
    args = log.read_text().splitlines()
    files = args[args.index("owner/name") + 1:args.index("--repo-type")]
    expected = {p.relative_to(archives).as_posix() for p in archives.glob("*/*.tar")
                if not tasks_only or p.parent.name == "tasks"}
    assert len(expected) == (2 if tasks_only else 10)
    assert set(files) == expected | {
        "README.md", "LICENSE", "DATA_NOTICES.md", "release.json", "materials.tsv",
        ".gitattributes", "SHA256SUMS", "tasks/SHA256SUMS", "assets/SHA256SUMS",
    }
    assert {p.relative_to(dest).as_posix() for p in dest.glob("*/*")} == {
        name + ".sample" for name in expected
    }
    # The destination must remain untouched on a second invocation.
    sentinel = dest / "keep"
    sentinel.write_text("original")
    assert subprocess.run(command, env=env).returncode != 0
    assert sentinel.read_text() == "original"


def test_reject_corrupt_archive_before_extraction(setup_archives):
    script, archives, dest = setup_archives
    next(archives.glob("assets/*.tar")).write_bytes(b"invalid")
    assert subprocess.run(["bash", script, archives, dest]).returncode != 0
    assert not dest.exists()


def test_revision_applies_to_archives_and_metadata(setup_archives, tmp_path):
    script, archives, dest = setup_archives
    mock = tmp_path / "uv"
    mock.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LOG"\n')
    mock.chmod(0o700)
    log = tmp_path / "args"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", LOG=str(log))
    subprocess.run(["bash", script, "--repo", "owner/name", "--revision", "a" * 40,
                    "--tasks-only", archives, dest], env=env, check=True)
    args = log.read_text().splitlines()
    assert args[args.index("--revision") + 1] == "a" * 40
    assert "release.json" in args and "tasks/SHA256SUMS" in args


@pytest.mark.parametrize("options", [["--revision", "main"], ["--repo", "x/y", "--revision", "--help"]])
def test_invalid_revision_does_not_extract(setup_archives, options):
    script, archives, dest = setup_archives
    assert subprocess.run(["bash", script, *options, archives, dest]).returncode == 2
    assert not dest.exists()
