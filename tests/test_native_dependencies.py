"""The public replay entry point must stay independent of live scene creation."""


def test_native_replay_imports():
    from tools.oss_audit import config, walk

    spec = config()
    spec.update(entries=[], dynamic={"long_horizon_vla.benchmark.native_policy": "native"})
    reached, _, imports = walk(spec)
    assert not set(imports).intersection([*spec["forbidden"], "lerobot", "galbot_dataset_utils", "pxr"])
    assert not any("/task/" in path or "/env/" in path or "native_export" in path for path in reached)
    assert "src/long_horizon_vla/runtime/self_collision.py" in reached
    assert "src/long_horizon_vla/benchmark/command_io.py" in reached


def test_standalone_export_contains_only_the_verifier_and_public_dependencies(tmp_path):
    import subprocess
    import sys
    import tomllib
    from pathlib import Path
    from zipfile import ZipFile

    root = Path(__file__).parents[1]
    target = tmp_path / "replay.zip"
    subprocess.run([sys.executable, root / "tools/export_native_replay.py", "--out", target],
                   check=True, cwd=tmp_path)
    prefix = "nav2manip_replay/"
    with ZipFile(target) as z:
        metadata = tomllib.loads(z.read(prefix + "pyproject.toml").decode())
        assert set(d.split("==")[0] for d in metadata["project"]["dependencies"]) == {
            "numpy", "scipy", "h5py", "python-fcl", "mujoco"
        }
        assert prefix + "src/nav2manip_replay/benchmark/native_replay.py" in z.namelist()
        assert prefix + "src/nav2manip_replay/benchmark/native_policy.py" in z.namelist()
        assert set(metadata["project"]["optional-dependencies"]["online"]) == {
            "websockets>=14", "msgpack>=1.0.8"
        }
        scorer = tomllib.loads((root / "pyproject.toml").read_text())
        version = scorer["project"]["version"]
        assert metadata["project"]["version"] == version
        assert z.read(prefix + "src/nav2manip_replay/__init__.py").decode().strip() == f'__version__ = "{version}"'
        for package in (metadata, scorer):
            assert package["project"]["license"] == "Apache-2.0"
            assert package["project"]["license-files"] == ["LICENSE"]
        assert z.read(prefix + "LICENSE") == (root / "LICENSE").read_bytes()
        assert all(p == prefix + "LICENSE" or
                   ("native_export" not in p and p.endswith((".py", ".toml", ".md")))
                   for p in z.namelist())
        for p in z.namelist():
            text = z.read(p)
            assert b"/mnt/" not in text and b"long_horizon_vla" not in text
            if p.endswith(".py"):
                assert b"nav2manip_replay.task." not in text
                assert b"nav2manip_replay.env." not in text


def test_legacy_projection_import():
    from long_horizon_vla.runtime.camera_projection import PROJECTION_KEY, prepare_camera
    from long_horizon_vla.app.render.momanip import camera_projection as old

    assert old.prepare_camera is prepare_camera
    assert old.PROJECTION_KEY == PROJECTION_KEY
