"""Build the standalone trajectory verifier source archive from reviewed files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from oss_audit import REPO, config, walk

PACKAGE = "nav2manip_replay"
ROOT = "src/long_horizon_vla/"
MODULES = {
    "agent": "__init__ policy/__init__ policy/msgpack_numpy policy/websocket_policy",
    "benchmark": ("__init__ native_policy native_control native_format native_replay capture command_io config "
                  "initial_snapshot records replay_command runtime state_io violations"),
    "common": "mujoco_kinematics",
    "runtime": ("__init__ commands clearance contact_params cylinder self_collision pick_geometry "
                "pick_success pick_support target_stability drive gripper policy_state policy_client policy_action "
                "camera_projection policy_camera"),
    "utils": "physics_snapshot_schema momanip_eef_rest",
}
TESTS = ("test_gripper_geometry", "test_native_control", "test_native_replay", "test_records",
         "test_pick_geometry", "test_pick_support", "test_pick_success",
         "test_policy_state", "test_policy_action", "test_policy_client", "test_policy_camera",
         "test_native_policy")


with (REPO / "pyproject.toml").open("rb") as stream:
    PROJECT = tomllib.load(stream)
VERSION = PROJECT["project"]["version"]


def sources():
    spec = config()
    spec.update(entries=[], dynamic={"long_horizon_vla.benchmark.native_policy": "standalone"})
    paths, _, deps = walk(spec)
    selected = {f"{ROOT}{folder}/{name}.py"
                for folder, names in MODULES.items() for name in names.split()}
    selected.add(ROOT + "__init__.py")
    forbidden = set(deps).intersection(spec["forbidden"])
    if forbidden or selected != set(paths):
        raise ValueError(f"Review import changes before export: {sorted(forbidden | (selected ^ set(paths)))}")
    selected.update(f"tests/{name}.py" for name in TESTS)
    files = {path: (REPO / path).read_text(encoding="utf-8") for path in selected}
    files[ROOT + "common/__init__.py"] = ""
    files[ROOT + "utils/__init__.py"] = ""
    files[ROOT + "__init__.py"] = f'__version__ = "{VERSION}"\n'
    files[ROOT + "benchmark/__init__.py"] = '"""Verify recorded physical trajectories."""\n'
    files["LICENSE"] = (REPO / "LICENSE").read_text(encoding="utf-8")
    files["README.md"] = (REPO / "NATIVE_REPLAY.md").read_text(encoding="utf-8")
    dependencies = PROJECT["dependency-groups"]["native"]
    files["pyproject.toml"] = f'''[build-system]
requires = ["setuptools>=77.0.3", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "nav2manip-replay"
version = "{VERSION}"
description = "Replay Nav2Manip-Bench trajectories and test G1 policies in MuJoCo"
readme = "README.md"
license = "Apache-2.0"
license-files = ["LICENSE"]
requires-python = ">=3.11,<3.13"
dependencies = {json.dumps(dependencies)}

[project.optional-dependencies]
online = ["websockets>=14", "msgpack>=1.0.8"]

[project.scripts]
nav2manip-policy = "nav2manip_replay.benchmark.native_policy:main"
nav2manip-replay = "nav2manip_replay.benchmark.native_replay:main"

[tool.setuptools.packages.find]
where = ["src"]
'''
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New source ZIP file")
    args = parser.parse_args()
    files = sources()
    with ZipFile(args.out, "x") as archive:
        for name, text in sorted(files.items()):
            path = name.replace("long_horizon_vla", PACKAGE)
            member = ZipInfo(f"{PACKAGE}/{path}")
            member.external_attr = 0o100644 << 16
            archive.writestr(member, text.replace("long_horizon_vla", PACKAGE), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    main()
