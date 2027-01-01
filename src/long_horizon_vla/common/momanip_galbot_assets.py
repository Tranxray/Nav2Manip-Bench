"""Named Galbot asset/camera profiles used by the Momanip pipeline.

One profile selects the render, physics, planning, collision, camera, gripper,
and chassis-height conventions together.  Deliberate combinations, such as
legacy robot assets with the real-camera-aligned sensor config, therefore have
an explicit name instead of depending on an accidental partial override.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.common.path import ASSETS_ROOT, LHVLA_ROOT


MOMANIP_GALBOT_ASSET_PROFILE_ENV = "MOMANIP_GALBOT_ASSET_PROFILE"
MOMANIP_GALBOT_DEFAULT_ASSET_PROFILE = "official"

# Link pairs the IK self-collision cost ignores on every Galbot profile, besides
# adjacent links and a profile's planning_self_collision_ignore_pairs.
PLANNING_SELF_COLLISION_LINK_IGNORE_PAIRS: tuple[tuple[str, str], ...] = (
    ("omni_chassis_base_link", "leg_link1"),
    ("omni_chassis_base_link", "leg_link2"),
    ("head_base_link", "torso_base_link"),
    ("leg_link1", "leg_link2"),
    ("leg_link1", "leg_link3"),
    ("leg_link1", "torso_base_link"),
    ("leg_link2", "leg_link3"),
    ("leg_link2", "torso_base_link"),
    ("leg_link3", "omni_chassis_base_link"),
    ("leg_link3", "torso_base_link"),
    ("torso_base_link", "leg_link4"),
    ("torso_base_link", "left_arm_link1"),
    ("torso_base_link", "left_arm_link2"),
    ("torso_base_link", "right_arm_link1"),
    ("torso_base_link", "right_arm_link2"),
    ("left_arm_link2", "left_arm_link3"),
    ("left_arm_link2", "left_arm_link4"),
    ("left_arm_link2", "left_arm_link5"),
    ("left_arm_link3", "torso_base_link"),
    ("left_arm_link3", "left_arm_link4"),
    ("left_arm_link3", "left_arm_link5"),
    ("left_arm_link4", "left_arm_link5"),
    ("left_arm_link5", "left_arm_link7"),
    ("left_arm_link6", "left_arm_link5"),
    ("left_arm_link6", "left_arm_link7"),
    ("left_arm_link6", "left_gripper_flange_link"),
    ("left_arm_link6", "left_gripper_base_link"),
    ("left_arm_link7", "left_gripper_flange_link"),
    ("left_arm_link7", "left_gripper_base_link"),
    ("left_arm_end_effector_mount_link", "left_arm_link5"),
    ("left_arm_end_effector_mount_link", "left_arm_link6"),
    ("left_arm_end_effector_mount_link", "left_arm_link7"),
    ("right_arm_link2", "right_arm_link3"),
    ("right_arm_link2", "right_arm_link4"),
    ("right_arm_link2", "right_arm_link5"),
    ("right_arm_link3", "torso_base_link"),
    ("right_arm_link3", "right_arm_link4"),
    ("right_arm_link3", "right_arm_link5"),
    ("right_arm_link4", "right_arm_link5"),
    ("right_arm_link5", "left_arm_link7"),
    ("right_arm_link6", "right_arm_link5"),
    ("right_arm_link6", "right_arm_link7"),
    ("right_arm_link6", "right_gripper_flange_link"),
    ("right_arm_link6", "right_gripper_base_link"),
    ("right_arm_link7", "right_arm_link5"),
    ("right_arm_link7", "right_gripper_flange_link"),
    ("right_arm_link7", "right_gripper_base_link"),
    ("right_arm_end_effector_mount_link", "right_arm_link5"),
    ("right_arm_end_effector_mount_link", "right_arm_link6"),
    ("right_arm_end_effector_mount_link", "right_arm_link7"),
    ("left_gripper_l_inner_knuckle_link", "left_gripper_l_knuckle_link"),
    ("left_gripper_r_inner_knuckle_link", "left_gripper_r_knuckle_link"),
    ("right_gripper_l_inner_knuckle_link", "right_gripper_l_knuckle_link"),
    ("right_gripper_r_inner_knuckle_link", "right_gripper_r_knuckle_link"),
    ("left_gripper_l_knuckle_link", "left_gripper_l_finger_link"),
    ("left_gripper_r_knuckle_link", "left_gripper_r_finger_link"),
    ("left_gripper_tcp_link", "left_gripper_l_inner_knuckle_link"),
    ("left_gripper_tcp_link", "left_gripper_r_inner_knuckle_link"),
    ("left_gripper_tcp_link", "left_gripper_r_knuckle_link"),
    ("left_gripper_tcp_link", "left_gripper_l_knuckle_link"),
    ("left_gripper_tcp_link", "left_gripper_r_finger_link"),
    ("left_gripper_tcp_link", "left_gripper_l_finger_link"),
    ("right_gripper_l_knuckle_link", "right_gripper_l_finger_link"),
    ("right_gripper_r_knuckle_link", "right_gripper_r_finger_link"),
    ("right_gripper_tcp_link", "right_gripper_l_inner_knuckle_link"),
    ("right_gripper_tcp_link", "right_gripper_r_inner_knuckle_link"),
    ("right_gripper_tcp_link", "right_gripper_r_knuckle_link"),
    ("right_gripper_tcp_link", "right_gripper_l_knuckle_link"),
    ("right_gripper_tcp_link", "right_gripper_r_finger_link"),
    ("right_gripper_tcp_link", "right_gripper_l_finger_link"),
)


@dataclass(frozen=True, slots=True)
class MomanipGalbotAssetProfile:
    name: str
    robot_asset_family: str
    asset_directory: str
    usd_filename: str
    mjcf_filename: str
    urdf_filename: str
    sphere_urdf_filename: str
    sensor_config_filename: str | None
    right_gripper_joint: str
    left_gripper_joint: str
    chassis_z: float
    geometry_contact_names: bool = False
    planning_self_collision_ignore_pairs: tuple[tuple[str, str], ...] = ()
    structural_body_aliases: tuple[tuple[str, str, str], ...] = ()

    @property
    def scene_asset_root(self) -> Path:
        from long_horizon_vla.common.asset_bundle import configured_bundle
        bundle = configured_bundle()
        if bundle is not None:
            return bundle.path(Path("robots") / self.asset_directory)
        return Path("long_horizon_local") / self.asset_directory

    @property
    def asset_root(self) -> Path:
        from long_horizon_vla.common.asset_bundle import configured_bundle
        bundle = configured_bundle()
        if bundle is not None:
            return bundle.path(Path("robots") / self.asset_directory)
        return ASSETS_ROOT / self.asset_directory

    @property
    def usd_path(self) -> str:
        return (self.asset_root / self.usd_filename).as_posix()

    @property
    def mjcf_path(self) -> str:
        return (self.asset_root / self.mjcf_filename).as_posix()

    @property
    def urdf_path(self) -> str:
        return (self.asset_root / self.urdf_filename).as_posix()

    @property
    def sphere_urdf_path(self) -> str:
        return (self.asset_root / self.sphere_urdf_filename).as_posix()

    @property
    def sensor_config_path(self) -> Path | None:
        if self.sensor_config_filename is None:
            return None
        return self.asset_root / "cameras" / self.sensor_config_filename

    def require_sensor_config_path(self) -> Path:
        path = self.sensor_config_path
        if path is None:
            raise ValueError(
                f"Robot profile {self.name!r} has no calibrated camera configuration; "
                "camera alignment is pending. Use only camera-free validation."
            )
        if not path.is_file():
            raise FileNotFoundError(f"Robot camera configuration missing from asset bundle: {path}")
        return path

    def scene_path(self, filename: str) -> str:
        return (self.scene_asset_root / filename).as_posix()

    @property
    def scene_usd_path(self) -> str:
        return self.scene_path(self.usd_filename)

    @property
    def scene_mjcf_path(self) -> str:
        return self.scene_path(self.mjcf_filename)

    @property
    def scene_urdf_path(self) -> str:
        return self.scene_path(self.urdf_filename)


MOMANIP_GALBOT_ASSET_PROFILES = {
    "legacy": MomanipGalbotAssetProfile(
        name="legacy",
        robot_asset_family="legacy",
        asset_directory="galbot_one_golf",
        usd_filename="usd/galbot_one_golf.usd",
        mjcf_filename="mjcf/galbot_one_golf.xml",
        urdf_filename="urdf/galbot_one_golf.urdf",
        sphere_urdf_filename="urdf/galbot_one_golf_sphere.urdf",
        sensor_config_filename="golf_sensors.json",
        right_gripper_joint="right_gripper_r_knuckle_joint",
        left_gripper_joint="left_gripper_r_knuckle_joint",
        chassis_z=0.03,
    ),
    "official": MomanipGalbotAssetProfile(
        name="official",
        robot_asset_family="official",
        asset_directory="galbot_one_golf_official_7c06d4ddc9c9",
        usd_filename="usd/galbot_one_golf.usda",
        mjcf_filename="mjcf/galbot_one_golf_planar_base.xml",
        urdf_filename="urdf/galbot_one_golf_fixed_base.urdf",
        sphere_urdf_filename="urdf/galbot_one_golf_fixed_base_sphere.urdf",
        sensor_config_filename="golf_sensors_official_sdk_calibrated.json",
        right_gripper_joint="right_gripper_joint",
        left_gripper_joint="left_gripper_joint",
        # Authored base_link height in the official planar-base MJCF.
        chassis_z=0.034366,
        geometry_contact_names=True,
    ),
    "g1_v230_a25": MomanipGalbotAssetProfile(
        name="g1_v230_a25",
        robot_asset_family="g1_v230_a25",
        asset_directory="galbot_g1-v2_3_0-A-A25_ee-ge101in-ge101in",
        usd_filename="usd/galbot_g1.usda",
        mjcf_filename="mjcf/momanip_planar_no_wheel_contacts.xml",
        urdf_filename="urdf/galbot_g1.urdf",
        sphere_urdf_filename="urdf/galbot_g1_legacy_guided_sphere.urdf",
        # Complete-A25 zero-offset image calibration; residuals in the asset report.
        sensor_config_filename="g1_sensors_real_aligned_20261023_v149_output.json",
        right_gripper_joint="right_gripper_joint",
        left_gripper_joint="left_gripper_joint",
        # Release manifest planar support height; MJCF base_link has zero z.
        chassis_z=0.03763903473949433,
        geometry_contact_names=True,
        # New collision ownership, same welded assemblies as the old model.
        structural_body_aliases=(
            ("omni_chassis_base_link", "base_link", "leg_link2"),
            ("omni_chassis_base_link", "base_link", "leg_link3"),
            ("leg_link5", "torso_base_link", "leg_link3"),
        ),
        # Match the exact checker's adjacent/compound head assembly rules.
        planning_self_collision_ignore_pairs=(
            ("head_link1", "torso_base_link"),
            ("head_link2", "torso_base_link"),
        ),
    ),
    "legacy_aligned_camera": MomanipGalbotAssetProfile(
        name="legacy_aligned_camera",
        robot_asset_family="legacy",
        asset_directory="galbot_one_golf",
        usd_filename="usd/galbot_one_golf.usd",
        mjcf_filename="mjcf/galbot_one_golf.xml",
        urdf_filename="urdf/galbot_one_golf.urdf",
        sphere_urdf_filename="urdf/galbot_one_golf_sphere.urdf",
        sensor_config_filename="golf_sensors_official_sdk_calibrated.json",
        right_gripper_joint="right_gripper_r_knuckle_joint",
        left_gripper_joint="left_gripper_r_knuckle_joint",
        chassis_z=0.03,
    ),
}


# Exact gripper portion of the original v0.5.1 Golf initial joint state.  The
# generated scene configs were later migrated in-place to the official asset,
# which retained only two active gripper joints.  Reconstructing all legacy
# passive joints is required for legacy profiles to reproduce the v0.5.1 reset
# state instead of merely pointing at the same MJCF/USD files.
_LEGACY_INITIAL_GRIPPER_STATE: tuple[tuple[str, float], ...] = (
    ("left_gripper_l_inner_knuckle_joint", 0.785429213),
    ("left_gripper_l_finger_joint", -0.785429213),
    ("left_gripper_r_inner_knuckle_joint", -0.785429224),
    ("left_gripper_r_finger_joint", 0.785429218),
    ("left_gripper_r_knuckle_joint", 0.785429576),
    ("left_gripper_l_knuckle_joint", 0.78542921),
    ("right_gripper_l_inner_knuckle_joint", 0.785428824),
    ("right_gripper_l_finger_joint", -0.785428824),
    ("right_gripper_r_inner_knuckle_joint", -0.785428836),
    ("right_gripper_r_finger_joint", 0.785428829),
    ("right_gripper_r_knuckle_joint", 0.785429189),
    ("right_gripper_l_knuckle_joint", 0.785428821),
)


def get_momanip_galbot_asset_profile(
    name: str | None = None,
) -> MomanipGalbotAssetProfile:
    selected = (
        name
        if name is not None
        else os.getenv(
            MOMANIP_GALBOT_ASSET_PROFILE_ENV,
            MOMANIP_GALBOT_DEFAULT_ASSET_PROFILE,
        )
    )
    normalized = str(selected).strip().lower()
    try:
        return MOMANIP_GALBOT_ASSET_PROFILES[normalized]
    except KeyError as exc:
        choices = ", ".join(sorted(MOMANIP_GALBOT_ASSET_PROFILES))
        raise ValueError(
            f"Invalid {MOMANIP_GALBOT_ASSET_PROFILE_ENV}={selected!r}; "
            f"expected one of: {choices}"
        ) from exc


def _is_gripper_joint(name: str) -> bool:
    return name.startswith("left_gripper_") or name.startswith("right_gripper_")


def _replace_initial_joint_state(
    robot: Any,
    state: Any,
    entries: list[tuple[str, float]],
) -> None:
    """Replace names/positions atomically for validating config models."""

    output_names = [joint_name for joint_name, _ in entries]
    output_positions = np.asarray([value for _, value in entries], dtype=float)
    if hasattr(state, "model_dump"):
        payload = state.model_dump()
        payload["names"] = output_names
        payload["positions"] = output_positions
        robot.initial_joint_state = type(state)(**payload)
        return
    state.names = output_names
    state.positions = output_positions


def apply_momanip_galbot_asset_profile(
    scene_config: Any,
    profile: MomanipGalbotAssetProfile | None = None,
) -> MomanipGalbotAssetProfile:
    """Apply one profile atomically to the Galbot robot in a SceneConfig."""

    selected = profile or get_momanip_galbot_asset_profile()
    robots = [
        robot
        for robot in scene_config.robots
        if getattr(robot, "name", None) == "galbot_one_golf"
    ]
    if len(robots) != 1:
        raise ValueError(
            "Expected exactly one galbot_one_golf robot in Momanip scene, "
            f"got {len(robots)}"
        )
    robot = robots[0]
    robot.usd_path = selected.scene_usd_path
    robot.mjcf_path = selected.scene_mjcf_path
    robot.urdf_path = selected.scene_urdf_path

    state = getattr(robot, "initial_joint_state", None)
    if state is None:
        raise ValueError("Momanip Galbot initial_joint_state is missing")
    names = list(state.names)
    positions = np.asarray(state.positions, dtype=float).reshape(-1).tolist()
    if len(names) != len(positions):
        raise ValueError(
            "Momanip Galbot initial_joint_state names/positions length mismatch: "
            f"{len(names)} != {len(positions)}"
        )
    values = dict(zip(names, positions, strict=True))
    if selected.robot_asset_family == "legacy":
        legacy_names = {name for name, _ in _LEGACY_INITIAL_GRIPPER_STATE}
        present_gripper_names = {
            name for name in names if _is_gripper_joint(name)
        }
        if present_gripper_names == legacy_names:
            # A genuine v0.5.1 scene is already exact. Preserve both its order
            # and values so applying the profile is a strict no-op.
            return selected

        kept = [
            (joint_name, value)
            for joint_name, value in zip(names, positions, strict=True)
            if not _is_gripper_joint(joint_name)
        ]
        kept.extend(_LEGACY_INITIAL_GRIPPER_STATE)
        _replace_initial_joint_state(robot, state, kept)
        return selected

    aliases = {
        "right": ("right_gripper_joint", "right_gripper_r_knuckle_joint"),
        "left": ("left_gripper_joint", "left_gripper_r_knuckle_joint"),
    }
    kept = [
        (joint_name, value)
        for joint_name, value in zip(names, positions, strict=True)
        if not _is_gripper_joint(joint_name)
    ]
    for side, output_name in (
        ("left", selected.left_gripper_joint),
        ("right", selected.right_gripper_joint),
    ):
        source_name = next(
            (candidate for candidate in aliases[side] if candidate in values),
            None,
        )
        if source_name is None:
            raise ValueError(
                f"Cannot derive {output_name!r}; no active {side} gripper "
                "joint is present in initial_joint_state"
            )
        kept.append((output_name, values[source_name]))
    if selected.robot_asset_family == "g1_v230_a25":
        # GE101IN retains passive fingers. Initialize them from the release's
        # URDF mimic equations rather than waiting for equality impulses.
        from xml.etree import ElementTree as ET
        joints = ET.parse(selected.urdf_path).getroot().findall("joint")
        resolved = dict(kept)
        pending = {j.get("name"): j.find("mimic") for j in joints
                   if j.find("mimic") is not None}
        while pending:
            progressed = False
            for name, mimic in list(pending.items()):
                master = mimic.get("joint")
                if master not in resolved:
                    continue
                value = resolved[master] * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))
                resolved[name] = value
                kept.append((name, value))
                del pending[name]
                progressed = True
            if not progressed:
                raise ValueError(f"Unresolved G1 mimic joints: {sorted(pending)}")
    _replace_initial_joint_state(robot, state, kept)
    return selected


__all__ = [
    "MOMANIP_GALBOT_ASSET_PROFILE_ENV",
    "MOMANIP_GALBOT_ASSET_PROFILES",
    "MomanipGalbotAssetProfile",
    "apply_momanip_galbot_asset_profile",
    "get_momanip_galbot_asset_profile",
]
