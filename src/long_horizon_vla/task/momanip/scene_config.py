from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET
from uuid import NAMESPACE_URL, UUID, uuid5

from long_horizon_vla.common.momanip_galbot_assets import (
    get_momanip_galbot_asset_profile,
)
from long_horizon_vla.common.path import ASSETS_ROOT, STORAGE_ROOT
from long_horizon_vla.common.asset_bundle import configured_bundle
from long_horizon_vla.utils.momanip_n3_assets import INERTIA_CORRECTION as N3_INERTIA_CORRECTION
from long_horizon_vla.task.common.furniture_surface_sampler import FurnitureSurface
from long_horizon_vla.utils.momanip_instruction_taxonomy import reviewed_instruction_classes

MOMANIP_VLNVERSE_SCENE_ASSET_ROOT = (
    STORAGE_ROOT / "Assets_Scene_VLNVerse" / "kujiale_0003" / "simready_asset"
)
MOMANIP_GENERATED_SCENE_ROOT = (
    STORAGE_ROOT / "momanip_scene_assets" / "kujiale_0003_full"
)
MOMANIP_SCENE_CONFIG_PATH = MOMANIP_GENERATED_SCENE_ROOT / "scene_config.json"
MOMANIP_NAVMESH_OBJ_PATH = MOMANIP_GENERATED_SCENE_ROOT / "navmesh.obj"
MOMANIP_SCENE_OBSTACLE_AABBS_PATH = (
    MOMANIP_GENERATED_SCENE_ROOT / "scene_obstacle_aabbs.json"
)
MOMANIP_SENSOR_CONFIG_PATH = (
    get_momanip_galbot_asset_profile().sensor_config_path
)
MOMANIP_FOCUS_OBJECT_NAME = "MomanipSceneVLNVerse"
MOMANIP_PICK_AND_PLACE_ASSETS_ROOT = STORAGE_ROOT / "Assets_PickandPlace"
# Published collision directories may be symlinks into a shared, read-only
# asset bundle. Runtime transforms must have a separate project-local cache.
MOMANIP_DERIVED_COLLISION_ROOT = STORAGE_ROOT / "momanip_runtime_collision_cache"
MOMANIP_PICK_AND_PLACE_PRIMITIVE_MJCF_ROOT = (
    MOMANIP_DERIVED_COLLISION_ROOT / "primitive"
)
MOMANIP_PICK_AND_PLACE_FILTERED_MJCF_ROOT = (
    MOMANIP_DERIVED_COLLISION_ROOT / "filtered"
)
MOMANIP_AIR_CON_REMOTE_PRIM_PATH = "/World/Air_conditioner_remote_control"
MOMANIP_REMOTE_CONTROL_PRIM_PATH = "/World/Remote_control"
MOMANIP_PLATFORM_ASSET_PATHS = (
    "Assets_Table/Basic_Model_Phase1_BianZhuo",
    "Assets_Table/Basic_Model_Phase1_KuaiDiXiang14",
    "Assets_Table/Basic_Model_Phase1_ShaFa_5",
    "Assets_Table/Basic_Model_Phase1_chuangtougui_13",
    "Assets_Table/QiXiDi_KeTing_KeTing_ShaFa_01_12",
    "Assets_Table/QiXiDi_KeTing_KeTing_YiZi_01_10",
    "Assets_Table/QiXiDi_KeTing_KeTing_YiZi_01_11",
    "Assets_Table/QiXiDi_KeTing_KeTing_YiZi_01_8",
    "Assets_Table/QiXiDi_KeTing_KeTing_YiZi_01_9",
    "Assets_Table/QiXiDi_KeTing_KeTing_YiZi_02_11",
    "Assets_Table/QiXiDi_KeTing_KeTing_YuanDian_01_2",
    "Assets_Table/QiXiDi_KeTing_KeTing_YuanDian_01_4",
    "Assets_Table/QiXiDi_KeTing_KeTing_YuanDian_01_5",
    "Assets_Table/QiXiDi_KeTing_KeTing_ZhuoZi_01_1",
    "Assets_Table/QiXiDi_KeTing_KeTing_ZhuoZi_01_25",
    "Assets_Table/QiXiDi_KeTing_KeTing_ZhuoZi_01_3",
    "Assets_Table/QiXiDi_WoShi_13_WoShi_ChuangTouGui_01",
    "Assets_Table/QiXiDi_WoShi_1_WoShi_ZhuoZi_01",
    "Assets_Table/QiXiDi_WoShi_2_WoShi_YiZi_01",
    "Assets_Table/QiXiDi_WoShi_4_WoShi_ChuangTouGui_01",
    "Assets_Table/modify_KeTing_ZhuoZi_01_1",
    "Assets_Table/modify_KeTing_ZhuoZi_01_3",
)


@dataclass(frozen=True)
class MomanipInstructionClass:
    """One stable, visually coarse noun class used by clutter instructions."""

    class_id: str
    name_en: str
    name_zh: str
    confusion_group: str


_MOMANIP_INSTRUCTION_CLASSES = {
    "bottle": MomanipInstructionClass("bottle", "bottle", "瓶子", "bottle"),
    "can": MomanipInstructionClass("can", "can", "罐子", "can"),
    "cup": MomanipInstructionClass("cup", "cup", "杯子", "cup"),
    "jar": MomanipInstructionClass("jar", "jar", "罐装瓶", "jar"),
    "tube": MomanipInstructionClass("tube", "tube", "软管", "tube"),
    "pouch": MomanipInstructionClass("pouch", "pouch", "软袋", "pouch"),
    "soap_bar": MomanipInstructionClass(
        "soap_bar", "soap bar", "块状肥皂", "soap_bar"
    ),
    "box": MomanipInstructionClass("box", "box", "盒子", "box"),
    "remote_control": MomanipInstructionClass(
        "remote_control", "remote control", "遥控器", "remote_control"
    ),
    "object": MomanipInstructionClass("object", "object", "物体", "unclassified"),
}


def _instruction_label_contains(text: str, *tokens: str) -> bool:
    return any(re.search(rf"\b{re.escape(token)}\b", text) for token in tokens)


def classify_momanip_instruction_class(
    labels: tuple[str, ...] | list[str],
) -> MomanipInstructionClass:
    """Map catalog labels to a small set of visually distinguishable classes.

    The ordering is intentional. For example, ``potato chips tube`` is a rigid
    canister, while ``face wash tube`` is a squeezable tube. Broad metadata such
    as ``packaging`` is only used as a final box fallback.
    """

    text = " | ".join(
        " ".join(re.sub(r"[_\-]+", " ", str(value).lower()).split())
        for value in labels
        if str(value).strip()
    )
    if _instruction_label_contains(text, "remote control"):
        return _MOMANIP_INSTRUCTION_CLASSES["remote_control"]
    if _instruction_label_contains(
        text,
        "pouch",
        "bag",
        "wrapper",
        "sachet",
        "packet",
        "diaper",
        "nappy",
    ):
        return _MOMANIP_INSTRUCTION_CLASSES["pouch"]
    if _instruction_label_contains(text, "cup", "bowl", "tub"):
        return _MOMANIP_INSTRUCTION_CLASSES["cup"]
    if _instruction_label_contains(text, "jar"):
        return _MOMANIP_INSTRUCTION_CLASSES["jar"]
    if (
        "potato chips tube" in text
        or "potato crisp tube" in text
        or _instruction_label_contains(text, "pringles", "can", "tin")
    ):
        return _MOMANIP_INSTRUCTION_CLASSES["can"]
    if _instruction_label_contains(
        text,
        "bottle",
        "flask",
        "thermos",
        "tumbler",
        "vial",
        "spray",
        "sprayer",
        "dispenser",
        "deodorant",
        "antiperspirant",
    ) or "roll on" in text:
        return _MOMANIP_INSTRUCTION_CLASSES["bottle"]
    if any(
        phrase in text
        for phrase in (
            "soap bar",
            "bar of soap",
            "detergent bar",
            "underwear soap",
            "laundry soap",
        )
    ):
        return _MOMANIP_INSTRUCTION_CLASSES["soap_bar"]
    if _instruction_label_contains(text, "tube"):
        return _MOMANIP_INSTRUCTION_CLASSES["tube"]
    if _instruction_label_contains(
        text,
        "box",
        "carton",
        "packaging",
        "package",
        "container",
        "case",
        "deck",
        "cards",
        "product",
        "toiletry",
        "beverage",
        "drink",
        "food",
        "snack",
        "soap",
        "tape",
        "media",
        "retail",
        "grocery",
        "cleaning",
        "candy",
        "chocolate",
        "coffee",
        "tea",
    ):
        return _MOMANIP_INSTRUCTION_CLASSES["box"]
    return _MOMANIP_INSTRUCTION_CLASSES["object"]


@dataclass(frozen=True)
class MomanipObjectSpec:
    """Language and asset metadata for one graspable rigid object."""

    object_id: str
    prim_path: str
    category: str
    name: str
    color: str
    category_zh: str | None = None
    name_zh: str | None = None
    color_zh: str | None = None
    shape_description: str = ""
    language_names: tuple[str, ...] = field(default_factory=tuple)
    language_names_zh: tuple[str, ...] = field(default_factory=tuple)
    allow_flip: bool = True
    source: str = "scene"
    asset_uuid: str | None = None
    asset_config_path: str | None = None
    asset_root: str | None = None
    usd_path: str | None = None
    mjcf_path: str | None = None
    thumbnail_path: str | None = None
    dimensions: tuple[float, float, float] | None = None
    geometry_center: tuple[float, float, float] | None = None
    semantic_categories: tuple[str, ...] = field(default_factory=tuple)
    instruction_class: str | None = None
    instruction_class_zh: str | None = None
    visual_confusion_group: str | None = None

    @property
    def object_name(self) -> str:
        return self.language_names[0] if self.language_names else self.name

    @property
    def object_name_zh(self) -> str:
        if self.language_names_zh:
            return self.language_names_zh[0]
        return self.name_zh or self.category_zh or self.name

    @property
    def instruction_taxonomy(self) -> MomanipInstructionClass:
        if self.instruction_class:
            class_id = str(self.instruction_class)
            default = _MOMANIP_INSTRUCTION_CLASSES.get(class_id)
            if default is not None:
                return MomanipInstructionClass(
                    class_id=class_id,
                    name_en=default.name_en,
                    name_zh=str(self.instruction_class_zh or default.name_zh),
                    confusion_group=str(
                        self.visual_confusion_group or default.confusion_group
                    ),
                )
            return MomanipInstructionClass(
                class_id=class_id,
                name_en=class_id.replace("_", " "),
                name_zh=str(self.instruction_class_zh or class_id),
                confusion_group=str(self.visual_confusion_group or class_id),
            )
        return classify_momanip_instruction_class(
            [
                *self.language_names,
                self.category,
                *self.semantic_categories,
                self.shape_description,
                self.name,
            ]
        )


@dataclass(frozen=True)
class MomanipPlatformSpec:
    """Scene/platform metadata for one selectable placement surface."""

    platform_id: str
    prim_path: str
    name: str
    source: str
    scene_existing: bool = False
    scene_uuid: str | None = None
    asset_uuid: str | None = None
    asset_config_path: str | None = None
    asset_root: str | None = None
    usd_path: str | None = None
    mjcf_path: str | None = None
    thumbnail_path: str | None = None
    dimensions: tuple[float, float, float] | None = None
    geometry_center: tuple[float, float, float] | None = None
    semantic_categories: tuple[str, ...] = field(default_factory=tuple)
    surface_z: float | None = None
    object_spawn_surface_z: float | None = None
    seat_only: bool = False
    seat_z_tol: float = 0.12
    front_band_ratio: float = 0.6
    front_ref_prim_path: str | None = None
    margin: float | None = 0.1
    seat_y_range: tuple[float, float] | None = None
    edge_band_width: float | None = None
    surface_local_center_xy: tuple[float, float] | None = None
    surface_local_half_extents_xy: tuple[float, float] | None = None
    surface_local_z: float | None = None

    def to_surface(self) -> FurnitureSurface:
        return FurnitureSurface(
            prim_path=self.prim_path,
            name=self.name,
            surface_z=self.surface_z,
            surface_local_z=self.surface_local_z,
            seat_only=self.seat_only,
            seat_z_tol=self.seat_z_tol,
            front_band_ratio=self.front_band_ratio,
            front_ref_prim_path=self.front_ref_prim_path,
            margin=self.margin,
            seat_y_range=self.seat_y_range,
            edge_band_width=self.edge_band_width,
            dimensions=self.dimensions,
            geometry_center=self.geometry_center,
            surface_local_center_xy=self.surface_local_center_xy,
            surface_local_half_extents_xy=self.surface_local_half_extents_xy,
        )


@dataclass(frozen=True)
class PickAndPlaceAssetValidationReport:
    """Completeness report for storage/Assets_PickandPlace object assets."""

    assets_root: str
    asset_dir_count: int
    config_count: int
    spec_count: int
    missing_config: tuple[str, ...] = field(default_factory=tuple)
    invalid_config: tuple[str, ...] = field(default_factory=tuple)
    missing_usd: tuple[str, ...] = field(default_factory=tuple)
    missing_mjcf: tuple[str, ...] = field(default_factory=tuple)
    missing_dimensions: tuple[str, ...] = field(default_factory=tuple)
    missing_geometry_center: tuple[str, ...] = field(default_factory=tuple)
    duplicate_object_ids: tuple[str, ...] = field(default_factory=tuple)
    duplicate_prim_paths: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not (
            self.missing_config
            or self.invalid_config
            or self.missing_usd
            or self.missing_mjcf
            or self.missing_dimensions
            or self.missing_geometry_center
            or self.duplicate_object_ids
            or self.duplicate_prim_paths
        )


def _safe_identifier(raw: str, *, max_len: int = 80) -> str:
    value = re.sub(r"[^0-9A-Za-z_]+", "_", raw).strip("_")
    if not value:
        value = "object"
    if value[0].isdigit():
        value = f"obj_{value}"
    if len(value) > max_len:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        value = f"{value[: max_len - 9]}_{digest}"
    return value


def _humanize_identifier(value: str) -> str:
    return value.replace("_", " ").strip()


def _tuple3(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, list | tuple) or len(value) != 3:
        return None
    return (float(value[0]), float(value[1]), float(value[2]))


def _uuid_for_prim_path(prim_path: str) -> str:
    return str(uuid5(NAMESPACE_URL, prim_path)).replace("-", "_")


def _read_asset_metadata(asset_dir: Path) -> dict[str, object] | None:
    config_path = asset_dir / "simready_asset" / "config.json"
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    asset_root = config_path.parent
    basic = data.get("basic_info") or {}
    model = data.get("model") or {}
    geometry = data.get("geometry") or {}
    semantic = data.get("semantic") or {}
    usd_rel = model.get("usd_path")
    mjcf_rel = model.get("mjcf_path")
    thumbnail_rel = basic.get("thumbnail")
    return {
        "config_path": config_path,
        "asset_root": asset_root,
        "name": str(basic.get("name") or asset_dir.name),
        "asset_uuid": basic.get("uuid"),
        "usd_path": (asset_root / usd_rel).as_posix() if usd_rel else None,
        "mjcf_path": (asset_root / mjcf_rel).as_posix() if mjcf_rel else None,
        "thumbnail_path": (
            (asset_root / thumbnail_rel).as_posix() if thumbnail_rel else None
        ),
        "dimensions": _tuple3(geometry.get("dimensions")),
        "geometry_center": _tuple3(geometry.get("geometry_center")),
        "semantic_categories": tuple(
            str(item) for item in semantic.get("categories") or ()
        ),
    }


def _pickandplace_collision_mode() -> str:
    if os.environ.get("MOMANIP_PICKANDPLACE_USE_ORIGINAL_MJCF", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return "original"
    mode = os.environ.get("MOMANIP_PICKANDPLACE_COLLISION_MODE", "filtered")
    mode = mode.strip().lower()
    if mode not in {"filtered", "original", "box"}:
        raise ValueError(
            "MOMANIP_PICKANDPLACE_COLLISION_MODE must be one of "
            f"filtered/original/box, got {mode!r}"
        )
    return mode


def _body_has_tiny_collision_inertia(body: ET.Element) -> bool:
    inertial = body.find("inertial")
    if inertial is None:
        return False
    try:
        mass = float(inertial.get("mass", "nan"))
        diag = [float(value) for value in inertial.get("diaginertia", "").split()]
    except ValueError:
        return False
    tiny_threshold = 1e-8
    return mass < tiny_threshold or len(diag) != 3 or any(
        value < tiny_threshold for value in diag
    )


def _resolve_mjcf_resource_path(
    *,
    source_path: Path,
    resource_file: str,
    resource_dir: str | None,
) -> Path:
    path = Path(resource_file)
    if path.is_absolute():
        return path
    base = source_path.parent
    if resource_dir:
        base = base / resource_dir
    return (base / path).resolve()


def _filtered_pickandplace_mjcf_path(
    *,
    object_id: str,
    original_mjcf_path: str,
    source_text: str,
) -> str | None:
    """Generate a non-destructive MJCF retaining only reliable contact meshes."""

    source_path = Path(original_mjcf_path).resolve()
    try:
        root = ET.fromstring(source_text)
    except ET.ParseError:
        return None
    # Includes can hide bodies/assets from this local XML transform. Keep the
    # conservative box fallback for such files instead of producing a partial
    # model. Current PickAndPlace tiny-inertia assets do not use includes.
    if root.find(".//include") is not None:
        return None

    removed_contact_geom_count = 0
    tiny_bodies: list[ET.Element] = []
    for body in root.findall(".//body"):
        if not _body_has_tiny_collision_inertia(body):
            continue
        tiny_bodies.append(body)
        for geom in list(body.findall("geom")):
            if not _geom_participates_in_contact(geom):
                continue
            body.remove(geom)
            removed_contact_geom_count += 1
    if removed_contact_geom_count <= 0:
        return None

    retained_geoms = [
        geom
        for geom in root.findall(".//worldbody//geom")
        if _geom_participates_in_contact(geom)
    ]
    if not retained_geoms:
        return None

    # Remove now-empty decorative bodies as well. This changes only the derived
    # MJCF and prevents MuJoCo from clamping their placeholder 1e-12 inertias.
    parent_by_child = {
        child: parent for parent in root.iter() for child in list(parent)
    }
    for body in reversed(tiny_bodies):
        if any(child.tag != "inertial" for child in list(body)):
            continue
        parent = parent_by_child.get(body)
        if parent is not None:
            parent.remove(body)

    referenced_meshes = {
        str(geom.get("mesh")) for geom in root.findall(".//geom") if geom.get("mesh")
    }
    asset = root.find("asset")
    if asset is not None:
        for mesh in list(asset.findall("mesh")):
            if mesh.get("name") not in referenced_meshes:
                asset.remove(mesh)

    out_dir = MOMANIP_PICK_AND_PLACE_FILTERED_MJCF_ROOT.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_object_id = _safe_identifier(object_id, max_len=120)
    out_path = out_dir / f"{safe_object_id}.xml"

    compiler = root.find("compiler")
    asset_dir = compiler.get("assetdir") if compiler is not None else None
    mesh_dir = compiler.get("meshdir") if compiler is not None else None
    texture_dir = compiler.get("texturedir") if compiler is not None else None
    if compiler is not None:
        for attribute in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(attribute, None)
    for element_name, directory in (
        ("mesh", mesh_dir or asset_dir),
        ("texture", texture_dir or asset_dir),
        ("hfield", asset_dir),
    ):
        for element in root.findall(f".//asset/{element_name}"):
            resource_file = element.get("file")
            if not resource_file:
                continue
            resolved = _resolve_mjcf_resource_path(
                source_path=source_path,
                resource_file=resource_file,
                resource_dir=directory,
            )
            element.set("file", os.path.relpath(resolved, out_dir.resolve()).replace(os.sep, "/"))

    try:
        source_label = source_path.relative_to(STORAGE_ROOT).as_posix()
    except ValueError:
        source_label = source_path.name
    root.insert(
        0,
        ET.Comment(
            " generated non-destructively from "
            f"{source_label}; removed "
            f"{removed_contact_geom_count} tiny-inertia "
            "contact geoms "
        ),
    )
    ET.indent(root, space="  ")
    xml = "<?xml version='1.0' encoding='utf-8'?>\n" + ET.tostring(
        root,
        encoding="unicode",
    )
    try:
        if not out_path.exists() or out_path.read_text(encoding="utf-8") != xml:
            # Workers may discover the same asset concurrently. Replace the
            # complete file atomically so another worker never reads partial XML.
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=out_dir,
                    prefix=f".{safe_object_id}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write(xml)
                os.replace(temporary_path, out_path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
    except OSError:
        return None
    return out_path.as_posix()


def _primitive_box_pickandplace_mjcf_path(
    *,
    object_id: str,
    model_name: str,
    dimensions: tuple[float, float, float] | None,
    geometry_center: tuple[float, float, float] | None,
) -> str | None:
    if dimensions is None or geometry_center is None:
        return None

    dims = tuple(max(float(value), 1e-6) for value in dimensions)
    center = tuple(float(value) for value in geometry_center)
    size = tuple(0.5 * value for value in dims)
    mass = 0.12
    inertia = (
        max(mass * (dims[1] ** 2 + dims[2] ** 2) / 12.0, 1e-7),
        max(mass * (dims[0] ** 2 + dims[2] ** 2) / 12.0, 1e-7),
        max(mass * (dims[0] ** 2 + dims[1] ** 2) / 12.0, 1e-7),
    )
    safe_model = _safe_identifier(model_name, max_len=96)
    safe_object_id = _safe_identifier(object_id, max_len=120)
    out_dir = MOMANIP_PICK_AND_PLACE_PRIMITIVE_MJCF_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_object_id}.xml"
    xml = f"""<?xml version='1.0' encoding='utf-8'?>
<mujoco model="{safe_model}">
  <compiler angle="radian" />
  <default>
    <default class="collision">
      <geom contype="1" conaffinity="1" />
    </default>
  </default>
  <worldbody>
    <body name="{safe_model}" pos="0 0 0">
      <inertial pos="{center[0]:.9g} {center[1]:.9g} {center[2]:.9g}" mass="{mass:.9g}" diaginertia="{inertia[0]:.9g} {inertia[1]:.9g} {inertia[2]:.9g}" />
      <geom name="box_collision" class="collision" type="box" pos="{center[0]:.9g} {center[1]:.9g} {center[2]:.9g}" size="{size[0]:.9g} {size[1]:.9g} {size[2]:.9g}" rgba="0.6609 0.947529 0.279503 1" priority="1" solref="0.002 1" solimp="0.99 0.999 0.001 0.5 2" friction="4 0.8 0.2" />
    </body>
  </worldbody>
</mujoco>
"""
    try:
        if not out_path.exists() or out_path.read_text(encoding="utf-8") != xml:
            out_path.write_text(xml, encoding="utf-8")
    except OSError:
        return None
    return out_path.as_posix()



MOMANIP_N3_MESH_INERTIA_MJCF_ROOT = MOMANIP_DERIVED_COLLISION_ROOT / "mesh_inertia"
# Recorded in the derived MJCF; the problem binding carries the same version
# (momanip_n3_assets.descriptor).
MOMANIP_N3_MESH_INERTIA_VERSION = N3_INERTIA_CORRECTION


def _n3_mesh_inertia_mjcf_path(*, object_id: str, original_mjcf_path: str) -> str | None:
    """Correct a placeholder inertia from the collision mesh, keeping the mass.

    Galbot "fallback" MJCFs declare ``diaginertia="1e-6 1e-6 1e-6"`` at the
    body origin for objects of 1-2.5 kg and ~0.5 m, so they tip over when they
    settle. The derived MJCF keeps every geom (the same collision mesh), the
    declared mass and all contact parameters; only ``<inertial>`` pos/quat/
    diaginertia are replaced by MuJoCo's convex-hull inertia of the contact
    geoms at uniform density, scaled to the declared mass. The asset package
    itself is not modified. Returns ``None`` for an MJCF without a fallback
    collision marker.
    """
    import mujoco
    import numpy as np

    source_path = Path(original_mjcf_path).resolve()
    source_text = source_path.read_text(encoding="utf-8")
    if "fallback_collision" not in source_text:
        return None
    root = ET.fromstring(source_text)
    if root.find(".//include") is not None:
        raise ValueError(f"N3 inertia correction does not follow includes: {source_path}")

    # Resolve resources (Windows separators included) so the derived file is
    # loadable from the cache directory.
    out_dir = MOMANIP_N3_MESH_INERTIA_MJCF_ROOT.resolve()
    compiler = root.find("compiler")
    asset_dir = compiler.get("assetdir") if compiler is not None else None
    directories = {
        "mesh": (compiler.get("meshdir") if compiler is not None else None) or asset_dir,
        "texture": (compiler.get("texturedir") if compiler is not None else None) or asset_dir,
        "hfield": asset_dir,
    }
    if compiler is not None:
        for attribute in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(attribute, None)
    resources: list[tuple[ET.Element, Path]] = []
    for element_name, directory in directories.items():
        for element in root.findall(f".//asset/{element_name}"):
            resource_file = element.get("file")
            if not resource_file:
                continue
            resolved = _resolve_mjcf_resource_path(
                source_path=source_path,
                resource_file=resource_file.replace("\\", "/"),
                resource_dir=directory.replace("\\", "/") if directory else None,
            )
            if not resolved.is_file():
                raise FileNotFoundError(f"MJCF resource missing: {resolved}")
            element.set("file", resolved.as_posix())
            resources.append((element, resolved))

    bodies = [body for body in root.findall(".//worldbody//body") if body.find("inertial") is not None]
    if not bodies:
        raise ValueError(f"fallback MJCF without an inertial: {source_path}")
    declared = {body.get("name"): body.find("inertial") for body in bodies}
    if None in declared or len(declared) != len(bodies):
        raise ValueError(f"fallback MJCF bodies need unique names: {source_path}")

    # Compile-only copy: no declared inertial, inertia from contact geoms only.
    probe = ET.fromstring(ET.tostring(root, encoding="unicode"))
    probe_compiler = probe.find("compiler")
    if probe_compiler is None:
        probe_compiler = ET.Element("compiler")
        probe.insert(0, probe_compiler)
    probe_compiler.set("inertiafromgeom", "true")
    for mesh in probe.findall(".//asset/mesh"):
        mesh.set("inertia", "convex")  # MuJoCo collides with the convex hull
    for body in probe.findall(".//worldbody//body"):
        for inertial in body.findall("inertial"):
            body.remove(inertial)
        for geom in body.findall("geom"):
            if not _geom_participates_in_contact(geom):
                geom.attrib.pop("mass", None)
                geom.set("density", "0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(probe, encoding="unicode"))

    # The derived file refers to resources relative to the cache directory.
    for element, resolved in resources:
        element.set("file", os.path.relpath(resolved, out_dir).replace(os.sep, "/"))

    notes = []
    for name, inertial in declared.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        derived_mass = float(model.body_mass[body_id])
        mass = float(inertial.get("mass", "nan"))
        if not (derived_mass > 0.0 and mass > 0.0):
            raise ValueError(f"cannot derive inertia for body {name!r} of {source_path}")
        diag = np.asarray(model.body_inertia[body_id], dtype=float) * (mass / derived_mass)
        pos, quat = model.body_ipos[body_id], model.body_iquat[body_id]
        notes.append(f"{name}: pos {inertial.get('pos')} diag {inertial.get('diaginertia')}")
        for attribute in ("fullinertia", "diaginertia", "quat", "euler", "axisangle", "xyaxes", "zaxis"):
            inertial.attrib.pop(attribute, None)
        inertial.set("pos", " ".join(f"{value:.9g}" for value in pos))
        inertial.set("quat", " ".join(f"{value:.9g}" for value in quat))
        inertial.set("mass", f"{mass:.9g}")
        inertial.set("diaginertia", " ".join(f"{value:.9g}" for value in diag))

    try:
        source_label = source_path.relative_to(STORAGE_ROOT).as_posix()
    except ValueError:
        source_label = source_path.as_posix()
    root.insert(0, ET.Comment(
        f" {MOMANIP_N3_MESH_INERTIA_VERSION}: generated from {source_label}; declared mass kept,"
        " inertial pos/quat/diaginertia from the convex hull of the contact geoms;"
        f" replaced {'; '.join(notes)} "
    ))
    ET.indent(root, space="  ")
    xml = "<?xml version='1.0' encoding='utf-8'?>\n" + ET.tostring(root, encoding="unicode")
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_object_id = _safe_identifier(object_id, max_len=120)
    out_path = out_dir / f"{safe_object_id}.xml"
    if not out_path.exists() or out_path.read_text(encoding="utf-8") != xml:
        # Parallel workers discover the same asset; replace the file atomically.
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=out_dir,
                prefix=f".{safe_object_id}.", suffix=".tmp", delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(xml)
            os.replace(temporary_path, out_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    return out_path.as_posix()


def _pickandplace_runtime_mjcf_path(
    *,
    object_id: str,
    model_name: str,
    original_mjcf_path: str | None,
    dimensions: tuple[float, float, float] | None,
    geometry_center: tuple[float, float, float] | None,
    collision_mode: str = "environment",
) -> str | None:
    if original_mjcf_path is None:
        return None
    source_path = Path(original_mjcf_path)
    try:
        source_text = source_path.read_text(encoding="utf-8")
    except OSError:
        return original_mjcf_path
    fallback_marker = "fallback_collision" in source_text
    tiny_inertia = _has_tiny_collision_inertia(source_text)
    if not fallback_marker and not tiny_inertia:
        return original_mjcf_path

    mode = str(collision_mode).strip().lower()
    if mode == "environment":
        mode = _pickandplace_collision_mode()
    if mode not in {"filtered", "original", "box"}:
        raise ValueError(
            "collision_mode must be one of filtered/original/box/environment, "
            f"got {collision_mode!r}"
        )
    if mode == "original":
        return original_mjcf_path
    if mode == "filtered" and tiny_inertia and not fallback_marker:
        filtered_path = _filtered_pickandplace_mjcf_path(
            object_id=object_id,
            original_mjcf_path=original_mjcf_path,
            source_text=source_text,
        )
        if filtered_path is not None:
            return filtered_path
    box_path = _primitive_box_pickandplace_mjcf_path(
        object_id=object_id,
        model_name=model_name,
        dimensions=dimensions,
        geometry_center=geometry_center,
    )
    return box_path or original_mjcf_path


def _geom_participates_in_contact(geom: ET.Element) -> bool:
    if geom.get("class") == "visual":
        return False
    contype = geom.get("contype")
    conaffinity = geom.get("conaffinity")
    if contype == "0" and conaffinity == "0":
        return False
    return True


@lru_cache(maxsize=512)
def mjcf_uses_single_axis_aligned_box_collision(
    mjcf_path: str | Path | None,
) -> bool:
    """Return whether runtime physics represents the object as one local box.

    Some PickAndPlace assets need the lightweight fallback MJCF above because
    their original collision/inertia is unusable.  Their formal visual mesh may
    be round, but MuJoCo then executes against an axis-aligned box.  Grasp pose
    selection must respect that runtime geometry instead of treating the box as
    rotationally symmetric.
    """
    if mjcf_path is None:
        return False
    try:
        root = ET.parse(Path(mjcf_path)).getroot()
    except (OSError, ET.ParseError, TypeError, ValueError):
        return False
    contact_geoms = [
        geom
        for geom in root.findall(".//worldbody//geom")
        if _geom_participates_in_contact(geom)
    ]
    if len(contact_geoms) != 1:
        return False
    geom = contact_geoms[0]
    if geom.get("type") != "box":
        return False
    return not any(
        geom.get(attribute)
        for attribute in (
            "axisangle",
            "euler",
            "fromto",
            "quat",
            "xyaxes",
            "zaxis",
        )
    )


def _has_tiny_collision_inertia(source_text: str) -> bool:
    try:
        root = ET.fromstring(source_text)
    except ET.ParseError:
        return False

    for body in root.findall(".//body"):
        if _body_has_tiny_collision_inertia(body) and any(
            _geom_participates_in_contact(geom) for geom in body.findall("geom")
        ):
            return True
    return False


@lru_cache(maxsize=1)
def _scene_objects_by_name() -> dict[str, dict[str, object]]:
    try:
        data = json.loads(Path(MOMANIP_SCENE_CONFIG_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        str(obj.get("name")): obj
        for obj in data.get("objects") or []
        if obj.get("name") and obj.get("prim_path")
    }


def _scene_has_prim_path(prim_path: str) -> bool:
    return any(
        str(obj.get("prim_path")) == prim_path
        for obj in _scene_objects_by_name().values()
    )


def _matching_scene_objects(asset_name: str) -> list[dict[str, object]]:
    matched = []
    for name, obj in _scene_objects_by_name().items():
        if name == asset_name or name.startswith(f"{asset_name}_"):
            matched.append(obj)
    return sorted(matched, key=lambda item: str(item.get("name")))


MOMANIP_PLATFORM_SURFACE_OVERRIDES: dict[str, dict[str, object]] = {
    # Movable normalized asset: its top follows the sampled body z and should
    # come from the runtime AABB.  The fixed scene table with the same display
    # name uses 0.43 m, but applying that value here puts the logical support
    # plane roughly 6 cm above the real collider.
    "modify_KeTing_ZhuoZi_01_3": {
        "margin": 0.1,
        "edge_band_width": 0.18,
    },
    # Injected seating/bed assets have high backs or headboards. Their AABB top
    # is not the support surface, so force sampling onto the real seat/bed top.
    "Basic_Model_Phase1_Chuang_12": {
        "surface_z": 0.42,
        "seat_only": True,
        "seat_z_tol": 0.09,
        "front_band_ratio": 0.55,
        "margin": 0.24,
    },
    "Basic_Model_Phase1_ShaFa_5": {
        "surface_z": 0.43,
        "seat_only": True,
        "seat_z_tol": 0.09,
        "front_band_ratio": 0.55,
        "margin": 0.18,
    },
    "QiXiDi_KeTing_KeTing_ShaFa_01_12": {
        "surface_z": 0.42,
        "seat_only": True,
        "seat_z_tol": 0.09,
        "front_band_ratio": 0.45,
        "margin": 0.22,
    },
    "QiXiDi_KeTing_KeTing_YiZi_01_10": {
        "surface_z": 0.46,
        "object_spawn_surface_z": 0.56,
        "seat_only": True,
        "seat_z_tol": 0.08,
        "front_band_ratio": 0.55,
        "margin": 0.06,
        "surface_local_center_xy": (0.10, 0.0),
        "surface_local_half_extents_xy": (0.17, 0.20),
    },
    "QiXiDi_KeTing_KeTing_YiZi_01_8": {
        "surface_z": 0.43,
        "seat_only": True,
        "seat_z_tol": 0.08,
        "front_band_ratio": 0.55,
        "margin": 0.055,
        "surface_local_center_xy": (0.08, 0.0),
        "surface_local_half_extents_xy": (0.145, 0.165),
    },
    "QiXiDi_KeTing_KeTing_YiZi_01_9": {
        "surface_z": 0.45,
        "seat_only": True,
        "seat_z_tol": 0.08,
        "front_band_ratio": 0.45,
        "margin": 0.055,
        "surface_local_center_xy": (0.08, 0.0),
        "surface_local_half_extents_xy": (0.14, 0.165),
    },
    "QiXiDi_WoShi_2_WoShi_YiZi_01": {
        "surface_z": 0.43,
        "seat_only": True,
        "seat_z_tol": 0.08,
        "front_band_ratio": 0.55,
        "margin": 0.055,
        "surface_local_center_xy": (0.08, 0.0),
        "surface_local_half_extents_xy": (0.14, 0.165),
    },
    "QiXiDi_KeTing_KeTing_YiZi_01_11": {
        "margin": 0.04,
        "surface_local_half_extents_xy": (0.125, 0.125),
    },
    "QiXiDi_KeTing_KeTing_YiZi_02_11": {
        "margin": 0.04,
        "surface_local_half_extents_xy": (0.125, 0.125),
    },
    "QiXiDi_KeTing_KeTing_YuanDian_01_2": {
        "margin": 0.06,
        "surface_local_half_extents_xy": (0.30, 0.30),
    },
    "QiXiDi_KeTing_KeTing_YuanDian_01_4": {
        "margin": 0.04,
        "surface_local_half_extents_xy": (0.125, 0.125),
    },
    "QiXiDi_KeTing_KeTing_YuanDian_01_5": {
        "margin": 0.05,
        "surface_local_half_extents_xy": (0.20, 0.20),
    },
}


def _platform_surface_kwargs(asset_name: str, scene_name: str) -> dict[str, object]:
    if asset_name in MOMANIP_PLATFORM_SURFACE_OVERRIDES:
        return dict(MOMANIP_PLATFORM_SURFACE_OVERRIDES[asset_name])
    if scene_name == "KeTing_ShaFa_01_12":
        return {
            "surface_z": 0.42,
            "seat_only": True,
            "front_band_ratio": 0.4,
            "front_ref_prim_path": "/World/KeTing_ZhuoZi_01_3",
            "margin": 0.22,
            "seat_y_range": (2.47, 3.98),
        }
    if scene_name == "KeTing_ZhuoZi_01_3":
        return {"surface_z": 0.43, "margin": 0.1, "edge_band_width": 0.18}
    if "BianZhuo" in asset_name:
        return {"margin": 0.14, "edge_band_width": 0.16}
    if "ZhuoZi" in asset_name or "BianZhuo" in asset_name:
        return {"margin": 0.1, "edge_band_width": 0.18}
    if "Chuang" in asset_name or "ShaFa" in asset_name:
        return {"margin": 0.18}
    return {"margin": 0.1}


def _scene_object_specs() -> list[MomanipObjectSpec]:
    specs: list[MomanipObjectSpec] = []
    if _scene_has_prim_path(MOMANIP_AIR_CON_REMOTE_PRIM_PATH):
        specs.append(
            MomanipObjectSpec(
                object_id="air_conditioner_remote_control",
                prim_path=MOMANIP_AIR_CON_REMOTE_PRIM_PATH,
                category="remote control",
                name="air conditioner remote control",
                color="white",
                category_zh="遥控器",
                name_zh="空调遥控器",
                color_zh="白色",
                shape_description="thin rectangular remote control",
                language_names=(
                    "white remote control",
                    "air conditioner remote control",
                ),
                language_names_zh=("白色遥控器", "空调遥控器"),
                instruction_class="remote_control",
                instruction_class_zh="遥控器",
                visual_confusion_group="remote_control",
                allow_flip=False,
                source="qixidi_scene",
            )
        )
    if _scene_has_prim_path(MOMANIP_REMOTE_CONTROL_PRIM_PATH):
        specs.append(
            MomanipObjectSpec(
                object_id="remote_control",
                prim_path=MOMANIP_REMOTE_CONTROL_PRIM_PATH,
                category="remote control",
                name="remote control",
                color="black",
                category_zh="遥控器",
                name_zh="遥控器",
                color_zh="黑色",
                shape_description="thin rectangular remote control",
                language_names=("black remote control",),
                language_names_zh=("黑色遥控器",),
                instruction_class="remote_control",
                instruction_class_zh="遥控器",
                visual_confusion_group="remote_control",
                allow_flip=True,
                source="qixidi_scene",
            )
        )
    return specs


def discover_pick_and_place_object_specs(
    assets_root: str | Path = MOMANIP_PICK_AND_PLACE_ASSETS_ROOT,
    *,
    collision_mode: str = "environment",
) -> tuple[MomanipObjectSpec, ...]:
    """Discover simready pick objects under storage/Assets_PickandPlace.

    Use the source mesh colliders after removing unusable tiny-inertia bodies.
    Assets whose mesh colliders cannot be filtered retain the box fallback.
    """
    mode = str(collision_mode).strip().lower()
    if mode == "environment":
        mode = _pickandplace_collision_mode()
    if mode not in {"filtered", "original", "box"}:
        raise ValueError(
            "collision_mode must be one of filtered/original/box/environment, "
            f"got {collision_mode!r}"
        )
    return _discover_pick_and_place_object_specs_cached(Path(assets_root), mode)


def discover_galbot_n3_object_specs(
    assets_root: str | Path,
) -> tuple[MomanipObjectSpec, ...]:
    """Read the separately downloaded Assets Lab N3 occluder pool.

    The pool is deliberately outside the benchmark registry.  Only assets with
    explicit dimensions, a USD and an MJCF are admitted; an incomplete or
    metadata-only download is rejected before it can reach a task config.
    """
    root = Path(assets_root)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid Galbot N3 manifest: {manifest_path}") from error
    if manifest.get("format") != "n3_galbot_simready_v1":
        raise ValueError(f"unsupported Galbot N3 manifest format: {manifest.get('format')!r}")

    specs: list[MomanipObjectSpec] = []
    for row in manifest.get("assets") or []:
        asset_id = str(row.get("asset_id") or "")
        version_id = str(row.get("version_id") or "")
        dimensions = _tuple3(row.get("dimensions"))
        if not asset_id or not version_id or dimensions is None:
            continue
        asset_dir = root / asset_id / version_id / "simready_asset"
        config_path = asset_dir / "config.json"
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        basic = data.get("basic_info") or {}
        model = data.get("model") or {}
        semantic = data.get("semantic") or {}
        usd_rel = model.get("usd_path") or "model/usd/simready.usd"
        mjcf_rel = model.get("mjcf_path") or "model/mjcf/mjcf_simready.xml"
        usd_path, mjcf_path = asset_dir / str(usd_rel), asset_dir / str(mjcf_rel)
        if not usd_path.is_file() or not mjcf_path.is_file():
            continue
        raw_name = str(basic.get("name") or row.get("name") or asset_id)
        tags = tuple(str(item) for item in basic.get("tags") or ())
        categories = tuple(str(item) for item in semantic.get("categories") or ())
        taxonomy = classify_momanip_instruction_class((*tags, *categories, raw_name))
        object_id = f"galbot_n3_{_safe_identifier(asset_id).lower()}"
        prim_path = f"/World/MomanipGalbotN3_{_safe_identifier(asset_id)}"
        geometry = data.get("geometry") or {}
        center = _tuple3(geometry.get("geometry_center"))
        # For placeholder inertias, recover inertia from the collision mesh
        # while preserving mass. Standard MJCFs keep their own values.
        corrected = _n3_mesh_inertia_mjcf_path(object_id=object_id, original_mjcf_path=str(mjcf_path))
        if corrected is not None:
            mjcf_path = Path(corrected)
        try:
            asset_uuid = str(UUID(str(basic.get("uuid"))))
        except (ValueError, AttributeError, TypeError):
            asset_uuid = str(uuid5(NAMESPACE_URL, f"galbot-n3:{asset_id}:{version_id}"))
        specs.append(
            MomanipObjectSpec(
                object_id=object_id,
                prim_path=prim_path,
                category="galbot_n3_occluder",
                name=raw_name,
                color="",
                shape_description=str(basic.get("description") or ""),
                language_names=tuple(str(item) for item in basic.get("fuzzy_name") or ()) or (raw_name,),
                allow_flip=False,
                source="galbot_n3_external",
                asset_uuid=asset_uuid,
                asset_config_path=str(config_path),
                asset_root=str(asset_dir),
                usd_path=str(usd_path),
                mjcf_path=str(mjcf_path),
                thumbnail_path=str(asset_dir / str(basic.get("thumbnail") or "thumbnail.png")),
                dimensions=dimensions,
                geometry_center=center,
                semantic_categories=(*tags, *categories),
                instruction_class=taxonomy.class_id,
                instruction_class_zh=taxonomy.name_zh,
                visual_confusion_group=taxonomy.confusion_group,
            )
        )
    return tuple(specs)


@lru_cache(maxsize=8)
def _discover_pick_and_place_object_specs_cached(
    assets_root: Path,
    collision_mode: str,
) -> tuple[MomanipObjectSpec, ...]:

    root = Path(assets_root)
    specs: list[MomanipObjectSpec] = []
    bundle = configured_bundle()
    records = ({str(bundle.file("objects", identifier, "asset_config_path")): identifier
                for identifier in bundle._rows["objects"]} if bundle is not None else {})
    config_paths = [Path(path) for path in records] if bundle is not None else sorted(root.glob("*/simready_asset/config.json"))
    for config_path in config_paths:
        asset_root = config_path.parent
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        basic = data.get("basic_info") or {}
        model = data.get("model") or {}
        geometry = data.get("geometry") or {}
        semantic = data.get("semantic") or {}

        raw_name = str(basic.get("name") or config_path.parents[1].name)
        object_id = f"pickandplace_{_safe_identifier(raw_name, max_len=96).lower()}"
        prim_name = f"MomanipPick_{_safe_identifier(raw_name, max_len=80)}"
        categories = tuple(str(item) for item in semantic.get("categories") or ())
        category = _humanize_identifier(categories[0]) if categories else "object"
        fuzzy_names = tuple(
            _humanize_identifier(str(item)) for item in basic.get("fuzzy_name") or ()
        )
        language_names = tuple(name for name in fuzzy_names if name)
        if raw_name not in language_names:
            language_names = (*language_names, raw_name)

        usd_rel = model.get("usd_path")
        mjcf_rel = model.get("mjcf_path")
        thumbnail_rel = basic.get("thumbnail")
        usd_path = (asset_root / usd_rel).as_posix() if usd_rel else None
        mjcf_path = (asset_root / mjcf_rel).as_posix() if mjcf_rel else None
        if bundle is not None:
            object_id = records[str(config_path)]
            usd_path = str(bundle.file("objects", object_id, "usd_path"))
            mjcf_path = str(bundle.file("objects", object_id, "mjcf_path"))
        dimensions = _tuple3(geometry.get("dimensions"))
        geometry_center = _tuple3(geometry.get("geometry_center"))
        mjcf_path = _pickandplace_runtime_mjcf_path(
            object_id=object_id,
            model_name=raw_name,
            original_mjcf_path=mjcf_path,
            dimensions=dimensions,
            geometry_center=geometry_center,
            collision_mode=collision_mode,
        )
        thumbnail_path = (
            (asset_root / thumbnail_rel).as_posix() if thumbnail_rel else None
        )
        instruction_taxonomy = classify_momanip_instruction_class(
            [
                *language_names,
                *categories,
                str(basic.get("description") or ""),
            ]
        )
        reviewed_class = reviewed_instruction_classes().get(object_id)
        if reviewed_class is not None:
            # Free-text descriptions mention package contents and printed
            # graphics. Production nouns come from the reviewed outer shape.
            instruction_taxonomy = _MOMANIP_INSTRUCTION_CLASSES[reviewed_class]

        specs.append(
            MomanipObjectSpec(
                object_id=object_id,
                prim_path=f"/World/{prim_name}",
                category=category,
                name=raw_name,
                color="",
                shape_description=str(basic.get("description") or ""),
                language_names=language_names,
                allow_flip=False,
                source=str(bundle.root / "objects") if bundle is not None else "storage/Assets_PickandPlace",
                asset_uuid=basic.get("uuid"),
                asset_config_path=config_path.as_posix(),
                asset_root=asset_root.as_posix(),
                usd_path=usd_path,
                mjcf_path=mjcf_path,
                thumbnail_path=thumbnail_path,
                dimensions=dimensions,
                geometry_center=geometry_center,
                semantic_categories=categories,
                instruction_class=instruction_taxonomy.class_id,
                instruction_class_zh=instruction_taxonomy.name_zh,
                visual_confusion_group=instruction_taxonomy.confusion_group,
            )
        )
    return tuple(specs)


def _duplicates(values: list[str]) -> tuple[str, ...]:
    counts = Counter(values)
    return tuple(sorted(value for value, count in counts.items() if count > 1))


def validate_pick_and_place_object_assets(
    assets_root: str | Path = MOMANIP_PICK_AND_PLACE_ASSETS_ROOT,
) -> PickAndPlaceAssetValidationReport:
    """Validate that every PickandPlace asset can become a pick object spec."""

    root = Path(assets_root)
    try:
        asset_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        asset_dirs = []

    missing_config: list[str] = []
    invalid_config: list[str] = []
    missing_usd: list[str] = []
    missing_mjcf: list[str] = []
    missing_dimensions: list[str] = []
    missing_geometry_center: list[str] = []
    config_count = 0

    for asset_dir in asset_dirs:
        config_path = asset_dir / "simready_asset" / "config.json"
        if not config_path.exists():
            missing_config.append(asset_dir.name)
            continue
        config_count += 1
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            invalid_config.append(asset_dir.name)
            continue

        model = data.get("model") or {}
        geometry = data.get("geometry") or {}
        asset_root = config_path.parent
        usd_rel = model.get("usd_path")
        mjcf_rel = model.get("mjcf_path")
        if not usd_rel or not (asset_root / str(usd_rel)).exists():
            missing_usd.append(asset_dir.name)
        if not mjcf_rel or not (asset_root / str(mjcf_rel)).exists():
            missing_mjcf.append(asset_dir.name)
        if _tuple3(geometry.get("dimensions")) is None:
            missing_dimensions.append(asset_dir.name)
        if _tuple3(geometry.get("geometry_center")) is None:
            missing_geometry_center.append(asset_dir.name)

    specs = tuple(discover_pick_and_place_object_specs(root))
    return PickAndPlaceAssetValidationReport(
        assets_root=root.as_posix(),
        asset_dir_count=len(asset_dirs),
        config_count=config_count,
        spec_count=len(specs),
        missing_config=tuple(missing_config),
        invalid_config=tuple(invalid_config),
        missing_usd=tuple(missing_usd),
        missing_mjcf=tuple(missing_mjcf),
        missing_dimensions=tuple(missing_dimensions),
        missing_geometry_center=tuple(missing_geometry_center),
        duplicate_object_ids=_duplicates([spec.object_id for spec in specs]),
        duplicate_prim_paths=_duplicates([spec.prim_path for spec in specs]),
    )


def default_object_specs(
    *,
    pickandplace_collision_mode: str = "environment",
) -> list[MomanipObjectSpec]:
    return [
        *_scene_object_specs(),
        *discover_pick_and_place_object_specs(
            collision_mode=pickandplace_collision_mode
        ),
    ]


@lru_cache(maxsize=1)
def default_platform_specs() -> tuple[MomanipPlatformSpec, ...]:
    specs: list[MomanipPlatformSpec] = []
    for rel_path in MOMANIP_PLATFORM_ASSET_PATHS:
        asset_dir = STORAGE_ROOT / rel_path
        metadata = _read_asset_metadata(asset_dir)
        if metadata is None:
            continue

        asset_name = asset_dir.name
        source = asset_dir.as_posix()
        scene_objects = (
            _matching_scene_objects(asset_name)
            if "/QiXiDi_KeTing/" in f"/{rel_path}/"
            else []
        )
        if scene_objects:
            for scene_obj in scene_objects:
                scene_name = str(scene_obj["name"])
                prim_path = str(scene_obj["prim_path"])
                specs.append(
                    MomanipPlatformSpec(
                        platform_id=f"scene_{_safe_identifier(scene_name).lower()}",
                        prim_path=prim_path,
                        name=scene_name,
                        source=source,
                        scene_existing=True,
                        scene_uuid=scene_obj.get("uuid"),
                        asset_uuid=metadata.get("asset_uuid"),
                        asset_config_path=str(metadata["config_path"]),
                        asset_root=str(metadata["asset_root"]),
                        usd_path=metadata.get("usd_path"),
                        mjcf_path=metadata.get("mjcf_path"),
                        thumbnail_path=metadata.get("thumbnail_path"),
                        dimensions=metadata.get("dimensions"),
                        geometry_center=metadata.get("geometry_center"),
                        semantic_categories=metadata.get("semantic_categories", ()),
                        **_platform_surface_kwargs(asset_name, scene_name),
                    )
                )
            continue

        rel_id = Path(rel_path).as_posix()
        prim_name = f"MomanipPlatform_{_safe_identifier(rel_id, max_len=80)}"
        prim_path = f"/World/{prim_name}"
        specs.append(
            MomanipPlatformSpec(
                platform_id=f"asset_{_safe_identifier(rel_id, max_len=96).lower()}",
                prim_path=prim_path,
                name=str(metadata["name"]),
                source=source,
                scene_existing=False,
                scene_uuid=_uuid_for_prim_path(prim_path),
                asset_uuid=metadata.get("asset_uuid"),
                asset_config_path=str(metadata["config_path"]),
                asset_root=str(metadata["asset_root"]),
                usd_path=metadata.get("usd_path"),
                mjcf_path=metadata.get("mjcf_path"),
                thumbnail_path=metadata.get("thumbnail_path"),
                dimensions=metadata.get("dimensions"),
                geometry_center=metadata.get("geometry_center"),
                semantic_categories=metadata.get("semantic_categories", ()),
                **_platform_surface_kwargs(asset_name, str(metadata["name"])),
            )
        )
    return tuple(specs)


def default_platform_surfaces() -> list[FurnitureSurface]:
    return [spec.to_surface() for spec in default_platform_specs()]


DEFAULT_INTERACTIVE_OBJECT_NAMES = (
    "MomanipSceneVLNVerse",
    "KeTing_ShaFa_01_12",
    "KeTing_ZhuoZi_01_3",
    "Air_conditioner_remote_control",
    "Remote_control",
)


__all__ = [
    "DEFAULT_INTERACTIVE_OBJECT_NAMES",
    "MOMANIP_AIR_CON_REMOTE_PRIM_PATH",
    "MOMANIP_GENERATED_SCENE_ROOT",
    "MOMANIP_REMOTE_CONTROL_PRIM_PATH",
    "MOMANIP_PICK_AND_PLACE_ASSETS_ROOT",
    "MOMANIP_FOCUS_OBJECT_NAME",
    "MOMANIP_NAVMESH_OBJ_PATH",
    "MOMANIP_SCENE_OBSTACLE_AABBS_PATH",
    "MOMANIP_SCENE_CONFIG_PATH",
    "MOMANIP_SENSOR_CONFIG_PATH",
    "MOMANIP_VLNVERSE_SCENE_ASSET_ROOT",
    "MomanipObjectSpec",
    "MomanipPlatformSpec",
    "PickAndPlaceAssetValidationReport",
    "discover_pick_and_place_object_specs",
    "discover_galbot_n3_object_specs",
    "default_platform_specs",
    "default_object_specs",
    "default_platform_surfaces",
    "validate_pick_and_place_object_assets",
]
