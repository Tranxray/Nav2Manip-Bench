from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

from long_horizon_vla.common.path import STORAGE_ROOT
from long_horizon_vla.common.asset_bundle import configured_bundle
from long_horizon_vla.solver import make_transform, matrix_to_quat, quat_to_matrix

MOMANIP_GRASP_LIBRARY_ROOT = STORAGE_ROOT / "momanip_grasps"
GRASP_LIBRARY_SCHEMA_VERSION = 1

# DESC gripper fingertip depth relative to right_gripper_tcp_link near the closed
# jaw/contact configuration. 0.03m puts the front fingertip past the target for
# tabletop grasps and tends to bump the object during the final approach.
DEFAULT_TCP_DEPTH = 0.043
DEFAULT_PREGRASP_OFFSET = 0.05
DEFAULT_WIDTH_MARGIN = 0.006
DEFAULT_MAX_GRIPPER_WIDTH = 0.075
TOP_DOWN_PITCH_DEGREES = (-5.0, -15.0, -30.0, -45.0, -60.0, -75.0)
GRASP_LIBRARY_GENERATION_METHOD = "metadata_rules_v2"

TALL_CONTAINER_LABELS = {
    "beverage",
    "beverage_container",
    "bottle",
    "can",
    "container",
    "food_container",
    "hygiene",
    "hygiene_product",
    "personal_care",
    "toiletry",
}
PACKAGING_LABELS = {
    "box",
    "consumer_goods",
    "dairy",
    "dairy_product",
    "food",
    "food_and_drink",
    "food_packaging",
    "packaged_food",
    "grocery",
    "grocery_item",
    "household_item",
    "packaging",
    "snack",
}


@dataclass(frozen=True)
class RuntimeGrasp:
    candidate: dict[str, Any]
    target_pos_world: np.ndarray
    target_quat_xyzw_world: np.ndarray
    score: float
    reject_reasons: tuple[str, ...] = ()


def _safe_float_tuple(values: Any, *, length: int = 3) -> tuple[float, ...] | None:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        return None
    try:
        return tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return None


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError("Cannot normalize near-zero vector.")
    return vec / norm


def _pitch_matrix(theta: float) -> np.ndarray:
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=float,
    )


def _tcp_rotation(
    *,
    approach_axis: np.ndarray,
    open_axis: np.ndarray,
    pitch_rad: float = 0.0,
) -> np.ndarray:
    """Build object-local TCP rotation.

    Convention matches the current planner:
    - TCP +x points from TCP toward the grasp target.
    - TCP +y is the right gripper opening axis.
    """

    tcp_x = _normalize(np.asarray(approach_axis, dtype=float))
    tcp_y = np.asarray(open_axis, dtype=float)
    tcp_y = tcp_y - float(np.dot(tcp_y, tcp_x)) * tcp_x
    tcp_y = _normalize(tcp_y)
    tcp_z = _normalize(np.cross(tcp_x, tcp_y))
    return np.column_stack([tcp_x, tcp_y, tcp_z]) @ _pitch_matrix(pitch_rad)


def _axis_name(axis: np.ndarray) -> str:
    axis = np.asarray(axis, dtype=float)
    idx = int(np.argmax(np.abs(axis)))
    sign = "pos" if float(axis[idx]) >= 0.0 else "neg"
    return f"{sign}_{'xyz'[idx]}"


def _axis_width(axis: np.ndarray, dimensions: tuple[float, float, float]) -> float:
    idx = int(np.argmax(np.abs(np.asarray(axis, dtype=float))))
    return float(dimensions[idx])


def _infer_shape_profile(
    *,
    dimensions: tuple[float, float, float],
    categories: tuple[str, ...],
    fuzzy_names: tuple[str, ...],
) -> tuple[str, str, bool, bool, bool]:
    labels = {item.lower() for item in (*categories, *fuzzy_names)}
    labels_join = " ".join(sorted(labels))
    height = float(dimensions[2])
    min_xy = float(min(dimensions[0], dimensions[1]))
    max_xy = float(max(dimensions[0], dimensions[1]))
    is_tall = (
        height > 1.35 * max_xy
        or "bottle" in labels_join
        or "can" in labels
        or "ml" in labels_join
    )
    # Some biscuit/carton packages stand upright like a thin book: their height is
    # slightly below the long horizontal side, so the generic "tall" ratio misses
    # them, but top-down pinching at the center is unstable. Treat these as tall
    # boxes so the library includes side grasps across the narrow dimension.
    is_upright_thin_packaging = (
        bool(labels & PACKAGING_LABELS)
        and height >= 0.75 * max_xy
        and min_xy <= 0.08
        and max_xy >= 0.12
    )
    is_tall = bool(is_tall or is_upright_thin_packaging)
    is_flat = height < 0.55 * min_xy
    is_long = max_xy > 2.5 * min_xy

    if is_tall:
        shape_class = "tall"
    elif is_long and height < 2.5 * min_xy:
        shape_class = "long_bar"
    elif is_flat:
        shape_class = "flat_or_thin"
    else:
        shape_class = "boxy"

    explicit_tall_container = bool(
        any(
            key in labels_join
            for key in (
                "beverage",
                "bottle",
                "drink",
                "hygiene",
                "lotion",
                "ml",
                "personal_care",
                "shampoo",
                "toiletry",
            )
        )
        or "can" in labels
    )
    if shape_class == "tall" and explicit_tall_container:
        grasp_profile = "tall_container"
    elif shape_class == "tall":
        grasp_profile = "tall_box"
    elif shape_class == "long_bar":
        grasp_profile = "long_packaging"
    elif shape_class == "flat_or_thin":
        grasp_profile = "flat_packaging"
    elif labels & PACKAGING_LABELS:
        grasp_profile = "boxy_packaging"
    else:
        grasp_profile = "generic_object"

    return shape_class, grasp_profile, is_tall, is_flat, is_long


def _top_down_score(
    *,
    grasp_profile: str,
    open_width: float,
    min_xy: float,
    required_width: float,
    pitch_deg: float,
) -> float:
    profile_base = {
        "tall_container": 0.72,
        "tall_box": 0.84,
        "flat_packaging": 1.24,
        "long_packaging": 1.32,
        "boxy_packaging": 1.10,
        "generic_object": 1.00,
    }.get(grasp_profile, 1.0)
    narrow_bonus = 0.30 if open_width <= min_xy + 1e-6 else -0.18
    if grasp_profile in {"flat_packaging", "long_packaging"}:
        pitch_bonus = {
            5.0: 0.08,
            15.0: 0.16,
            30.0: 0.22,
            45.0: 0.14,
            60.0: -0.08,
            75.0: -0.26,
        }.get(abs(float(pitch_deg)), 0.0)
    elif grasp_profile == "boxy_packaging":
        pitch_bonus = {
            5.0: 0.06,
            15.0: 0.16,
            30.0: 0.16,
            45.0: 0.26,
            60.0: -0.04,
            75.0: -0.20,
        }.get(abs(float(pitch_deg)), 0.0)
    elif grasp_profile in {"tall_container", "tall_box"}:
        if grasp_profile == "tall_box":
            pitch_bonus = {
                5.0: -0.08,
                15.0: 0.02,
                30.0: 0.04,
                45.0: 0.08,
                60.0: 0.20,
                75.0: 0.34,
            }.get(abs(float(pitch_deg)), 0.0)
        else:
            pitch_bonus = {
                5.0: 0.02,
                15.0: 0.14,
                30.0: 0.12,
                45.0: 0.02,
                60.0: -0.14,
                75.0: -0.32,
            }.get(abs(float(pitch_deg)), 0.0)
    else:
        pitch_bonus = {
            5.0: 0.02,
            15.0: 0.06,
            30.0: 0.10,
            45.0: 0.18,
            60.0: 0.02,
            75.0: -0.18,
        }.get(abs(float(pitch_deg)), 0.0)
    width_penalty = 0.0
    if required_width > DEFAULT_MAX_GRIPPER_WIDTH:
        width_penalty = 0.04 * (required_width - DEFAULT_MAX_GRIPPER_WIDTH) / 0.01
    if (
        grasp_profile in {"boxy_packaging", "long_packaging"}
        and required_width > 0.080
    ):
        width_penalty += 0.18
    return float(profile_base + narrow_bonus + pitch_bonus - width_penalty)


def _side_score(
    *,
    grasp_profile: str,
    open_width: float,
    min_xy: float,
    required_width: float,
) -> float:
    profile_base = {
        "tall_container": 1.46,
        "tall_box": 1.36,
        "long_packaging": 1.68,
        "boxy_packaging": 1.48,
        "flat_packaging": 1.34,
    }.get(grasp_profile, 0.96)
    narrow_bonus = 0.24 if open_width <= min_xy + max(0.001, 0.02 * min_xy) else -0.16
    width_penalty = 0.0
    if required_width > DEFAULT_MAX_GRIPPER_WIDTH:
        width_penalty = 0.04 * (required_width - DEFAULT_MAX_GRIPPER_WIDTH) / 0.01
    if grasp_profile == "boxy_packaging" and required_width > 0.100:
        width_penalty += 0.56
    return float(profile_base + narrow_bonus - width_penalty)


def _preferred_pitch_abs_deg(*, family: str, grasp_profile: str) -> float:
    if family == "side":
        return 0.0
    if grasp_profile == "boxy_packaging":
        return 45.0
    if grasp_profile == "tall_container":
        return 15.0
    if grasp_profile == "tall_box":
        return 75.0
    if grasp_profile in {
        "flat_packaging",
        "long_packaging",
    }:
        return 30.0
    return 45.0


def _make_candidate(
    *,
    candidate_id: str,
    family: str,
    grasp_profile: str,
    shape_class: str,
    target_pos_local: np.ndarray,
    approach_axis_local: np.ndarray,
    open_axis_local: np.ndarray,
    dimensions: tuple[float, float, float],
    pitch_rad: float,
    score: float,
    tags: list[str],
    width_margin: float,
) -> dict[str, Any]:
    rot = _tcp_rotation(
        approach_axis=approach_axis_local,
        open_axis=open_axis_local,
        pitch_rad=pitch_rad,
    )
    required_width = _axis_width(open_axis_local, dimensions) + float(width_margin)
    tcp_z_local = rot[:, 2]
    preferred_pitch_abs_deg = _preferred_pitch_abs_deg(
        family=family,
        grasp_profile=grasp_profile,
    )
    if (
        family == "top_down"
        and grasp_profile == "tall_container"
        and "top_down_preferred_tall_container" in tags
    ):
        preferred_pitch_abs_deg = 60.0
    if (
        family == "top_down"
        and grasp_profile == "long_packaging"
        and float(dimensions[2]) <= 0.045
        and required_width <= 0.060
    ):
        preferred_pitch_abs_deg = 15.0
    elif (
        family == "top_down"
        and grasp_profile == "long_packaging"
        and float(dimensions[2]) <= 0.063
        and max(float(dimensions[0]), float(dimensions[1])) >= 0.12
        and required_width <= 0.060
    ):
        preferred_pitch_abs_deg = 75.0
    return {
        "id": candidate_id,
        "family": family,
        "grasp_profile": grasp_profile,
        "shape_class": shape_class,
        "target_pos_local": [float(v) for v in target_pos_local],
        "target_quat_xyzw_local": [float(v) for v in matrix_to_quat(rot)],
        "approach_axis_local": [float(v) for v in approach_axis_local],
        "open_axis_local": [float(v) for v in open_axis_local],
        "pitch_rad": float(pitch_rad),
        "preferred_pitch_abs_deg": float(preferred_pitch_abs_deg),
        "tcp_z_axis_local_z": float(tcp_z_local[2]),
        "required_width": float(required_width),
        "tcp_depth": float(DEFAULT_TCP_DEPTH),
        "pregrasp_offset": float(DEFAULT_PREGRASP_OFFSET),
        "score": float(score),
        "tags": list(tags),
    }


def _clip_z_inside_extent(
    value: float,
    *,
    z_min: float,
    z_max: float,
    height: float,
    lower_fraction: float = 0.2,
    upper_margin: float = 0.015,
) -> float:
    lower = float(z_min) + min(
        float(lower_fraction) * float(height),
        0.45 * float(height),
    )
    upper = float(z_max) - min(float(upper_margin), 0.25 * float(height))
    if upper < lower:
        return 0.5 * (float(z_min) + float(z_max))
    return float(np.clip(float(value), lower, upper))


def generate_grasp_library(
    *,
    object_id: str,
    prim_path: str,
    asset_config_path: str,
    asset_root: str | None,
    raw_config: dict[str, Any],
    width_margin: float = DEFAULT_WIDTH_MARGIN,
) -> dict[str, Any] | None:
    """Generate deterministic object-local grasp candidates from asset metadata."""

    basic = raw_config.get("basic_info") or {}
    geometry = raw_config.get("geometry") or {}
    semantic = raw_config.get("semantic") or {}
    dimensions = _safe_float_tuple(geometry.get("dimensions"))
    center = _safe_float_tuple(geometry.get("geometry_center"))
    if dimensions is None or center is None:
        return None

    dims = tuple(float(max(value, 1e-6)) for value in dimensions)
    center_arr = np.asarray(center, dtype=float)
    half = 0.5 * np.asarray(dims, dtype=float)
    z_min = float(center_arr[2] - half[2])
    z_max = float(center_arr[2] + half[2])
    height = float(dims[2])
    xy_dims = np.asarray(dims[:2], dtype=float)
    min_xy = float(np.min(xy_dims))
    max_xy = float(np.max(xy_dims))

    categories = tuple(str(item) for item in semantic.get("categories") or ())
    fuzzy_names = tuple(str(item) for item in basic.get("fuzzy_name") or ())
    shape_class, grasp_profile, is_tall, is_flat, _is_long = _infer_shape_profile(
        dimensions=dims,
        categories=categories,
        fuzzy_names=fuzzy_names,
    )
    labels = {item.lower() for item in (*categories, *fuzzy_names)}
    labels_join = " ".join(sorted(labels))
    prefer_top_down_mini_bottle = (
        grasp_profile == "tall_container"
        and height >= 0.16
        and height <= 0.18
        and max_xy <= 0.072
        and bool(
            {"mini_bottle", "liquor_bottle", "vial", "flask"} & labels
            or "mini bottle" in labels_join
        )
    )
    personal_care_small_bottle_labels = {
        "antiperspirant",
        "cosmetic",
        "cosmetics",
        "cosmetic_container",
        "deodorant",
        "moisturizer",
        "roll on",
        "roll_on",
        "skincare",
        "skincare_bottle",
    }
    prefer_top_down_small_cosmetic_bottle = (
        grasp_profile == "tall_container"
        and height <= 0.16
        and max_xy <= 0.075
        and min_xy <= 0.060
        and bool(
            personal_care_small_bottle_labels & labels
            or any(
                key in labels_join
                for key in (
                    "antiperspirant",
                    "cosmetic",
                    "deodorant",
                    "roll on",
                    "skincare",
                )
            )
        )
    )
    prefer_top_down_tall_container = bool(
        prefer_top_down_mini_bottle or prefer_top_down_small_cosmetic_bottle
    )
    candidates: list[dict[str, Any]] = []
    axes = {
        "x": np.array([1.0, 0.0, 0.0], dtype=float),
        "y": np.array([0.0, 1.0, 0.0], dtype=float),
        "z": np.array([0.0, 0.0, 1.0], dtype=float),
    }

    # Top-down grasps: table-safe default for boxes, remotes, cartons and flat items.
    top_z = center_arr[2]
    top_upper_margin = 0.015
    if is_tall:
        top_z = min(z_max - min(0.025, 0.25 * height), z_min + 0.58 * height)
    elif grasp_profile == "long_packaging":
        low_narrow_long_packaging = (
            height <= 0.045 and min_xy + float(width_margin) <= 0.060
        )
        if low_narrow_long_packaging:
            top_upper_margin = min(0.004, 0.10 * height)
            top_z = min(
                z_max - top_upper_margin,
                z_min + 0.90 * height,
            )
        else:
            top_z = min(
                z_max - min(0.010, 0.15 * height),
                z_min + 0.70 * height,
            )
    top_z = _clip_z_inside_extent(
        top_z,
        z_min=z_min,
        z_max=z_max,
        height=height,
        upper_margin=top_upper_margin,
    )
    top_target = np.array([center_arr[0], center_arr[1], top_z], dtype=float)
    horizontal_axes = [
        axes["x"],
        -axes["x"],
        axes["y"],
        -axes["y"],
    ]
    for open_axis in horizontal_axes:
        axis_key = _axis_name(open_axis)
        width = _axis_width(open_axis, dims)
        required_width = width + float(width_margin)
        narrow = width <= min_xy + 1e-6
        for pitch_deg in TOP_DOWN_PITCH_DEGREES:
            pitch_rad = float(np.radians(pitch_deg))
            tags = [
                "table_safe",
                "top_down",
                grasp_profile,
                shape_class,
            ]
            if narrow:
                tags.append("preferred_open_narrow")
            if is_flat:
                tags.append("flat_object")
            candidate_score = _top_down_score(
                grasp_profile=grasp_profile,
                open_width=width,
                min_xy=min_xy,
                required_width=required_width,
                pitch_deg=pitch_deg,
            )
            if (
                grasp_profile == "long_packaging"
                and height <= 0.045
                and required_width <= 0.060
            ):
                pitch_abs_deg = abs(float(pitch_deg))
                if pitch_abs_deg == 15.0:
                    candidate_score += 0.10
                elif pitch_abs_deg == 30.0:
                    candidate_score -= 0.06
            elif (
                grasp_profile == "long_packaging"
                and height <= 0.063
                and max_xy >= 0.12
                and required_width <= 0.060
            ):
                pitch_abs_deg = abs(float(pitch_deg))
                if pitch_abs_deg == 75.0:
                    candidate_score += 0.52
                elif pitch_abs_deg == 60.0:
                    candidate_score += 0.30
                elif pitch_abs_deg == 30.0:
                    candidate_score -= 0.10
            if prefer_top_down_tall_container:
                tags.append("top_down_preferred_tall_container")
                candidate_score += 0.18
                pitch_abs_deg = abs(float(pitch_deg))
                if pitch_abs_deg == 60.0:
                    candidate_score += 0.36
                elif pitch_abs_deg == 75.0:
                    candidate_score += 0.20
                elif pitch_abs_deg == 15.0:
                    candidate_score -= 0.08
            if required_width > DEFAULT_MAX_GRIPPER_WIDTH:
                tags.append("wide_required_width")
            candidates.append(
                _make_candidate(
                    candidate_id=(
                        f"top_down_open_{axis_key}_pitch_{int(abs(pitch_deg))}"
                    ),
                    family="top_down",
                    grasp_profile=grasp_profile,
                    shape_class=shape_class,
                    target_pos_local=top_target,
                    approach_axis_local=-axes["z"],
                    open_axis_local=open_axis,
                    dimensions=dims,
                    pitch_rad=pitch_rad,
                    score=candidate_score,
                    tags=tags,
                    width_margin=width_margin,
                )
            )

    # Side grasps: useful for tall bottles/cans/boxes. For tabletop packaging
    # that is high enough above the support, add an edge-side variant as a
    # fallback for wide or slippery top-down pinches.
    low_tabletop_side = (
        grasp_profile == "long_packaging"
        and height >= 0.045
        and height <= 0.063
        and max_xy >= 0.12
    )
    allow_tabletop_side = (
        (
            grasp_profile in {"long_packaging", "boxy_packaging", "flat_packaging"}
            and height >= 0.085
        )
        or low_tabletop_side
    )
    side_target_fraction = 0.58
    side_upper_margin = 0.025
    if is_tall and grasp_profile == "tall_container":
        side_target_fraction = 0.58
        if prefer_top_down_small_cosmetic_bottle:
            side_target_fraction = 0.70
            side_upper_margin = min(0.012, 0.14 * height)
    if allow_tabletop_side and not is_tall:
        if low_tabletop_side:
            side_target_fraction = 0.82
            side_upper_margin = min(0.006, 0.12 * height)
        else:
            side_target_fraction = 0.72
            side_upper_margin = min(0.018, 0.20 * height)
    side_target_z = _clip_z_inside_extent(
        float(z_min + side_target_fraction * height),
        z_min=z_min,
        z_max=z_max,
        height=height,
        lower_fraction=0.5,
        upper_margin=side_upper_margin,
    )
    if allow_tabletop_side and not is_tall:
        min_tabletop_side_target = 0.075
        if low_tabletop_side:
            min_tabletop_side_target = max(0.040, min(0.075, 0.70 * height))
        side_target_z = min(
            float(z_max) - float(side_upper_margin),
            max(float(side_target_z), float(z_min) + min_tabletop_side_target),
        )
    min_side_height = 0.035 if low_tabletop_side else 0.06
    if (is_tall or allow_tabletop_side) and side_target_z > z_min + min_side_height:
        side_target = np.array(
            [center_arr[0], center_arr[1], side_target_z],
            dtype=float,
        )
        # Choose the opening-axis sign that makes TCP +Z point along object +Z for
        # the nominal upright pose. The opposite sign is physically redundant but
        # produces an awkward wrist roll and can put the gripper +Z downward.
        side_specs = [
            (-axes["x"], -axes["y"]),
            (axes["x"], axes["y"]),
            (-axes["y"], axes["x"]),
            (axes["y"], -axes["x"]),
        ]
        for approach_axis, open_axis in side_specs:
            width = _axis_width(open_axis, dims)
            required_width = width + float(width_margin)
            candidate_side_target = side_target
            approach_depth = _axis_width(approach_axis, dims)
            if (
                grasp_profile != "tall_container"
                and approach_depth > 2.0 * DEFAULT_TCP_DEPTH
            ):
                surface_inset = min(0.015, 0.20 * approach_depth)
                candidate_side_target = side_target - approach_axis * (
                    0.5 * approach_depth - surface_inset
                )
            tags = ["side", "tall_object", "tcp_z_local_up", grasp_profile, shape_class]
            if allow_tabletop_side and not is_tall:
                tags.append("tabletop_side")
            if low_tabletop_side:
                tags.append("low_tabletop_side")
            candidate_score = _side_score(
                grasp_profile=grasp_profile,
                open_width=width,
                min_xy=min_xy,
                required_width=required_width,
            )
            if prefer_top_down_tall_container:
                tags.append("top_down_preferred_tall_container")
                candidate_score -= 0.20
                if required_width > max(DEFAULT_MAX_GRIPPER_WIDTH * 0.80, min_xy + 0.020):
                    candidate_score -= 0.55
            if grasp_profile == "tall_box":
                tags.append("top_down_preferred_tall_box")
                candidate_score -= 0.45
            elif low_tabletop_side:
                tags.append("top_down_preferred_low_tabletop")
                candidate_score -= 0.35
            if candidate_side_target is not side_target:
                tags.append("near_surface_target")
            if width <= min_xy + 1e-6:
                tags.append("preferred_open_narrow")
            if required_width > DEFAULT_MAX_GRIPPER_WIDTH:
                tags.append("wide_required_width")
            candidates.append(
                _make_candidate(
                    candidate_id=(
                        f"side_from_{_axis_name(-approach_axis)}_"
                        f"open_{_axis_name(open_axis)}"
                    ),
                    family="side",
                    grasp_profile=grasp_profile,
                    shape_class=shape_class,
                    target_pos_local=candidate_side_target,
                    approach_axis_local=approach_axis,
                    open_axis_local=open_axis,
                    dimensions=dims,
                    pitch_rad=0.0,
                    score=candidate_score,
                    tags=tags,
                    width_margin=width_margin,
                )
            )

    candidates.sort(
        key=lambda cand: (
            -float(cand.get("score", 0.0)),
            float(cand.get("required_width", 1e9)),
            str(cand.get("family", "")),
            str(cand.get("id", "")),
        )
    )

    return {
        "schema_version": GRASP_LIBRARY_SCHEMA_VERSION,
        "object_id": object_id,
        "prim_path": prim_path,
        "asset_uuid": basic.get("uuid"),
        "asset_name": basic.get("name"),
        "asset_config_path": str(asset_config_path),
        "asset_root": str(asset_root) if asset_root is not None else None,
        "dimensions": [float(v) for v in dims],
        "geometry_center": [float(v) for v in center_arr],
        "semantic_categories": list(categories),
        "fuzzy_names": list(fuzzy_names),
        "shape_class": shape_class,
        "grasp_profile": grasp_profile,
        "tcp_convention": {
            "tcp_x": "approach_from_tcp_to_target",
            "tcp_y": "gripper_open_axis",
            "quat_order": "xyzw",
            "frame": "object_local",
        },
        "generation": {
            "method": GRASP_LIBRARY_GENERATION_METHOD,
            "width_margin": float(width_margin),
            "default_tcp_depth": float(DEFAULT_TCP_DEPTH),
            "default_pregrasp_offset": float(DEFAULT_PREGRASP_OFFSET),
            "top_down_pitch_degrees": [
                float(abs(value)) for value in TOP_DOWN_PITCH_DEGREES
            ],
        },
        "grasps": candidates,
    }


def load_grasp_library(
    object_id: str,
    *,
    root: str | Path | None = None,
) -> dict[str, Any] | None:
    root_path = Path(root) if root is not None else MOMANIP_GRASP_LIBRARY_ROOT
    path = root_path / f"{object_id}.json"
    bundle = configured_bundle()
    if bundle is not None and not path.is_file():
        bundle.record("objects", object_id)
        path = bundle.path(Path("objects") / object_id / "grasps" / f"{object_id}.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if int(data.get("schema_version", -1)) != GRASP_LIBRARY_SCHEMA_VERSION:
        return None
    if not isinstance(data.get("grasps"), list):
        return None
    return data


def write_grasp_library(data: dict[str, Any], *, root: str | Path | None = None) -> Path:
    root_path = Path(root) if root is not None else MOMANIP_GRASP_LIBRARY_ROOT
    root_path.mkdir(parents=True, exist_ok=True)
    path = root_path / f"{data['object_id']}.json"
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def validate_grasp_library(
    data: dict[str, Any],
    *,
    max_gripper_width: float = DEFAULT_MAX_GRIPPER_WIDTH,
) -> list[str]:
    errors: list[str] = []
    grasps = data.get("grasps")
    if not isinstance(grasps, list) or not grasps:
        return ["missing grasps"]
    for index, grasp in enumerate(grasps):
        prefix = f"grasps[{index}]"
        pos = _safe_float_tuple(grasp.get("target_pos_local"))
        quat = _safe_float_tuple(grasp.get("target_quat_xyzw_local"), length=4)
        if pos is None:
            errors.append(f"{prefix}: invalid target_pos_local")
        if quat is None:
            errors.append(f"{prefix}: invalid target_quat_xyzw_local")
            continue
        quat_arr = np.asarray(quat, dtype=float)
        norm = float(np.linalg.norm(quat_arr))
        if abs(norm - 1.0) > 1e-5:
            errors.append(f"{prefix}: quaternion norm {norm:.6f}")
            continue
        rot = quat_to_matrix(quat_arr)
        ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3)))
        if ortho_err > 1e-5:
            errors.append(f"{prefix}: rotation orthonormal error {ortho_err:.6g}")
        if float(rot[:, 0][2]) > 0.25 and grasp.get("family") == "top_down":
            errors.append(f"{prefix}: top_down approach points upward")
        width = grasp.get("required_width")
        if not isinstance(width, (int, float)) or float(width) <= 0.0:
            errors.append(f"{prefix}: invalid required_width")
        if isinstance(width, (int, float)) and float(width) > max_gripper_width:
            # This is not a schema error; keep it out of hard errors. Runtime filters it.
            pass
    return errors


def transform_candidate_to_world(
    candidate: dict[str, Any],
    *,
    body_pos_world: np.ndarray,
    body_quat_xyzw: np.ndarray,
    local_position_offset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    local_pos = np.asarray(candidate["target_pos_local"], dtype=float)
    if local_position_offset is not None:
        local_pos = local_pos + np.asarray(local_position_offset, dtype=float)
    local_quat = np.asarray(candidate["target_quat_xyzw_local"], dtype=float)
    body_pose = make_transform(body_pos_world, quat_to_matrix(body_quat_xyzw))
    local_pose = make_transform(local_pos, quat_to_matrix(local_quat))
    world_pose = body_pose @ local_pose
    return world_pose[:3, 3].copy(), np.asarray(
        matrix_to_quat(world_pose[:3, :3]),
        dtype=float,
    )


def _resolve_grasp_visual_mesh_path(library: dict[str, Any]) -> Path | None:
    """Resolve the normalized visual mesh without trusting cached absolute paths."""
    candidates: list[Path] = []
    bundle = configured_bundle()
    if bundle is not None:
        object_id = library.get("object_id") or "pickandplace_" + str(library.get("asset_name", ""))
        bundle.record("objects", object_id)
        mesh = bundle.path(Path("objects") / object_id / "physics/obj/normalized.obj")
        return mesh if mesh.is_file() else None
    asset_root = library.get("asset_root")
    if asset_root:
        candidates.append(
            Path(str(asset_root)) / "model" / "obj" / "normalized.obj"
        )
    asset_config_path = library.get("asset_config_path")
    if asset_config_path:
        candidates.append(
            Path(str(asset_config_path)).parent / "model" / "obj" / "normalized.obj"
        )
    asset_name = str(library.get("asset_name") or "").strip()
    if asset_name:
        candidates.append(
            STORAGE_ROOT
            / "Assets_PickandPlace"
            / asset_name
            / "simready_asset"
            / "model"
            / "obj"
            / "normalized.obj"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


@lru_cache(maxsize=512)
def _xy_cross_section_metrics(mesh_path: str) -> dict[str, float] | None:
    """Measure how closely the visual mesh's XY convex hull resembles a circle."""
    try:
        loaded = trimesh.load(mesh_path, force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            meshes = [
                geometry
                for geometry in loaded.dump()
                if isinstance(geometry, trimesh.Trimesh)
            ]
            if not meshes:
                return None
            loaded = trimesh.util.concatenate(meshes)
        if not isinstance(loaded, trimesh.Trimesh):
            return None
        points = np.asarray(loaded.vertices, dtype=float)[:, :2]
        if points.shape[0] < 3 or not np.all(np.isfinite(points)):
            return None
        hull = ConvexHull(points)
        polygon = points[np.asarray(hull.vertices, dtype=int)]
        shifted = np.roll(polygon, -1, axis=0)
        cross = polygon[:, 0] * shifted[:, 1] - shifted[:, 0] * polygon[:, 1]
        signed_area = 0.5 * float(np.sum(cross))
        area = abs(signed_area)
        perimeter = float(
            np.sum(np.linalg.norm(shifted - polygon, axis=1))
        )
        if area <= 1e-12 or perimeter <= 1e-9 or abs(signed_area) <= 1e-12:
            return None
        centroid = np.array(
            [
                np.sum((polygon[:, 0] + shifted[:, 0]) * cross),
                np.sum((polygon[:, 1] + shifted[:, 1]) * cross),
            ],
            dtype=float,
        ) / (6.0 * signed_area)
        radii = np.linalg.norm(polygon - centroid, axis=1)
        mean_radius = float(np.mean(radii))
        if mean_radius <= 1e-9:
            return None
        return {
            "circularity": float(4.0 * np.pi * area / (perimeter * perimeter)),
            "radial_cv": float(np.std(radii) / mean_radius),
        }
    except (OSError, ValueError, TypeError, QhullError):
        return None


@lru_cache(maxsize=512)
def _round_body_sections(mesh_path: str) -> dict[str, Any] | None:
    """Verify the graspable body independently of protruding lids or pull tabs.

    Multiple coaxial circular sections are required. A round cap on a square
    bottle, or circular labels on a box, cannot authorize a radial grasp.
    """
    try:
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            return None
        triangles = np.asarray(mesh.triangles, dtype=float)
        z_low, z_high = mesh.bounds[:, 2]
        sections = []
        for fraction in (0.35, 0.50, 0.65, 0.72):
            height = z_low + fraction * (z_high - z_low)
            crossings = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = triangles[:, i], triangles[:, j]
                mask = (np.minimum(a[:, 2], b[:, 2]) < height) & (
                    np.maximum(a[:, 2], b[:, 2]) >= height
                )
                a, b = a[mask], b[mask]
                t = (height - a[:, 2]) / (b[:, 2] - a[:, 2])
                crossings.append((a + (b - a) * t[:, None])[:, :2])
            points = np.concatenate(crossings)
            polygon = points[ConvexHull(points).vertices]
            shifted = np.roll(polygon, -1, axis=0)
            cross = polygon[:, 0] * shifted[:, 1] - shifted[:, 0] * polygon[:, 1]
            area = float(np.sum(cross)) / 2
            perimeter = float(np.linalg.norm(shifted - polygon, axis=1).sum())
            center = np.sum((polygon + shifted) * cross[:, None], axis=0) / (6 * area)
            radii = np.linalg.norm(polygon - center, axis=1)
            extent = np.ptp(polygon, axis=0)
            circularity = 4 * np.pi * abs(area) / perimeter**2
            radial_cv = float(radii.std() / radii.mean())
            if not (circularity >= 0.985 and radial_cv <= 0.025
                    and extent.max() / extent.min() <= 1.05):
                return None
            sections.append(dict(height_fraction=fraction, height_m=float(height),
                                 center_xy_m=center.tolist(),
                                 circularity=float(circularity), radial_cv=radial_cv,
                                 diameter_m=float(extent.max())))
        centers = np.array([row["center_xy_m"] for row in sections])
        if np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=1)) > 0.002:
            return None
        return dict(sections=sections, center_xy_m=sections[-1]["center_xy_m"])
    except (OSError, ValueError, TypeError, QhullError):
        return None


@lru_cache(maxsize=512)
def _bottle_body_bands(mesh_path: str):
    """Measure width variation across a full 22 mm pad-height band."""
    try:
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        triangles = np.asarray(mesh.triangles)
        low, high = mesh.bounds[:, 2]
        bands = []
        for fraction in sorted(set([.58, .70, *np.linspace(.30, .80, 21)])):
            height = low + fraction * (high - low)
            widths = []
            for z in height + np.array([-.011, -.0055, 0., .0055, .011]):
                pieces = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    a, b = triangles[:, i], triangles[:, j]
                    mask = (np.minimum(a[:, 2], b[:, 2]) < z) & (np.maximum(a[:, 2], b[:, 2]) >= z)
                    a, b = a[mask], b[mask]
                    t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
                    pieces.append((a + (b - a) * t[:, None])[:, :2])
                points = np.concatenate(pieces)
                if len(points) < 3:
                    break
                widths.append(np.ptp(points, axis=0))
            if len(widths) != 5:
                continue
            widths = np.array(widths)
            variation = float(np.max(np.ptp(widths, axis=0) / np.maximum(widths[2], 1e-6)))
            bands.append(dict(height_m=float(height), relative_width_variation=variation,
                              stable=bool(variation <= .05 and np.min(widths) >= .006)))
        return bands
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def bottle_body_height_candidates(library, candidates):
    """Replace shoulder/neck-transition anchors with verified body-height bands.

    Preserve already stable templates and missing-mesh behavior. Full collision,
    support clearance and IK checks still run on every generated candidate.
    """
    if library.get("grasp_profile") != "tall_container":
        return candidates
    labels = [str(label).lower() for label in library.get("fuzzy_names", ())]
    if not any("bottle" in label for label in labels):
        return candidates
    path = _resolve_grasp_visual_mesh_path(library)
    bands = _bottle_body_bands(str(path)) if path else []
    if not bands:
        return candidates
    output = []
    for candidate in candidates:
        height = candidate["target_pos_local"][2]
        original = min(bands, key=lambda band: abs(band["height_m"] - height))
        # Only diagnose a measured template height, not an extrapolated band.
        if abs(original["height_m"] - height) > .002 or original["stable"]:
            output.append(candidate)
            continue
        stable = sorted((band for band in bands if band["stable"]),
                        key=lambda band: abs(band["height_m"] - height))[:3]
        # This is a proposal improvement, not a new asset eligibility gate.
        # Continuously tapered bottles still need the existing region checks.
        if not stable:
            output.append(candidate)
            continue
        for index, band in enumerate(stable):
            updated = dict(candidate)
            updated["target_pos_local"] = [*candidate["target_pos_local"][:2], band["height_m"]]
            updated["id"] = candidate["id"] + f"_body_h{band['height_m'] * 1000:.1f}"
            updated["score"] = float(candidate["score"]) - index * .01
            updated["body_height_selection"] = dict(band, original_height_m=height,
                original_relative_width_variation=original["relative_width_variation"])
            output.append(updated)
    return output


def is_mesh_verified_round(library: dict[str, Any]) -> bool:
    """Require actual circular geometry; equal box extents/labels are insufficient."""
    dimensions = _safe_float_tuple(library.get("dimensions"))
    if dimensions is None or min(dimensions[:2]) <= 0:
        return False
    aspect = max(dimensions[:2]) / min(dimensions[:2])
    if aspect > 1.20:
        return False
    path = _resolve_grasp_visual_mesh_path(library)
    metrics = _xy_cross_section_metrics(str(path)) if path is not None else None
    if (aspect <= 1.05 and metrics and metrics["circularity"] >= 0.985
            and metrics["radial_cv"] <= 0.025):
        return True
    return bool(path is not None and _round_body_sections(str(path)) is not None)


def make_robot_relative_round_side_candidate(
    library: dict[str, Any], *, body_quat_xyzw: np.ndarray,
    base_quat_xyzw: np.ndarray, yaw_deg: float,
) -> dict[str, Any] | None:
    from .round_grasp import ROUND_TAG

    if not is_mesh_verified_round(library):
        return None
    # Side grasps assume the symmetry axis is vertical, not a fallen bottle.
    if float(quat_to_matrix(body_quat_xyzw)[2, 2]) < np.cos(np.deg2rad(5.0)):
        return None
    base_rot = quat_to_matrix(base_quat_xyzw)
    yaw = np.arctan2(base_rot[1, 0], base_rot[0, 0]) + np.deg2rad(yaw_deg)
    # Mesh symmetry is authoritative. Chip cylinders can be labelled tall_box,
    # while short beverage cans may have only top-down templates in old caches.
    # Normalize the template profile without modifying the cached library.
    template_library = library
    profile = str(library.get("grasp_profile", ""))
    side_templates = [item for item in library.get("grasps", [])
                      if item.get("family") == "side"]
    if (profile not in {"tall_container", "boxy_packaging", "generic_object"}
            or (profile == "tall_container" and not side_templates)):
        template_library = dict(library)
        template_library["grasp_profile"] = (
            "tall_container" if side_templates else "generic_object"
        )
        template_library["grasps"] = [
            dict(item, grasp_profile=template_library["grasp_profile"])
            for item in library.get("grasps", [])
        ]
    candidate = make_mesh_classified_access_aligned_cylinder_side_candidate(
        template_library, body_quat_xyzw=body_quat_xyzw,
        accessible_side_world_xy=-np.array([np.cos(yaw), np.sin(yaw)]),
        robot_right_bias_deg=0.0, score_bonus=0.0,
    )
    if candidate is None:
        return None
    path = _resolve_grasp_visual_mesh_path(library)
    metrics = _xy_cross_section_metrics(str(path)) if path is not None else None
    aspect = max(library["dimensions"][:2]) / min(library["dimensions"][:2])
    if not (aspect <= 1.05 and metrics and metrics["circularity"] >= 0.985
            and metrics["radial_cv"] <= 0.025):
        body = _round_body_sections(str(path)) if path is not None else None
        if body is None:
            return None
        # A lid tab shifts the bounding-box center away from the cup's axis.
        candidate["target_pos_local"] = [*body["center_xy_m"], candidate["target_pos_local"][2]]
        candidate["round_body_sections"] = body
    if profile == "tall_container":
        # A top-down template is only a source of dimensions/height. Keep the
        # can's cylinder profile and its existing support-clearance contract.
        candidate["grasp_profile"] = profile
    if "squat_round_cylinder" in candidate.get("tags", []):
        # Reuse the established low-tabletop clearance gate for short round
        # tubs/cups; full gripper/support collision checks remain mandatory.
        candidate["tags"] = [*candidate["tags"], "low_tabletop_side"]
    candidate["id"] = "side_robot_relative_round"
    candidate["score"] = 1.46
    candidate["required_width"] = float(max(library["dimensions"][:2])) + float(
        (library.get("generation") or {}).get("width_margin", DEFAULT_WIDTH_MARGIN)
    )
    candidate["tags"] = [tag for tag in candidate["tags"]
                         if tag not in {"preferred_open_narrow", "runtime_access_aligned"}] + [ROUND_TAG]
    return candidate


def make_access_aligned_cylinder_side_candidate(
    library: dict[str, Any],
    *,
    body_quat_xyzw: np.ndarray,
    accessible_side_world_xy: np.ndarray,
    max_xy_aspect: float = 1.20,
    score_bonus: float = 0.12,
    robot_right_bias_deg: float = 0.0,
) -> dict[str, Any] | None:
    """Create the established v0 radial side grasp for a tall cylinder."""

    if str(library.get("grasp_profile", "")) != "tall_container":
        return None
    dimensions = _safe_float_tuple(library.get("dimensions"))
    if dimensions is None:
        return None
    min_xy = min(float(dimensions[0]), float(dimensions[1]))
    max_xy = max(float(dimensions[0]), float(dimensions[1]))
    if min_xy <= 1e-6 or max_xy / min_xy > max(1.0, float(max_xy_aspect)):
        return None

    labels = {
        str(value).strip().lower()
        for value in (
            *(library.get("semantic_categories") or ()),
            *(library.get("fuzzy_names") or ()),
        )
        if str(value).strip()
    }
    labels_join = " ".join(sorted(labels))
    cylinder_like = bool(
        labels
        & {
            "beverage",
            "beverage_container",
            "bottle",
            "can",
            "cylinder",
            "cylindrical",
            "drink",
        }
        or any(token in labels_join for token in ("bottle", "cylind", "drink can"))
    )
    if not cylinder_like:
        return None

    accessible_xy = np.asarray(accessible_side_world_xy, dtype=float).reshape(-1)
    if accessible_xy.size < 2:
        return None
    accessible_xy = accessible_xy[:2]
    norm = float(np.linalg.norm(accessible_xy))
    if norm <= 1e-6:
        return None
    accessible_xy /= norm

    bias_rad = float(np.deg2rad(robot_right_bias_deg))
    if abs(bias_rad) > 1e-9:
        c = float(np.cos(bias_rad))
        s = float(np.sin(bias_rad))
        accessible_xy = np.array(
            [
                c * accessible_xy[0] - s * accessible_xy[1],
                s * accessible_xy[0] + c * accessible_xy[1],
            ],
            dtype=float,
        )

    templates = [
        candidate
        for candidate in library.get("grasps", [])
        if isinstance(candidate, dict)
        and candidate.get("family") == "side"
        and candidate.get("grasp_profile") == "tall_container"
    ]
    if not templates:
        return None
    template = min(
        templates,
        key=lambda candidate: (
            float(candidate.get("required_width", float("inf"))),
            -float(candidate.get("score", 0.0)),
            str(candidate.get("id", "")),
        ),
    )

    tcp_x_world = np.array(
        [-accessible_xy[0], -accessible_xy[1], 0.0],
        dtype=float,
    )
    tcp_z_world = np.array([0.0, 0.0, 1.0], dtype=float)
    tcp_y_world = _normalize(np.cross(tcp_z_world, tcp_x_world))
    world_rotation = np.column_stack([tcp_x_world, tcp_y_world, tcp_z_world])
    body_rotation = quat_to_matrix(np.asarray(body_quat_xyzw, dtype=float))
    local_rotation = body_rotation.T @ world_rotation

    candidate = dict(template)
    candidate["id"] = "side_radial_accessible"
    candidate["target_quat_xyzw_local"] = [
        float(value) for value in matrix_to_quat(local_rotation)
    ]
    candidate["approach_axis_local"] = [
        float(value) for value in local_rotation[:, 0]
    ]
    candidate["open_axis_local"] = [
        float(value) for value in local_rotation[:, 1]
    ]
    candidate["tcp_z_axis_local_z"] = float(local_rotation[2, 2])
    candidate["pitch_rad"] = 0.0
    candidate["access_aligned_robot_right_bias_deg"] = float(
        robot_right_bias_deg
    )
    candidate["preferred_pitch_abs_deg"] = 0.0
    candidate["score"] = max(
        float(item.get("score", 0.0)) for item in templates
    ) + max(0.0, float(score_bonus))
    candidate["tags"] = list(
        dict.fromkeys(
            [
                *(template.get("tags") or ()),
                "runtime_access_aligned",
                "rotationally_symmetric_side",
            ]
        )
    )
    return candidate


def make_mesh_classified_access_aligned_cylinder_side_candidate(
    library: dict[str, Any],
    *,
    body_quat_xyzw: np.ndarray,
    accessible_side_world_xy: np.ndarray,
    max_xy_aspect: float = 1.20,
    score_bonus: float = 0.12,
    robot_right_bias_deg: float = 0.0,
    min_xy_circularity: float = 0.985,
    max_xy_radial_cv: float = 0.025,
) -> dict[str, Any] | None:
    """Create an upright cylinder side grasp facing the accessible side.

    Generated grasp libraries use four object-local cardinal side directions.
    That discretization is unnecessary for a rotationally symmetric bottle,
    can, or squat cup and can rotate the wrist/base as much as 45 degrees away
    from the most direct approach. This runtime candidate points TCP +X from
    the accessible side toward the object, keeps TCP +Z vertical, and gives the
    right wrist a stable, human-like upright side-grasp orientation.
    """
    grasp_profile = str(library.get("grasp_profile", ""))
    squat_round_profile = grasp_profile in {
        "boxy_packaging",
        "generic_object",
    }
    if grasp_profile != "tall_container" and not squat_round_profile:
        return None
    dimensions = _safe_float_tuple(library.get("dimensions"))
    if dimensions is None:
        return None
    min_xy = min(float(dimensions[0]), float(dimensions[1]))
    max_xy = max(float(dimensions[0]), float(dimensions[1]))
    if min_xy <= 1e-6 or max_xy / min_xy > max(1.0, float(max_xy_aspect)):
        return None

    mesh_path = _resolve_grasp_visual_mesh_path(library)
    cross_section = (
        _xy_cross_section_metrics(str(mesh_path)) if mesh_path is not None else None
    )
    if cross_section is not None:
        # Near-square bottles often have almost equal metadata dimensions and
        # generic ``bottle`` labels.  Only a genuinely round mesh may use an
        # arbitrary radial grasp; boxes must retain their object-cardinal face
        # grasps so the fingers stay parallel to a side face.
        cylinder_like = bool(
            cross_section["circularity"] >= float(min_xy_circularity)
            and cross_section["radial_cv"] <= float(max_xy_radial_cv)
        )
        classifier_source = "visual_mesh_xy_cross_section"
        if not cylinder_like:
            body = _round_body_sections(str(mesh_path))
            if body is not None:
                cylinder_like = True
                classifier_source = "visual_mesh_body_sections"
    elif grasp_profile == "tall_container":
        labels = {
            str(value).strip().lower()
            for value in (
                *(library.get("semantic_categories") or ()),
                *(library.get("fuzzy_names") or ()),
            )
            if str(value).strip()
        }
        labels_join = " ".join(sorted(labels))
        cylinder_like = bool(
            labels
            & {
                "beverage",
                "beverage_container",
                "bottle",
                "can",
                "cylinder",
                "cylindrical",
                "drink",
            }
            or any(
                token in labels_join for token in ("bottle", "cylind", "drink can")
            )
        )
        classifier_source = "semantic_fallback"
    else:
        # Squat cups frequently share generic food/packaging labels with square
        # tubs. Never authorize an arbitrary radial side grasp from semantics
        # alone; the visual footprint must actually be round.
        cylinder_like = False
        classifier_source = "visual_mesh_unavailable"
    if not cylinder_like:
        return None

    accessible_xy = np.asarray(accessible_side_world_xy, dtype=float).reshape(-1)
    if accessible_xy.size < 2:
        return None
    accessible_xy = accessible_xy[:2]
    norm = float(np.linalg.norm(accessible_xy))
    if norm <= 1e-6:
        return None
    accessible_xy /= norm

    # ``accessible_xy`` is approximately the robot-rear direction once the
    # base faces the target.  A perfectly radial pose leaves the right wrist
    # neutral only for a centered arm.  DESC's right shoulder is offset from
    # the chassis center, so rotate gripper -X slightly toward robot-right for
    # a more natural elbow/wrist posture.  Positive is the robot-right side in
    # the platform-access/base convention used by the pick planner.
    bias_rad = float(np.deg2rad(robot_right_bias_deg))
    if abs(bias_rad) > 1e-9:
        c = float(np.cos(bias_rad))
        s = float(np.sin(bias_rad))
        accessible_xy = np.array(
            [
                c * accessible_xy[0] - s * accessible_xy[1],
                s * accessible_xy[0] + c * accessible_xy[1],
            ],
            dtype=float,
        )

    templates = [
        candidate
        for candidate in library.get("grasps", [])
        if isinstance(candidate, dict)
        and candidate.get("family")
        == ("top_down" if squat_round_profile else "side")
        and (
            squat_round_profile
            or candidate.get("grasp_profile") == "tall_container"
        )
    ]
    if not templates:
        return None
    if squat_round_profile:
        template = max(
            templates,
            key=lambda candidate: (
                float(candidate.get("score", 0.0)),
                -float(candidate.get("required_width", float("inf"))),
                str(candidate.get("id", "")),
            ),
        )
    else:
        template = min(
            templates,
            key=lambda candidate: (
                float(candidate.get("required_width", float("inf"))),
                -float(candidate.get("score", 0.0)),
                str(candidate.get("id", "")),
            ),
        )

    tcp_x_world = np.array(
        [-accessible_xy[0], -accessible_xy[1], 0.0],
        dtype=float,
    )
    tcp_z_world = np.array([0.0, 0.0, 1.0], dtype=float)
    tcp_y_world = _normalize(np.cross(tcp_z_world, tcp_x_world))
    world_rotation = np.column_stack([tcp_x_world, tcp_y_world, tcp_z_world])
    body_rotation = quat_to_matrix(np.asarray(body_quat_xyzw, dtype=float))
    local_rotation = body_rotation.T @ world_rotation

    candidate = dict(template)
    candidate["id"] = "side_radial_accessible"
    candidate["family"] = "side"
    if squat_round_profile:
        center = _safe_float_tuple(library.get("geometry_center"))
        if center is None:
            return None
        height = float(dimensions[2])
        z_min = float(center[2]) - 0.5 * height
        z_max = float(center[2]) + 0.5 * height
        # Grasp the upper-middle cup wall: high enough to clear the support and
        # avoid the tapered narrow base, but below the lid/rim.
        target_z = _clip_z_inside_extent(
            z_min + 0.72 * height,
            z_min=z_min,
            z_max=z_max,
            height=height,
            lower_fraction=0.55,
            upper_margin=min(0.020, 0.18 * height),
        )
        candidate["target_pos_local"] = [
            float(center[0]),
            float(center[1]),
            float(target_z),
        ]
    candidate["target_quat_xyzw_local"] = [
        float(value) for value in matrix_to_quat(local_rotation)
    ]
    candidate["approach_axis_local"] = [
        float(value) for value in local_rotation[:, 0]
    ]
    candidate["open_axis_local"] = [
        float(value) for value in local_rotation[:, 1]
    ]
    candidate["tcp_z_axis_local_z"] = float(local_rotation[2, 2])
    candidate["pitch_rad"] = 0.0
    candidate["preferred_pitch_abs_deg"] = 0.0
    if squat_round_profile:
        width_margin = float(
            (library.get("generation") or {}).get(
                "width_margin",
                DEFAULT_WIDTH_MARGIN,
            )
        )
        # The radial yaw is independent of the object's metadata axes. Use the
        # larger XY extent so the pregrasp opening is safe for every yaw.
        candidate["required_width"] = float(max_xy + width_margin)
    candidate["access_aligned_robot_right_bias_deg"] = float(
        robot_right_bias_deg
    )
    candidate["cylinder_classifier_source"] = classifier_source
    if cross_section is not None:
        candidate["xy_cross_section_circularity"] = float(
            cross_section["circularity"]
        )
        candidate["xy_cross_section_radial_cv"] = float(
            cross_section["radial_cv"]
        )
    score_base = max(float(item.get("score", 0.0)) for item in templates)
    if squat_round_profile:
        all_library_scores = [
            float(item.get("score", 0.0))
            for item in library.get("grasps", [])
            if isinstance(item, dict)
        ]
        score_base = max([score_base, *all_library_scores])
    candidate["score"] = score_base + max(0.0, float(score_bonus)) + (
        0.10 if squat_round_profile else 0.0
    )
    if squat_round_profile:
        candidate["tags"] = [
            "side",
            "tabletop_side",
            "tcp_z_local_up",
            grasp_profile,
            str(library.get("shape_class", "boxy")),
            "runtime_access_aligned",
            "rotationally_symmetric_side",
            "squat_round_cylinder",
        ]
    else:
        candidate["tags"] = list(
            dict.fromkeys(
                [
                    *(template.get("tags") or ()),
                    "runtime_access_aligned",
                    "rotationally_symmetric_side",
                ]
            )
        )
    return candidate


def make_mesh_classified_access_aligned_cylinder_top_down_candidate(
    library: dict[str, Any],
    *,
    body_quat_xyzw: np.ndarray,
    accessible_side_world_xy: np.ndarray,
    max_xy_aspect: float = 1.20,
    score_bonus: float = 0.12,
    robot_right_bias_deg: float = 0.0,
    min_xy_circularity: float = 0.97,
    max_xy_radial_cv: float = 0.05,
) -> dict[str, Any] | None:
    """Align a round object's tilted top-down grasp with the robot.

    Short cups and cans may be classified as ``boxy_packaging`` or as a
    ``tall_container`` whose side target is too low to produce a library side
    grasp. Their generated top-down grasps use arbitrary object-cardinal yaws.
    For a visually round XY cross-section, retain the selected pitch, width and
    target point but rotate its yaw so gripper -X points toward the robot
    rear-right convention used by the cylinder side grasp.
    """

    if str(library.get("grasp_profile", "")) not in {
        "boxy_packaging",
        "generic_object",
        "tall_container",
    }:
        return None
    dimensions = _safe_float_tuple(library.get("dimensions"))
    if dimensions is None:
        return None
    min_xy = min(float(dimensions[0]), float(dimensions[1]))
    max_xy = max(float(dimensions[0]), float(dimensions[1]))
    if min_xy <= 1e-6 or max_xy / min_xy > max(1.0, float(max_xy_aspect)):
        return None

    mesh_path = _resolve_grasp_visual_mesh_path(library)
    cross_section = (
        _xy_cross_section_metrics(str(mesh_path)) if mesh_path is not None else None
    )
    # Unlike tall bottles, do not use semantic fallback here. A squat square
    # food container and a cup frequently share the same generic labels; only
    # the visual footprint can safely authorize arbitrary yaw.
    if cross_section is None or not (
        cross_section["circularity"] >= float(min_xy_circularity)
        and cross_section["radial_cv"] <= float(max_xy_radial_cv)
    ):
        return None

    desired_minus_x_xy = np.asarray(
        accessible_side_world_xy, dtype=float
    ).reshape(-1)
    if desired_minus_x_xy.size < 2:
        return None
    desired_minus_x_xy = desired_minus_x_xy[:2]
    norm = float(np.linalg.norm(desired_minus_x_xy))
    if norm <= 1e-6:
        return None
    desired_minus_x_xy /= norm
    bias_rad = float(np.deg2rad(robot_right_bias_deg))
    if abs(bias_rad) > 1e-9:
        c = float(np.cos(bias_rad))
        s = float(np.sin(bias_rad))
        desired_minus_x_xy = np.array(
            [
                c * desired_minus_x_xy[0] - s * desired_minus_x_xy[1],
                s * desired_minus_x_xy[0] + c * desired_minus_x_xy[1],
            ],
            dtype=float,
        )

    templates = [
        candidate
        for candidate in library.get("grasps", [])
        if isinstance(candidate, dict) and candidate.get("family") == "top_down"
    ]
    if not templates:
        return None
    template = max(
        templates,
        key=lambda candidate: (
            float(candidate.get("score", 0.0)),
            -float(candidate.get("required_width", float("inf"))),
            str(candidate.get("id", "")),
        ),
    )

    body_rotation = quat_to_matrix(np.asarray(body_quat_xyzw, dtype=float))
    template_local_rotation = quat_to_matrix(
        np.asarray(template["target_quat_xyzw_local"], dtype=float)
    )
    template_world_rotation = body_rotation @ template_local_rotation
    template_tcp_x_world = template_world_rotation[:, 0]
    horizontal_norm = float(np.linalg.norm(template_tcp_x_world[:2]))
    if horizontal_norm <= 1e-6:
        return None

    tcp_x_world = _normalize(
        np.array(
            [
                -horizontal_norm * float(desired_minus_x_xy[0]),
                -horizontal_norm * float(desired_minus_x_xy[1]),
                float(template_tcp_x_world[2]),
            ],
            dtype=float,
        )
    )
    tcp_y_world = _normalize(
        np.array(
            [
                float(desired_minus_x_xy[1]),
                -float(desired_minus_x_xy[0]),
                0.0,
            ],
            dtype=float,
        )
    )
    tcp_z_world = _normalize(np.cross(tcp_x_world, tcp_y_world))
    if float(tcp_z_world[2]) < 0.0:
        tcp_y_world = -tcp_y_world
        tcp_z_world = -tcp_z_world
    world_rotation = np.column_stack([tcp_x_world, tcp_y_world, tcp_z_world])
    local_rotation = body_rotation.T @ world_rotation

    candidate = dict(template)
    pitch_abs_deg = abs(float(np.degrees(float(template.get("pitch_rad", 0.0)))))
    candidate["id"] = (
        f"top_down_radial_accessible_pitch_{int(round(pitch_abs_deg))}"
    )
    candidate["target_quat_xyzw_local"] = [
        float(value) for value in matrix_to_quat(local_rotation)
    ]
    candidate["approach_axis_local"] = [
        float(value) for value in local_rotation[:, 0]
    ]
    candidate["open_axis_local"] = [
        float(value) for value in local_rotation[:, 1]
    ]
    candidate["tcp_z_axis_local_z"] = float(local_rotation[2, 2])
    candidate["access_aligned_robot_right_bias_deg"] = float(robot_right_bias_deg)
    candidate["cylinder_classifier_source"] = "visual_mesh_xy_cross_section"
    candidate["xy_cross_section_circularity"] = float(
        cross_section["circularity"]
    )
    candidate["xy_cross_section_radial_cv"] = float(cross_section["radial_cv"])
    candidate["score"] = float(template.get("score", 0.0)) + max(
        0.0, float(score_bonus)
    )
    candidate["tags"] = list(
        dict.fromkeys(
            [
                *(template.get("tags") or ()),
                "runtime_access_aligned",
                "rotationally_symmetric_top_down",
            ]
        )
    )
    return candidate
