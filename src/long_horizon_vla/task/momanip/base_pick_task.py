from __future__ import annotations

from collections.abc import Sequence

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

import numpy as np
from loguru import logger as loguru_logger
from long_horizon_vla.runtime.pick_geometry import LEFT_TIP, RIGHT_TIP, bilateral_contact, right_gripper_mask
from long_horizon_vla.runtime.task import EvaluationTask, PhysicsSnapshot

from long_horizon_vla.common.momanip_galbot_assets import (
    get_momanip_galbot_asset_profile,
)
from long_horizon_vla.solver import (
    invert_transform,
    make_transform,
    matrix_to_quat,
    quat_to_matrix,
)
from long_horizon_vla.task.common import (
    RIGHT_ARM_REST_POS_IN_BASE,
    FurnitureSurface,
    FurnitureSurfaceSampler,
)
from long_horizon_vla.task.common.navmesh_sampler import (
    _yaw_to_quat_xyzw as _yaw_to_quat_xyzw_arr,
)
from long_horizon_vla.task.common.navmesh_sampler import (
    _quat_xyzw_to_yaw,
)
from long_horizon_vla.task.momanip.reset_pose import COMPACT_ARM_JOINT_TARGETS
from long_horizon_vla.task.momanip.round_grasp import (
    COVERAGE_KEY, ROUND_TAG, RoundGraspYawCoverage, relative_approach_yaw,
)
from long_horizon_vla.runtime.contact_params import TargetContactParamManager
from long_horizon_vla.task.momanip.grasp_library import (
    DEFAULT_TCP_DEPTH,
    MOMANIP_GRASP_LIBRARY_ROOT,
    load_grasp_library,
    bottle_body_height_candidates,
    make_robot_relative_round_side_candidate,
    make_access_aligned_cylinder_side_candidate,
    make_mesh_classified_access_aligned_cylinder_side_candidate,
    make_mesh_classified_access_aligned_cylinder_top_down_candidate,
    transform_candidate_to_world,
)
from long_horizon_vla.task.momanip.scene_config import (
    MOMANIP_AIR_CON_REMOTE_PRIM_PATH,
    MOMANIP_NAVMESH_OBJ_PATH,
    MOMANIP_REMOTE_CONTROL_PRIM_PATH,
    mjcf_uses_single_axis_aligned_box_collision,
)
from long_horizon_vla.task.momanip.navmesh_sampler import MomanipNavmeshSampler
from long_horizon_vla.utils.snapshot_accessors import (
    find_joint_state,
    find_rigid_body_state,
    joint_position_map,
)

_MAX_GRIPPER_WIDTH = 0.125
# 机器人初始夹爪开合宽度。与 planner 的二值 open 状态保持一致。
_INIT_GRIPPER_WIDTH = _MAX_GRIPPER_WIDTH
_RIGHT_GRIPPER_CLOSED_WIDTH_THRESHOLD = 0.12
_RIGHT_GRIPPER_LEFT_FINGER_BODY = "right_gripper_l_finger_link"
_RIGHT_GRIPPER_RIGHT_FINGER_BODY = "right_gripper_r_finger_link"
_RIGHT_GRIPPER_CONTACT_TOKENS = (
    "right_gripper_",
    "right_gripper/",
)
_ROBOT_CONTACT_TOKENS = (
    "/World/robot",
    "omni_chassis",
    "right_arm_",
    "left_arm_",
    "right_gripper_",
    "left_gripper_",
    "leg_link",
    "head_link",
)
_MAX_UNRESOLVED_CONTACT_EXAMPLES = 8

# 底盘常态化 z（omni_chassis_base_link 的物理高度，set_world_pose 与 planner 共用）。
_CHASSIS_Z = get_momanip_galbot_asset_profile().chassis_z

# 圆形 footprint 半径（机器人合法性校验：中心为圆心、半径圆周点全在 navmesh 内）。
# 地面放置时用较保守的 0.8m；家具放置需贴近家具站立，navmesh 通常已挖掉家具占地，
# 0.5m 圆周几乎必然伸进家具空洞 → 采不到合法点 → 一直回退地面。收紧到 0.3m，
# 让机器人能在家具旁站住（底盘实际碰撞另由 planner 接触检测兜底）。
_FLOOR_FOOTPRINT_RADIUS = 0.8
_FURNITURE_FOOTPRINT_RADIUS = 0.3

# 地面放置模式标识。
_PLACEMENT_FLOOR = "floor"


def _yaw_to_quat_xyzw(yaw: float) -> list[float]:
    return _yaw_to_quat_xyzw_arr(yaw).tolist()


def _sample_position_in_sector(
    rng: np.random.Generator,
    center_xy: np.ndarray,
    yaw: float,
    radius_min: float,
    radius_max: float,
    half_angle: float,
    z: float,
) -> list[float]:
    """在以 center_xy 为中心、yaw 朝向的扇形区域内均匀采样一个位置。

    半径上做面积均匀（sqrt），角度上做线性均匀。
    """
    radius = float(np.sqrt(rng.uniform(radius_min**2, radius_max**2)))
    angle = yaw + float(rng.uniform(-half_angle, half_angle))
    return [
        float(center_xy[0] + radius * np.cos(angle)),
        float(center_xy[1] + radius * np.sin(angle)),
        float(z),
    ]


def _apply_init_joint_state(
    simulator: Any,
    robot_prim_path: str,
    joint_positions: dict[str, float],
) -> None:
    """通过 snapshot 改写机器人初始关节角（arm/leg/head），不含 chassis。"""
    snapshot = simulator.get_physics_snapshot()
    for use_target in (False, True):
        joint_state = find_joint_state(snapshot, robot_prim_path, use_target=use_target)
        if joint_state is None or joint_state.positions is None:
            continue
        positions = list(joint_state.positions)
        for idx, name in enumerate(joint_state.names):
            if name in joint_positions:
                positions[idx] = float(joint_positions[name])
        joint_state.positions = positions
    simulator.set_physics_snapshot(snapshot)


def _model_body_name(model: Any, body_id: int) -> str:
    body_id2name = getattr(model, "body_id2name", None)
    if callable(body_id2name):
        try:
            return str(body_id2name(int(body_id)) or "")
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
            pass
    mapping = getattr(model, "_body_id2name", None)
    if mapping is not None:
        try:
            return str(mapping[int(body_id)] or "")
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
            pass
    return ""


def _resolved_contact_participant(
    contact: Any,
    side: int,
    simulator: Any | None,
) -> tuple[str, str]:
    """Resolve one contact side through its nearest named body ancestor."""

    body_name = str(getattr(contact, f"body{side}_name", "") or "")
    if body_name:
        method = str(
            getattr(contact, f"body{side}_name_resolution", "")
            or "body_name"
        )
        return body_name, method

    geom_name = str(getattr(contact, f"geom{side}_name", "") or "")
    model = getattr(simulator, "model", None) if simulator is not None else None
    geom_id = getattr(contact, f"geom{side}_id", None)
    try:
        geom_id = int(geom_id)
        body_id = int(model.geom_bodyid[geom_id])
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
    ):
        return (geom_name, "geom_name") if geom_name else ("", "unresolved")

    seen: set[int] = set()
    while body_id not in seen:
        seen.add(body_id)
        name = _model_body_name(model, body_id)
        if name:
            method = "model_body_name" if len(seen) == 1 else "ancestor_body_name"
            return name, method
        try:
            parent_id = int(model.body_parentid[body_id])
        except (
            AttributeError,
            IndexError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
        ):
            break
        if parent_id == body_id:
            break
        body_id = parent_id
    return (geom_name, "geom_name") if geom_name else ("", "unresolved")


def _target_gripper_mask(contacts: list[Any], simulator: Any) -> int:
    """Collect right-hand contact bits from the simulator's target-only pairs."""
    mask = 0
    for contact in contacts:
        for side in (1, 2):
            name, _ = _resolved_contact_participant(contact, side, simulator)
            mask |= right_gripper_mask(name)
    return mask


def _contact_name_pair(
    contact: Any,
    simulator: Any | None = None,
) -> tuple[str, str] | None:
    """Extract the two contact participants across simulator API versions."""
    for first_attr, second_attr in (
        ("prim_path1", "prim_path2"),
        ("prim1", "prim2"),
        ("object1_prim_path", "object2_prim_path"),
        ("body1_name", "body2_name"),
        ("body1", "body2"),
    ):
        first = getattr(contact, first_attr, None)
        second = getattr(contact, second_attr, None)
        if first or second:
            pair = [str(first or ""), str(second or "")]
            break
    else:
        pair = ["", ""]
    for side in (1, 2):
        if not pair[side - 1]:
            pair[side - 1] = _resolved_contact_participant(
                contact,
                side,
                simulator,
            )[0]
    return (pair[0], pair[1]) if any(pair) else None


def _canonical_contact_pair(
    contact: Any,
    simulator: Any | None = None,
) -> tuple[str, str] | None:
    pair = _contact_name_pair(contact, simulator)
    return tuple(sorted(pair)) if pair is not None else None


def _contact_resolution_audit(
    contact: Any,
    simulator: Any | None,
) -> dict[str, Any]:
    participants = []
    for side in (1, 2):
        resolved_name, method = _resolved_contact_participant(
            contact,
            side,
            simulator,
        )
        participants.append(
            {
                "geom_id": getattr(contact, f"geom{side}_id", None),
                "direct_geom_name": (
                    str(getattr(contact, f"geom{side}_name", "") or "") or None
                ),
                "direct_body_name": (
                    str(
                        getattr(
                            contact,
                            f"direct_body{side}_name",
                            "",
                        )
                        or ""
                    )
                    or None
                ),
                "resolved_name": resolved_name or None,
                "resolution_method": method,
            }
        )
    return {"first": participants[0], "second": participants[1]}


def _is_robot_contact_name(name: str, robot_prim_path: str) -> bool:
    return bool(
        (robot_prim_path and name.startswith(robot_prim_path))
        or any(token in name for token in _ROBOT_CONTACT_TOKENS)
    )


def _is_right_gripper_contact_name(name: str) -> bool:
    return any(token in name for token in _RIGHT_GRIPPER_CONTACT_TOKENS)


def _is_target_contact_name(name: str, target_prim_path: str) -> bool:
    return bool(
        name
        and target_prim_path
        and (
            name == target_prim_path
            or name.startswith(f"{target_prim_path}/")
        )
    )


@dataclass
class MomanipBasePickTaskConfig:
    """MomanipBasePickTask 的可配置参数。"""

    seed: int | None = None
    max_steps: int = 800
    right_eef_prim_path: str = "/World/robot/right_gripper_tcp_link"
    navmesh_path: str | None = None  # None = 用 MOMANIP_NAVMESH_OBJ_PATH
    nav_obstacle_clearance: float = 0.05

    # 目标遥控器：机器人前方 0.35~0.65m，±90° 扇形（屁股后面不放）。
    target_radius_min: float = 0.35
    target_radius_max: float = 0.65
    target_yaw_half_angle: float = 1.5707963267948966  # 90°
    # 干扰遥控器：机器人前方 0.5~1.3m，前方半圆（±90°）；可达性不重要。
    distractor_radius_min: float = 0.5
    distractor_radius_max: float = 1.3
    distractor_yaw_half_angle: float = 1.5707963267948966  # 90°

    # 家具放置表面：AABB 自动查询；沙发坐面高度手动覆盖（AABB 顶是靠背顶）。
    furniture_surfaces: list[FurnitureSurface] = field(
        default_factory=lambda: [
            FurnitureSurface(
                prim_path="/World/KeTing_ShaFa_01_12",
                name="sofa",
                surface_z=0.42,
                # 沙发含靠背：仅在坐面采样并偏向前缘（座位朝茶几那侧），
                # 避免放到靠背上 / 物品看不到 / 机器人绕到沙发背后。
                seat_only=True,
                front_band_ratio=0.4,  # 靠前缘（茶几方向）但不贴边：太靠后够不到、太靠前会掉下沙发前缘
                front_ref_prim_path="/World/KeTing_ZhuoZi_01_3",  # 茶几方向=座位前缘
                # 沙发坐面左右内缩大些，远离扶手（与 place task 对齐，避免物品落到扶手上）。
                margin=0.22,
                # 手填扶手内侧 y 范围：坐面 geom y 跨整个沙发含扶手下方，
                # 限定到内侧后采样 y 不会落到两端扶手区（与 place task 对齐，同沙发 AABB）。
                seat_y_range=(2.47, 3.98),
            ),
            FurnitureSurface(
                prim_path="/World/KeTing_ZhuoZi_01_3",
                name="tea_table",
                # 桌面顶约 0.43（碰撞 mesh 顶 z≈0.434），手填以防 AABB 自动值偏低导致落桌下。
                surface_z=0.43,
                # 桌面单独多往里收，避免物体中心贴边、落稳时悬空掉落。
                margin=0.1,
                edge_band_width=0.18,
            ),
        ]
    )
    # 放置模式权重，顺序为 [地面扇形, *furniture_surfaces]。
    # 地面 60%、沙发 20%、茶几 20%（提高家具占比，多产出家具数据）。
    placement_weights: list[float] = field(
        default_factory=lambda: [0.6, 0.2, 0.2]
    )
    # 按放置模式切换 footprint 半径：地面 0.8m，家具 0.5m（家具旁窄空间需放宽）。
    floor_footprint_radius: float = _FLOOR_FOOTPRINT_RADIUS
    furniture_footprint_radius: float = _FURNITURE_FOOTPRINT_RADIUS
    # 目标放置可达性：目标 xy 距机器人中心 <= 该半径才接受，否则重采。
    max_target_reachable_radius: float = 0.8
    # 普通家具模式下，机器人在物品周围的采样环范围（保证可达）。
    furniture_robot_dist_min: float = 0.35
    furniture_robot_dist_max: float = 0.75
    # 有正面方向的家具（当前沙发）：机器人限制在正面 ±15°、0.38~0.6m 内。
    front_furniture_robot_dist_min: float = 0.38
    front_furniture_robot_dist_max: float = 0.75  # 和桌子距离差不多
    furniture_front_yaw_half_angle: float = 0.2617993877991494  # 15°
    max_placement_retries: int = 30
    furniture_surface_margin: float = 0.05
    # 底盘 y 离沙发两端扶手的距离（m，沿沙发长度方向）；采样后检查，不够重采。
    sofa_arm_clearance: float = 0.2

    # 物品统一从该高度自由落下（落稳后再读位姿），避免贴地放置。
    object_drop_z: float = 0.45
    # 家具放置：从家具表面上方该高度落下（保留表面 z，避免落到桌面以下/桌子下面）。
    furniture_drop_offset: float = 0.55
    # 物品下落朝向：非空调遥控器目标时，以该概率绕水平轴翻 180° 下落。
    object_flip_prob: float = 0.5
    # 放置后至少 step 多少步才开始判断物品是否落稳。
    settle_steps: int = 30
    # Full-pose observation window, independently of the minimum settle delay.
    # Native stability experiments use 40 steps to detect slow bottle tipping.
    target_pose_stable_steps: int = 10
    # 物品 z 相邻步变化小于该值视为静止；连续 stable_steps 步静止才算落稳。
    target_z_stable_tol: float = 1e-3
    target_z_stable_steps: int = 5
    # 抓取姿态：在基础姿态上绕 TCP y 轴随机旋转的角度范围（度，负值）。
    # 负值越大夹爪越朝下俯；当前 -45~-30° 适配低矮地面物品的俯抓。
    grasp_pitch_deg_min: float = -45.0
    grasp_pitch_deg_max: float = -30.0
    # 预生成 grasp library：优先使用 object-local 候选；全部筛掉时回退旧启发式。
    use_grasp_library: bool = True
    grasp_library_root: str = str(MOMANIP_GRASP_LIBRARY_ROOT)
    grasp_library_pitch_target_abs_deg: float = 45.0
    grasp_library_pitch_excess_start_deg: float = 60.0
    grasp_library_pitch_target_weight: float = 0.004
    grasp_library_pitch_excess_weight: float = 0.015
    grasp_library_tall_container_top_down_pitch_target_abs_deg: float | None = None
    grasp_library_tall_container_top_down_pitch_target_weight: float | None = None
    grasp_library_min_tcp_z_world_z: float = 0.08
    grasp_top_down_min_tcp_z_world_z: float = 0.25
    grasp_side_min_tcp_z_world_z: float = 0.08
    grasp_library_require_tcp_z_world_up: bool = True
    grasp_library_tcp_z_world_z_weight: float = 0.20
    grasp_library_accessible_alignment_weight: float = 0.25
    # Deprecated per-profile overrides, accepted only for saved-config loading.
    # All nonround profiles now use grasp_min_accessible_side_alignment.
    grasp_top_down_packaging_min_accessible_side_alignment: float | None = None
    grasp_top_down_boxy_min_accessible_side_alignment: float | None = None
    grasp_top_down_boxy_preferred_narrow_min_accessible_side_alignment: float | None = None
    grasp_side_boxy_preferred_narrow_min_accessible_side_alignment: float | None = None
    grasp_library_boxy_packaging_low_pitch_start_deg: float = 30.0
    grasp_library_boxy_packaging_low_pitch_weight: float = 0.0
    grasp_library_boxy_packaging_wide_top_down_width_threshold: float = 0.085
    grasp_library_boxy_packaging_wide_top_down_penalty: float = 0.25
    grasp_library_width_unsafe_penalty: float = 0.25
    # Optional experimental bias against side grasps that use a large gripper
    # opening. With the dynamic close width below, wide side grasps are often more
    # reliable than top-down for upright cartons and bottles, so default to 0.
    grasp_library_wide_side_width_threshold: float = 0.090
    grasp_library_wide_side_penalty: float = 0.0
    grasp_library_tall_container_side_penalty: float = 0.0
    grasp_library_narrow_tall_container_side_width_threshold: float = 0.065
    # Upright cylindrical bottles/cans should usually use a side grasp. An older
    # narrow-side penalty made small cylinders prefer top-down, which looks
    # unnatural and can pinch caps instead of the body.
    grasp_library_narrow_tall_container_side_penalty: float = 0.0
    grasp_library_tall_container_wide_top_down_width_threshold: float = 0.080
    grasp_library_tall_container_wide_top_down_penalty: float = 0.45
    # Mesh-verified round objects cover robot-relative TCP approach yaw 0..90.
    # This takes precedence over the legacy access-aligned option below.
    grasp_round_yaw_coverage_enabled: bool = True
    grasp_access_aligned_cylinder_side_enabled: bool = True
    grasp_access_aligned_cylinder_max_xy_aspect: float = 1.20
    grasp_access_aligned_cylinder_score_bonus: float = 0.12
    # The right arm is mounted off-center. Bias gripper -X toward robot-right
    # instead of using a visually stiff, perfectly radial cylinder grasp.
    grasp_access_aligned_cylinder_robot_right_bias_deg: float = 25.0
    # 筛选阈值。TCP x 是从 TCP 指向目标的接近轴；z 分量过大表示从桌下向上抓。
    # 右手 gripper 实际开合轴是 TCP y（不是 TCP z）。
    grasp_max_approach_z: float = 0.15
    grasp_tall_container_side_max_approach_z: float = 0.45
    grasp_max_gripper_width: float = _MAX_GRIPPER_WIDTH
    grasp_width_safety_margin: float = 0.003
    # Clamp legacy grasp libraries that still store tcp_depth=0.03. DESC gripper
    # fingertips are about 4.3cm in front of right_gripper_tcp_link when closing.
    grasp_min_tcp_depth: float = DEFAULT_TCP_DEPTH
    # Shared telemetry only; depth does not alter actions or quality gates yet.
    grasp_depth_observation_enabled: bool = True
    # Stage-2 candidate solver is explicitly selectable during acceptance.
    # Legacy remains for historical replay; unified never falls back to it.
    grasp_depth_strategy: str = "legacy"
    # Unified candidate goals must also pass measured execution acceptance.
    # False is an explicit stage-2 diagnostic/control, never an automatic retry.
    grasp_depth_execution_enabled: bool = True
    grasp_preclose_check_enabled: bool = True
    # Readiness only; postclose contact-region and quality limits stay fixed.
    grasp_preclose_position_tolerance_m: float = 0.020
    grasp_preclose_position_gate: str = "distance"
    # Experimental override for upright bottle/carton side grasps. Keep None for
    # the library/default value; useful when validating TCP depth against the
    # real gripper contact geometry.
    grasp_tall_container_side_tcp_depth: float | None = None
    # Existing grasp libraries place non-container tabletop side-grasp targets
    # only about 15mm inside the approached face. That can leave the fingertips
    # closing on the edge of long boxes. At runtime, deepen those near-surface
    # side targets while keeping the TCP outside the object.
    grasp_side_near_surface_target_inset: float = 0.032
    grasp_side_near_surface_min_tcp_outside: float = 0.006
    grasp_boxy_side_near_surface_target_inset: float = 0.070
    grasp_boxy_side_near_surface_min_tcp_outside: float = -0.030
    # Optional runtime z override for upright tall-container side grasps, as a
    # fraction of the observed world AABB height above the support surface.
    grasp_tall_container_side_target_height_fraction: float | None = None
    grasp_min_target_clearance: float = 0.002
    grasp_min_tcp_clearance: float = 0.025
    grasp_side_min_target_clearance: float = 0.075
    grasp_tall_container_side_min_target_clearance: float = 0.035
    grasp_low_tabletop_side_min_target_clearance: float = 0.045
    # Tall-container assets may settle on their side. In that pose, generated
    # side grasps can turn into vertical pinches against the table, which pass
    # simple target-height checks but collide with the support during pregrasp.
    grasp_lying_tall_container_side_max_open_axis_world_z: float = 0.35
    grasp_support_z_mismatch_tol: float = 0.015
    # 大倾角抓取时，TCP 在目标点后方的水平投影必须大致位于平台外侧/
    # 机器人侧；否则会随机到从桌子背面或侧后方斜插的闭合位姿。
    # cos(100 degrees): coarse access gate only; IK and swept collision follow.
    grasp_min_accessible_side_alignment: float = -0.1736481776669303
    grasp_min_accessible_side_horizontal: float = 0.05
    # 近垂直 top-down 抓取的水平接近分量很小，不用强制和平台外侧对齐。
    grasp_skip_accessible_alignment_top_down_pitch_abs_deg: float = 10.0
    # 家具/桌面 top-down 抓取时是否把库候选接触点从物体中心抬到上半部。
    # 只对低矮/长条包装默认开启；高瓶类继续用库内高度，避免抓到瓶口上方。
    furniture_top_down_adjust_target_z: bool = False
    furniture_top_down_adjust_profiles: Sequence[str] = (
        "long_packaging",
        "flat_packaging",
    )
    # 开启 furniture_top_down_adjust_target_z 时的抬高参数。
    furniture_top_down_grasp_min_target_clearance: float = 0.038
    furniture_top_down_grasp_height_fraction: float = 0.68
    furniture_top_down_grasp_top_margin: float = 0.004
    furniture_top_down_z_adjust_min_verticality: float = 0.65
    furniture_top_down_lying_tall_container_min_clearance: float = 0.055
    furniture_top_down_lying_tall_container_height_fraction: float = 0.82
    furniture_world_top_down_lying_tall_container_min_clearance: float = 0.045
    furniture_world_top_down_lying_tall_container_height_fraction: float = 0.58
    furniture_top_down_edge_bias_profiles: Sequence[str] = ()
    furniture_top_down_edge_bias_distance: float = 0.0
    # High-pitch tabletop top-down targets must be reachable by the gripper
    # body, not just the TCP. If the nominal TCP behind the target still lies
    # inside the object's horizontal OBB, bias toward the gripper's approach
    # edge without shifting along its closing axis. This prevents target points
    # outside the finger span when the robot is oblique to the grasp direction,
    # as well as poses whose target point is geometrically inside
    # a box/package where the gripper palm cannot actually fit.
    furniture_top_down_reachable_edge_bias: bool = True
    furniture_top_down_reachable_edge_bias_profiles: Sequence[str] = (
        "tall_box",
        "long_packaging",
        "boxy_packaging",
        "flat_packaging",
    )
    furniture_top_down_reachable_edge_bias_min_pitch_abs_deg: float = 30.0
    furniture_top_down_reachable_edge_bias_min_support_dist: float = 0.045
    furniture_top_down_reachable_edge_bias_outside_margin: float = 0.005
    furniture_top_down_reachable_edge_bias_min_target_inset: float = 0.008
    furniture_top_down_reachable_edge_bias_min: float = 0.015
    furniture_top_down_reachable_edge_bias_max: float = 0.09
    # The palm-clearance rule above is useful for large packaging, but it put a
    # 66 mm cube's contact point within 8 mm of the edge. Keep compact boxes
    # close to center; their palm can safely remain above/outside the object.
    furniture_top_down_compact_box_max_dimension: float = 0.08
    furniture_top_down_compact_box_max_bias: float = 0.010
    # 成功判定优先使用抓取时冻结的物体局部名义 TCP 点，
    # 而不是物体几何中心。长条/宽盒物体被正确夹住时，
    # 几何中心到 TCP 可能天然较远；中心距离仅作为 fallback。
    pick_grasp_nominal_tcp_threshold: float = 0.07
    pick_grasp_dist_threshold: float = 0.08
    pick_grasp_dist_threshold_margin: float = 0.04
    pick_grasp_dist_threshold_library_min: float = 0.095
    pick_grasp_dist_threshold_max: float = 0.16
    success_hold_steps: int = 10
    # 机器人初始夹爪宽度。
    init_gripper_width: float = _INIT_GRIPPER_WIDTH
    # 任务手回到腰间判定（底盘坐标系下与 rest 位置的距离容差）。
    right_eef_base_pos_target: tuple[float, float, float] = field(
        default_factory=lambda: tuple(RIGHT_ARM_REST_POS_IN_BASE)
    )
    right_eef_base_pos_tolerance: float = 0.05
    right_eef_rest_use_planned_target: bool = True
    # 成功结束前，右臂关节也必须接近 reset 初始角，避免 TCP 已到 rest 但
    # 冗余 IK 停在另一个关节构型。
    right_arm_reset_joint_tolerance: float = 0.08
    left_arm_reset_joint_tolerance: float = 0.08
    torso_reset_joint_tolerance: float = 0.02
    # Datagen hard quality gate based on contacts actually reported by MuJoCo.
    # It is enabled by the formal datagen specs, rather than for every ad-hoc
    # task construction, so diagnostic/evaluation callers may opt in explicitly.
    contact_quality_control_enabled: bool = False
    # Once the object center has risen this far from its settled support pose,
    # later object-scene contacts are accidental impacts rather than the original
    # support contact and invalidate the demonstration.
    contact_quality_object_lift_delta_m: float = 0.025


class MomanipBasePickTask(EvaluationTask):
    """Base pick task logic for momanip mobile manipulation.

    目标物体可放在地面扇形、沙发坐面或茶几桌面，且要求在机器人可达范围内；
    干扰物体放在地面远处前方，可达性不做要求。
    """

    name = "MomanipBasePickTask"

    REMOTE_PRIM_PATHS: ClassVar[list[str]] = [
        MOMANIP_AIR_CON_REMOTE_PRIM_PATH,
        MOMANIP_REMOTE_CONTROL_PRIM_PATH,
    ]

    # 机器人初始关节角。
    _INIT_JOINT_POSITIONS: ClassVar[dict[str, float]] = {
        "leg_joint1": 0.0,
        "leg_joint2": 0.0,
        "leg_joint3": 0.0,
        "leg_joint4": 0.0,
        "leg_joint5": 0.0,
        "head_joint1": 0.0,
        "head_joint2": 0.2617594599723816,
        **COMPACT_ARM_JOINT_TARGETS,
    }

    def __init__(
        self,
        config: MomanipBasePickTaskConfig | None = None,
        *,
        agent: Any = None,
    ) -> None:
        config = config or MomanipBasePickTaskConfig()
        super().__init__(
            metadata={
                "description": (
                    "pick up the target remote control from the floor, sofa, "
                    "or tea table in front of the robot and raise it above a "
                    "height threshold"
                ),
                "config": asdict(config),
            },
            agent=agent,
            seed=config.seed,
        )
        self.config = config
        # 不用 snapshot pool，机器人与物体的随机化全部在 reset 里做。
        self.initial_state_space = None
        self._within_tolerance_steps = 0
        self._target_prim_path: str = self.REMOTE_PRIM_PATHS[0]
        self._target_place_z: float = self.config.object_drop_z
        # 物体几何中心相对 body 原点的局部 offset（刚体常量，reset 时算一次）。
        # on_step 用 snapshot 的 body pose + offset 实时还原中心，不依赖 sim。
        self._target_center_offset_local: np.ndarray | None = None
        self._target_contact_params = TargetContactParamManager(
            self.REMOTE_PRIM_PATHS
        )
        self._grasp_library_cache: dict[str, dict[str, Any] | None] = {}
        self._quality_control_object_lifted = False

        navmesh_path = config.navmesh_path or MOMANIP_NAVMESH_OBJ_PATH
        self._navmesh_sampler = MomanipNavmeshSampler(
            navmesh_path,
            seed=config.seed,
            footprint_radius=config.floor_footprint_radius,
            obstacle_clearance=config.nav_obstacle_clearance,
        )
        self._furniture_sampler = FurnitureSurfaceSampler(config.furniture_surfaces)
        self._placement_modes: list[str] = (
            [_PLACEMENT_FLOOR] + [s.prim_path for s in config.furniture_surfaces]
        )
        # 模式 -> footprint 半径：地面用 floor 半径，家具用 furniture 半径。
        self._mode_footprint_radius: dict[str, float] = {
            _PLACEMENT_FLOOR: config.floor_footprint_radius,
            **{
                s.prim_path: config.furniture_footprint_radius
                for s in config.furniture_surfaces
            },
        }

    def _before_bind_surfaces(self, env: Any, simulator: Any) -> None:
        """Hook for task variants to adjust active surfaces before AABB binding."""
        return None

    def _place_additional_episode_entities(self, simulator: Any) -> None:
        """Hook for task variants that place more than the legacy target pair.

        The v0/v0.5 reset contract historically writes one target and at most one
        distractor.  Keeping this no-op hook in that contract lets newer tasks add
        episode-owned objects without copying the rest of the reset lifecycle.
        """
        return None

    def _before_apply_randomized_poses(
        self,
        env: Any,
        simulator: Any,
        *,
        distractor_prim_path: str | None,
    ) -> None:
        """Hook for task variants to activate selected dynamic assets."""
        return None

    # ------------------------------------------------------------------------ #
    #                                 lifecycle                                 #
    # ------------------------------------------------------------------------ #

    def reset(
        self,
        env,
        episode_id: str | None = None,
        *,
        seed: int | None = None,
        snapshot: PhysicsSnapshot | None = None,
    ) -> None:
        super().reset(env, episode_id=episode_id, seed=seed, snapshot=snapshot)
        self.task_info.clear()
        self._grasp_depth_observer = None
        self._grasp_execution_monitor = None
        self.task_info.pop("grasp_execution", None)
        self._within_tolerance_steps = 0
        self._prev_target_z: float | None = None
        self._target_z_stable_count: int = 0
        from .target_stability import TargetPoseWindow
        self._target_pose_window = TargetPoseWindow(samples=self.config.target_pose_stable_steps)
        self._quality_control_object_lifted = False
        self.task_info.update(
            {
                "success": False,
                "failure_reason": None,
                "base_nav_failed": False,
                "base_nav_failure_reason": None,
                "collision_failed": False,
                "collision_failure_phase": None,
                "collision_failure_pair": None,
                "collision_failure_robot_prim": None,
                "collision_failure_scene_prim": None,
                "object_fell_off_platform": False,
                "episode_exception": None,
                "quality_control_failed": False,
                "quality_control_failure_reason": None,
                "quality_control_failure_phase": None,
                "quality_control_failure_pair": None,
                "quality_control_object_lifted": False,
                "phase": "reset",
                "grasp_depth_strategy": self.config.grasp_depth_strategy,
                "grasp_depth_execution_enabled": self.config.grasp_depth_execution_enabled,
            }
        )

        simulator = env._require_simulator()
        # A supplied snapshot is already the complete episode initial state.
        # In particular, exact-reset evaluation must not run the expensive
        # random placement/nav-path sampler and then immediately overwrite its
        # result with that snapshot.
        if snapshot is not None:
            self._target_center_offset_local = (
                self._compute_target_center_offset_local(simulator)
            )
            env._latest_snapshot = simulator.get_physics_snapshot()
            return

        self._before_bind_surfaces(env, simulator)

        # 1. 绑定家具 AABB（reset 时家具可能因物理 settling 微动，每次重查）。
        self._furniture_sampler.bind_simulator(simulator)

        # 2. 集中随机化（全部用 self._rng，super().reset 已按 seed reseed）。
        (
            spawn_pose_7d,
            robot_yaw,
            target_pos,
            target_quat,
            placement_mode,
            distractor_prim_path,
            distractor_pos,
            distractor_quat,
        ) = self._do_randomize()
        self._before_apply_randomized_poses(
            env,
            simulator,
            distractor_prim_path=distractor_prim_path,
        )
        self._target_contact_params.apply_to_target(
            simulator, self._target_prim_path
        )

        # 底盘 z 常态化 0.03（覆盖 navmesh 采样自带的 world z）。
        spawn_pose_7d[2] = _CHASSIS_Z
        robot_xy = spawn_pose_7d[:2]

        # 3. 统一写入 simulator：机器人位姿、初始关节、夹爪、目标与干扰物位置。
        robot = simulator.get_robot(env.robot_prim_path)
        robot.set_world_pose(spawn_pose_7d)
        _apply_init_joint_state(
            simulator, env.robot_prim_path, self._INIT_JOINT_POSITIONS
        )
        robot.set_gripper_width("right_gripper", self.config.init_gripper_width)
        robot.set_gripper_width("left_gripper", 0.0)
        simulator.get_object(self._target_prim_path).set_world_pose(
            [*target_pos, *target_quat]
        )
        if (
            distractor_prim_path is not None
            and distractor_pos is not None
            and distractor_quat is not None
        ):
            simulator.get_object(distractor_prim_path).set_world_pose(
                [*distractor_pos, *distractor_quat]
            )
        self._place_additional_episode_entities(simulator)

        simulator.forward()
        # 物体几何中心相对 body 原点的局部 offset（刚体常量）。
        # 用世界 AABB 中心反解；对称物体（遥控器近似长方体）旋转不变、精确。
        self._target_center_offset_local = self._compute_target_center_offset_local(
            simulator
        )
        env._latest_snapshot = simulator.get_physics_snapshot()

        # 4. 写 task_info，供 planner / app 使用。
        #    target 的确切位置/姿态要等物品落稳（settle_steps 后）才读，
        #    reset 时只写占位与机器人/模式信息。
        self._target_place_z = self.config.object_drop_z
        self.task_info["target_prim_path"] = self._target_prim_path
        # metadata 标记本次抓的是黑色还是白色遥控器（空调遥控器为白）。
        target_color = (
            "white"
            if self._target_prim_path == MOMANIP_AIR_CON_REMOTE_PRIM_PATH
            else "black"
        )
        self.task_info["target_color"] = target_color
        self.metadata["description"] = f"pick up the {target_color} remote control"
        self.task_info["target_pos"] = target_pos  # 占位（drop_z），落稳后更新
        self.task_info["target_quat_xyzw"] = target_quat  # 物品朝向占位
        self.task_info["target_grasp_quat_xyzw"] = None  # 抓取姿态，settle 后填
        self.task_info["target_ready"] = False
        self.task_info["target_placement_mode"] = placement_mode
        # 支撑面 z（物体底部所在）：floor=地面 0；家具=表面 z（drop_z 去掉上方落差）。
        # 仅作调试信息；planner 抓取目标点使用落稳后的物体中心 target_pos。
        if placement_mode == _PLACEMENT_FLOOR:
            self.task_info["target_support_z"] = 0.0
        else:
            self.task_info["target_support_z"] = (
                float(target_pos[2]) - self.config.furniture_drop_offset
            )
        self.task_info["distractor_prim_path"] = distractor_prim_path
        self.task_info["distractor_pos"] = distractor_pos
        self.task_info["robot_spawn_xy"] = robot_xy.tolist()
        self.task_info["robot_yaw"] = robot_yaw

    def _do_randomize(
        self,
    ) -> tuple[
        np.ndarray,  # spawn_pose_7d
        float,  # robot_yaw
        list[float],  # target_pos (drop_z)
        list[float],  # target_quat_xyzw
        str,  # placement_mode
        str | None,  # distractor_prim_path
        list[float] | None,  # distractor_pos
        list[float] | None,  # distractor_quat_xyzw
    ]:
        """集中执行所有初始随机化（目标选择、底盘/物品/干扰物位姿）。

        全部用 self._rng（super().reset 已按 seed reseed），便于 seed 复现与单测。
        纯计算，不写 simulator；返回值由 reset 统一写入。
        """
        # 随机选择目标遥控器，另一个作为干扰物。
        target_idx = int(self._rng.integers(0, len(self.REMOTE_PRIM_PATHS)))
        self._target_prim_path = self.REMOTE_PRIM_PATHS[target_idx]
        distractor_prim_path = self.REMOTE_PRIM_PATHS[1 - target_idx]

        # 采样机器人位姿与目标位置（先按权重选放置模式 → 采机器人 → 采目标 →
        # 可达性校验；任一步不达标整体重采，全失败 fallback 地面）。
        spawn_pose_7d, robot_yaw, target_pos, placement_mode = (
            self._sample_robot_and_target()
        )
        robot_xy = spawn_pose_7d[:2]
        # 地面：统一从 object_drop_z 自由落下；家具：从表面上方 furniture_drop_offset
        # 落下（保留 sampler 给的 surface_z，否则会被 0.45 覆盖、低于桌面而落到桌子下面）。
        if placement_mode == _PLACEMENT_FLOOR:
            drop_z = self.config.object_drop_z
        else:
            drop_z = float(target_pos[2]) + self.config.furniture_drop_offset
        target_pos = [target_pos[0], target_pos[1], drop_z]
        # 随机 yaw；一定概率绕水平 x 轴翻 180°（物体 -z 朝上 = 背面朝上）下落，增加多样性。
        target_quat = _yaw_to_quat_xyzw(float(self._rng.uniform(-np.pi, np.pi)))
        # 空调遥控器目标物保持 z 轴朝上（仅 yaw），禁止背面朝下扔。
        if (
            self._target_prim_path != MOMANIP_AIR_CON_REMOTE_PRIM_PATH
            and float(self._rng.random()) < self.config.object_flip_prob
        ):
            r_yaw = quat_to_matrix(np.asarray(target_quat, dtype=float))
            r_flip = np.diag([1.0, -1.0, -1.0])  # 绕 x 翻 180°
            target_quat = list(matrix_to_quat(r_yaw @ r_flip))

        # 干扰遥控器（地面前方 0.9~3.0m，可达性不重要；也从 drop_z 落下）。
        distractor_pos = _sample_position_in_sector(
            self._rng,
            robot_xy,
            robot_yaw,
            self.config.distractor_radius_min,
            self.config.distractor_radius_max,
            self.config.distractor_yaw_half_angle,
            self.config.object_drop_z,
        )
        distractor_quat = _yaw_to_quat_xyzw(
            float(self._rng.uniform(-np.pi, np.pi))
        )
        return (
            spawn_pose_7d,
            robot_yaw,
            target_pos,
            target_quat,
            placement_mode,
            distractor_prim_path,
            distractor_pos,
            distractor_quat,
        )

    def on_step(
        self,
        obs: dict[str, Any],
        info: dict[str, Any],
        *,
        action: Any = None,
        reward: float | None = None,
        terminated: bool | None = None,
        truncated: bool | None = None,
    ) -> tuple[float, bool, bool]:
        _ = (action, reward, terminated, truncated)
        # Early exits must never reuse the previous step's contact evidence.
        self.task_info["right_gripper_target_contact"] = False
        self.task_info["bilateral_gripper_target_contact"] = False
        self.task_info["bilateral_finger_target_contact"] = False
        if self.task_info.get("self_collision_failed", False):
            self.task_info["success"] = False
            return -1.0, False, True
        snapshot = obs.get("snapshot") if isinstance(obs, dict) else None
        if snapshot is None:
            return 0.0, False, self.step_count >= self.config.max_steps

        # planner 碰撞失败：底盘后退/旋转撞到环境 mesh 时，planner 置
        # _collision_failed。碰撞是失败，terminated=False（terminated 只表示整体成功），
        # 用 truncated=True 结束本回合（reward=-1）。
        if self.agent is not None and getattr(
            self.agent, "_collision_failed", False
        ):
            self.task_info["collision_failed"] = True
            return -1.0, False, True

        if self.agent is not None and getattr(
            self.agent, "_planning_failed", False
        ):
            reason = str(
                getattr(self.agent, "_planning_failure_reason", None)
                or "empty_plan"
            )
            self.task_info["planning_failed"] = True
            self.task_info["planning_failure_reason"] = reason
            self.task_info["failure_reason"] = f"planning_failed:{reason}"
            return -1.0, False, True

        # 跟踪物品位姿；落稳后（z 稳定）冻结 target 并计算抓取姿态。
        self._update_grasp_target(snapshot, info)

        phase = None
        if action is not None:
            metadata = getattr(action, "metadata", None)
            if isinstance(metadata, dict):
                phase = metadata.get("phase")
        if phase is not None:
            self.task_info["phase"] = str(phase)
        request = self.task_info.get(COVERAGE_KEY)
        if isinstance(request, dict) and phase == "gripper_close":
            tcp_state = find_rigid_body_state(snapshot, str(self.config.right_eef_prim_path))
            if tcp_state is not None and info.get("robot_world_pose") is not None:
                self.task_info[COVERAGE_KEY] = dict(
                    request, measured_yaw_deg=relative_approach_yaw(
                        tcp_state.orientation, info["robot_world_pose"][1]),
                    measurement_phase="gripper_close",
                )
        from .grasp_depth import observe_runtime

        observe_runtime(self, info, str(phase or "unknown"))
        from .grasp_execution import after_step as check_execution

        execution_failure = check_execution(self, info, str(phase or "unknown"))
        if execution_failure:
            self.task_info.update(
                success=False, quality_control_failed=True,
                quality_control_failure_reason="grasp_execution:" + execution_failure,
                quality_control_failure_phase=str(phase or "unknown"),
                failure_reason="grasp_execution:" + execution_failure,
            )
            return -1.0, False, True
        quality_failure = self._actual_contact_quality_failure(
            snapshot=snapshot,
            info=info,
            phase=str(phase or "unknown"),
        )
        if quality_failure is not None:
            reason, pair = quality_failure
            self.task_info["quality_control_failed"] = True
            self.task_info["quality_control_failure_reason"] = reason
            self.task_info["quality_control_failure_phase"] = str(
                phase or "unknown"
            )
            self.task_info["quality_control_failure_pair"] = list(pair)
            self.task_info["failure_reason"] = f"quality_control:{reason}"
            return -1.0, False, True

        # Data generation uses proximity. The closed-loop task additionally
        # checks target contact with the hand, including knuckles and palm.
        tcp_pos_world = self._right_eef_pos_world(snapshot)
        obj_center = self._target_center_world(snapshot)
        obj_to_tcp: float | None = None
        target_grasp_point_to_tcp: float | None = None
        target_grasp_nominal_tcp_to_tcp: float | None = None
        target_grasp_nominal_tcp_threshold = float(
            self.config.pick_grasp_nominal_tcp_threshold
        )
        grasp_check_mode = "unavailable"
        center_grasped = False
        nominal_tcp_grasped = False
        proximity_grasp_candidate = False
        measured_gripper_width: float | None = None
        gripper_closed = False
        left_finger_target_contact = False
        right_finger_target_contact = False
        grasped = False
        if obj_center is not None and tcp_pos_world is not None:
            obj_to_tcp = float(np.linalg.norm(obj_center - tcp_pos_world))
            threshold = float(
                self.task_info.get(
                    "target_grasp_dist_threshold",
                    self.config.pick_grasp_dist_threshold,
                )
            )
            if not np.isfinite(threshold) or threshold <= 0.0:
                threshold = float(self.config.pick_grasp_dist_threshold)
            if (
                not np.isfinite(target_grasp_nominal_tcp_threshold)
                or target_grasp_nominal_tcp_threshold <= 0.0
            ):
                target_grasp_nominal_tcp_threshold = float(
                    MomanipBasePickTaskConfig.pick_grasp_nominal_tcp_threshold
                )
            center_grasped = obj_to_tcp < threshold
            target_grasp_point_world = self._target_local_point_world(
                snapshot, "target_grasp_point_local_offset"
            )
            if target_grasp_point_world is not None:
                target_grasp_point_to_tcp = float(
                    np.linalg.norm(target_grasp_point_world - tcp_pos_world)
                )
            nominal_tcp_world = self._target_nominal_tcp_world(snapshot)
            if nominal_tcp_world is not None:
                target_grasp_nominal_tcp_to_tcp = float(
                    np.linalg.norm(nominal_tcp_world - tcp_pos_world)
                )
                nominal_tcp_grasped = (
                    target_grasp_nominal_tcp_to_tcp
                    <= target_grasp_nominal_tcp_threshold
                )
            proximity_grasp_candidate = bool(nominal_tcp_grasped or center_grasped)
            mask = None
            try:
                simulator = info["env"]._require_simulator()
                mask = _target_gripper_mask(
                    simulator.get_contacts_for_object(self._target_prim_path), simulator
                )
                self.task_info["right_gripper_target_contact"] = bool(mask)
                self.task_info["bilateral_gripper_target_contact"] = bilateral_contact(mask)
                left_finger_target_contact = bool(mask & LEFT_TIP)
                right_finger_target_contact = bool(mask & RIGHT_TIP)
                robot = simulator.get_robot(str(info.get("robot_prim_path", "/World/robot")))
                measured_gripper_width = float(robot.get_gripper_width("right_gripper"))
                gripper_closed = (
                    np.isfinite(measured_gripper_width)
                    and measured_gripper_width <= _RIGHT_GRIPPER_CLOSED_WIDTH_THRESHOLD
                )
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                # Width is diagnostic. Missing contact telemetry in formal
                # evaluation is an infrastructure error, not a policy failure.
                if mask is None and getattr(self, "_closed_loop_success_mode", None) == "eef_stable_hold":
                    raise
            grasped = proximity_grasp_candidate
            if nominal_tcp_grasped:
                grasp_check_mode = "nominal_tcp"
            elif center_grasped:
                grasp_check_mode = "object_center_fallback"
            elif nominal_tcp_world is not None:
                grasp_check_mode = "nominal_tcp_failed"
            else:
                grasp_check_mode = "object_center_failed"
            prev_min_obj_to_tcp = self.task_info.get("min_obj_to_tcp")
            if (
                prev_min_obj_to_tcp is None
                or obj_to_tcp < float(prev_min_obj_to_tcp)
            ):
                phase = None
                if action is not None:
                    metadata = getattr(action, "metadata", None)
                    if isinstance(metadata, dict):
                        phase = metadata.get("phase")
                self.task_info["min_obj_to_tcp"] = float(obj_to_tcp)
                self.task_info["min_obj_to_tcp_step"] = int(self.step_count)
                self.task_info["min_obj_to_tcp_phase"] = phase
                self.task_info["min_obj_to_tcp_obj_center"] = [
                    float(value) for value in obj_center
                ]
                self.task_info["min_obj_to_tcp_tcp_pos"] = [
                    float(value) for value in tcp_pos_world
                ]
            if target_grasp_nominal_tcp_to_tcp is not None:
                prev_min_nominal_tcp_to_tcp = self.task_info.get(
                    "min_target_grasp_nominal_tcp_to_tcp"
                )
                if (
                    prev_min_nominal_tcp_to_tcp is None
                    or target_grasp_nominal_tcp_to_tcp
                    < float(prev_min_nominal_tcp_to_tcp)
                ):
                    self.task_info["min_target_grasp_nominal_tcp_to_tcp"] = float(
                        target_grasp_nominal_tcp_to_tcp
                    )
                    self.task_info["min_target_grasp_nominal_tcp_to_tcp_step"] = int(
                        self.step_count
                    )
        else:
            threshold = float(self.config.pick_grasp_dist_threshold)

        from .grasp_execution import enabled as execution_enabled

        if execution_enabled(self):
            grasped = bool(grasped and (self.task_info.get("grasp_execution") or {}).get("current_qualified"))
            grasp_check_mode = "measured_region_and_proximity"

        # Position criterion and its effective base-frame target are recorded together.
        rest_metrics = self._eef_rest_metrics(self._right_eef_pos_in_base(snapshot, info), info)
        self.task_info.update(rest_metrics)
        eef_at_rest = rest_metrics["eef_at_rest"]
        eef_dist = rest_metrics["eef_dist_to_rest"]

        # 条件3：右臂关节也回到 reset 初始构型附近。仅 TCP 到 rest 不够，
        # 否则冗余 IK 可能以错误肘/腕构型提前结束 rollout。
        right_arm_reset_joint_error = self._right_arm_reset_joint_error(snapshot, info)
        right_arm_at_reset = (
            right_arm_reset_joint_error is not None
            and right_arm_reset_joint_error
            <= float(self.config.right_arm_reset_joint_tolerance)
        )

        torso_error = self._reset_group_joint_error(snapshot, info, "torso")
        left_error = self._reset_group_joint_error(snapshot, info, "left_arm")
        torso_at_reset = torso_error is not None and torso_error <= self.config.torso_reset_joint_tolerance
        left_arm_at_reset = left_error is not None and left_error <= self.config.left_arm_reset_joint_tolerance
        # Every condition must hold on the same measured snapshots for the
        # entire hold window. Arm convergence alone must not truncate lowering.
        success = grasped and eef_at_rest and right_arm_at_reset and torso_at_reset and left_arm_at_reset
        reset_metrics = {
            "torso_at_reset": bool(torso_at_reset),
            "torso_reset_joint_error": torso_error,
            "torso_reset_joint_tolerance": float(self.config.torso_reset_joint_tolerance),
            "left_arm_at_reset": bool(left_arm_at_reset),
            "left_arm_reset_joint_error": left_error,
            "left_arm_reset_joint_tolerance": float(self.config.left_arm_reset_joint_tolerance),
            "upper_body_at_reset": bool(right_arm_at_reset and left_arm_at_reset and torso_at_reset),
        }
        self.task_info.update(reset_metrics)
        if success:
            self._within_tolerance_steps += 1
        else:
            self._within_tolerance_steps = 0

        terminated_value = (
            self._within_tolerance_steps >= self.config.success_hold_steps
        )
        truncated_value = self.step_count >= self.config.max_steps

        self.task_info["grasped"] = bool(grasped)
        self.task_info["grasp_check_mode"] = grasp_check_mode
        self.task_info["center_grasped"] = bool(center_grasped)
        self.task_info["nominal_tcp_grasped"] = bool(nominal_tcp_grasped)
        self.task_info["proximity_grasp_candidate"] = bool(proximity_grasp_candidate)
        self.task_info["measured_right_gripper_width"] = measured_gripper_width
        self.task_info["right_gripper_closed_for_grasp"] = bool(gripper_closed)
        self.task_info["left_finger_target_contact"] = bool(left_finger_target_contact)
        self.task_info["right_finger_target_contact"] = bool(right_finger_target_contact)
        self.task_info["bilateral_finger_target_contact"] = bool(
            left_finger_target_contact and right_finger_target_contact
        )
        self.task_info["eef_at_rest"] = bool(eef_at_rest)
        self.task_info["eef_dist_to_rest"] = eef_dist
        self.task_info["right_eef_base_pos_tolerance"] = float(
            self.config.right_eef_base_pos_tolerance
        )
        self.task_info["right_arm_at_reset"] = bool(right_arm_at_reset)
        self.task_info["obj_to_tcp"] = obj_to_tcp
        self.task_info["target_grasp_point_to_tcp"] = target_grasp_point_to_tcp
        self.task_info["target_grasp_nominal_tcp_to_tcp"] = (
            target_grasp_nominal_tcp_to_tcp
        )
        self.task_info["target_grasp_nominal_tcp_threshold"] = float(
            target_grasp_nominal_tcp_threshold
        )
        self.task_info["pick_grasp_dist_threshold_effective"] = float(threshold)
        self.task_info["right_arm_reset_joint_error"] = right_arm_reset_joint_error
        self.task_info["right_arm_reset_joint_tolerance"] = float(
            self.config.right_arm_reset_joint_tolerance
        )
        self.task_info["within_tolerance_steps"] = self._within_tolerance_steps

        self.append_metric_line(
            {
                "step_count": self.step_count,
                "sim_t": info.get("simulation_time"),
                "grasped": grasped,
                "grasp_check_mode": grasp_check_mode,
                "center_grasped": center_grasped,
                "nominal_tcp_grasped": nominal_tcp_grasped,
                "proximity_grasp_candidate": proximity_grasp_candidate,
                "measured_right_gripper_width": measured_gripper_width,
                "right_gripper_closed_for_grasp": gripper_closed,
                "right_gripper_target_contact": self.task_info["right_gripper_target_contact"],
                "bilateral_gripper_target_contact": self.task_info["bilateral_gripper_target_contact"],
                "left_finger_target_contact": left_finger_target_contact,
                "right_finger_target_contact": right_finger_target_contact,
                "bilateral_finger_target_contact": (
                    left_finger_target_contact and right_finger_target_contact
                ),
                "eef_at_rest": eef_at_rest,
                "right_arm_at_reset": right_arm_at_reset,
                "obj_to_tcp": obj_to_tcp,
                "target_grasp_point_to_tcp": target_grasp_point_to_tcp,
                "target_grasp_nominal_tcp_to_tcp": target_grasp_nominal_tcp_to_tcp,
                "eef_dist_to_rest": eef_dist,
                "right_arm_reset_joint_error": right_arm_reset_joint_error,
                **reset_metrics,
                "terminated": terminated_value,
                "truncated": truncated_value,
            }
        )
        return (
            float(grasped) + float(eef_at_rest) + float(right_arm_at_reset),
            terminated_value,
            truncated_value,
        )

    # ------------------------------------------------------------------------ #
    #                                  helpers                                  #
    # ------------------------------------------------------------------------ #

    def _actual_contact_quality_failure(
        self,
        *,
        snapshot: PhysicsSnapshot,
        info: dict[str, Any],
        phase: str,
    ) -> tuple[str, tuple[str, str]] | None:
        """Return a hard datagen rejection reason for an actual bad contact.

        Desired target-gripper contact and the target's initial support contact
        are deliberately allowed.  After the target has clearly lifted, any
        target contact with a non-robot body is considered an impact.
        """
        if not bool(self.config.contact_quality_control_enabled):
            return None
        if phase in {"unknown", "none", "settle"}:
            return None

        obj_center = self._target_center_world(snapshot)
        if obj_center is not None and not self._quality_control_object_lifted:
            lift_delta = max(
                0.0, float(self.config.contact_quality_object_lift_delta_m)
            )
            if float(obj_center[2]) >= float(self._target_place_z) + lift_delta:
                self._quality_control_object_lifted = True
        self.task_info["quality_control_object_lifted"] = bool(
            self._quality_control_object_lifted
        )

        try:
            simulator = info["env"]._require_simulator()
            all_contacts = list(simulator.get_contacts())
            target_contacts = list(
                simulator.get_contacts_for_object(self._target_prim_path)
            )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            # A formal quality gate must fail closed: if actual contacts cannot
            # be inspected, the trajectory cannot be certified collision-free.
            self.task_info["quality_control_contact_query_error"] = repr(exc)
            return "contact_query_failed", (
                "contact_query",
                type(exc).__name__,
            )

        refinement = self.task_info.get("grasp_forward_refinement", {})
        if (refinement.get("status") == "applied"
                or self.config.grasp_depth_strategy == "unified"):
            for contact in target_contacts:
                pair = _contact_name_pair(contact, simulator)
                if pair is None:
                    continue
                for name in pair:
                    if (_is_right_gripper_contact_name(name)
                            and _RIGHT_GRIPPER_LEFT_FINGER_BODY not in name
                            and _RIGHT_GRIPPER_RIGHT_FINGER_BODY not in name):
                        return "target_gripper_rear_contact", pair

        robot_prim_path = str(info.get("robot_prim_path", "/World/robot"))
        target_pairs = {
            pair
            for contact in target_contacts
            if (pair := _canonical_contact_pair(contact, simulator)) is not None
        }

        unresolved_contacts: list[dict[str, Any]] = []
        ancestor_resolved_count = 0
        for contact in all_contacts:
            audit = _contact_resolution_audit(contact, simulator)
            participants = (audit["first"], audit["second"])
            if any(
                participant["resolution_method"] == "ancestor_body_name"
                for participant in participants
            ):
                ancestor_resolved_count += 1
            if any(
                not participant["resolved_name"] for participant in participants
            ):
                unresolved_contacts.append(audit)

        if ancestor_resolved_count:
            self.task_info["quality_control_ancestor_resolved_contact_count"] = int(
                self.task_info.get(
                    "quality_control_ancestor_resolved_contact_count",
                    0,
                )
            ) + ancestor_resolved_count
        if unresolved_contacts:
            self.task_info["quality_control_unresolved_contact_count"] = int(
                self.task_info.get("quality_control_unresolved_contact_count", 0)
            ) + len(unresolved_contacts)
            examples = self.task_info.setdefault(
                "quality_control_unresolved_contact_examples",
                [],
            )
            remaining = max(0, _MAX_UNRESOLVED_CONTACT_EXAMPLES - len(examples))
            examples.extend(unresolved_contacts[:remaining])

            # Once one side is known to be robot, an unresolved counterpart
            # cannot be certified as the target. Formal datagen fails closed.
            for audit in unresolved_contacts:
                names = tuple(
                    str(audit[key]["resolved_name"] or "")
                    for key in ("first", "second")
                )
                if any(
                    _is_robot_contact_name(name, robot_prim_path)
                    for name in names
                ):
                    keys = ("first", "second")
                    display_pair = tuple(
                        name
                        or f"<unresolved:geom_id={audit[key]['geom_id']}>"
                        for name, key in zip(names, keys)
                    )
                    return "unresolved_robot_contact", display_pair

        # The right gripper must not touch the platform, floor, furniture, or
        # another object at any point in an active pick/recovery plan.
        for contact in all_contacts:
            pair = _contact_name_pair(contact, simulator)
            canonical = _canonical_contact_pair(contact, simulator)
            if pair is None or canonical is None:
                continue
            if not any(_is_right_gripper_contact_name(name) for name in pair):
                continue
            if canonical in target_pairs or any(
                _is_target_contact_name(name, self._target_prim_path)
                for name in pair
            ):
                continue
            if all(
                not name or _is_robot_contact_name(name, robot_prim_path)
                for name in pair
            ):
                continue
            return "right_gripper_scene_contact", pair

        # Before lift, target-platform contact is expected. Once clear of its
        # support, a later target-platform/ground/obstacle contact is an impact.
        if self._quality_control_object_lifted:
            for contact in target_contacts:
                pair = _contact_name_pair(contact, simulator)
                # Some simulator builds emit an incomplete one-sided entry from
                # get_contacts_for_object(). It proves only that the target is
                # in the query result, not what it touched, so it cannot support
                # an impact rejection.
                if pair is None or not all(pair):
                    continue
                if any(
                    _is_robot_contact_name(name, robot_prim_path)
                    for name in pair
                ):
                    continue
                return "lifted_object_scene_contact", pair
        return None

    def _sample_robot_start_near_target(self, target_xy, *, placement_mode=None, **kwargs):
        return self._navmesh_sampler.sample_position_near(target_xy, **kwargs)

    def _sample_robot_and_target(
        self,
    ) -> tuple[np.ndarray, float, list[float], str]:
        """先按权重选放置模式，再用该模式 footprint 半径采机器人，最后采目标位置。

        流程：选模式 → 按模式半径采机器人位姿（含随机 yaw）→ 采目标位置 →
        可达性校验。任一步失败（采不到合法机器人、目标不可达）则整体重采。
        全部重采失败时 fallback：地面模式 + floor 半径。
        """
        weights = np.asarray(self.config.placement_weights, dtype=float)
        weights = weights / weights.sum()
        reachable_radius = self.config.max_target_reachable_radius

        furniture_near_fail = 0  # 家具模式下机器人采点失败次数（诊断回退原因）。
        for _ in range(self.config.max_placement_retries):
            mode = str(self._rng.choice(self._placement_modes, p=weights))
            radius = self._mode_footprint_radius[mode]

            if mode == _PLACEMENT_FLOOR:
                # 地面模式：先采机器人（floor 半径），物品在机器人前方扇形。
                try:
                    spawn_pose_7d = self._navmesh_sampler.sample_pose(
                        self._rng, footprint_radius=radius
                    )
                except RuntimeError:
                    continue
                robot_yaw = _quat_xyzw_to_yaw(spawn_pose_7d[3:7])
                robot_xy = spawn_pose_7d[:2]
                target_pos = _sample_position_in_sector(
                    self._rng,
                    robot_xy,
                    robot_yaw,
                    self.config.target_radius_min,
                    self.config.target_radius_max,
                    self.config.target_yaw_half_angle,
                    self.config.object_drop_z,
                )
            else:
                # 家具模式：先采物品（家具表面），再在物品周围环内采机器人，
                # 保证机器人离物品 <= furniture_robot_dist_max（可达）。
                # 机器人 yaw 朝向物品，不背对。
                target_pos = self._furniture_sampler.sample_surface_position(
                    self._rng,
                    mode,
                    margin=self.config.furniture_surface_margin,
                )
                # 有正面方向的家具（沙发）：把机器人限制到正面扇形内，不绕到侧面。
                front_dir = self._furniture_sampler.get_front_dir_xy(mode)
                dist_min = self.config.furniture_robot_dist_min
                dist_max = self.config.furniture_robot_dist_max
                angle_center = angle_half = None
                if front_dir is not None:
                    angle_center = float(np.arctan2(front_dir[1], front_dir[0]))
                    angle_half = self.config.furniture_front_yaw_half_angle
                    dist_min = self.config.front_furniture_robot_dist_min
                    dist_max = self.config.front_furniture_robot_dist_max
                robot_xy = self._sample_robot_start_near_target(
                    np.asarray(target_pos[:2], dtype=float),
                    placement_mode=mode,
                    dist_min=dist_min,
                    dist_max=dist_max,
                    footprint_radius=radius,
                    angle_center=angle_center,
                    angle_half=angle_half,
                )
                if robot_xy is None:
                    furniture_near_fail += 1
                    continue
                dx = float(target_pos[0]) - float(robot_xy[0])
                dy = float(target_pos[1]) - float(robot_xy[1])
                robot_yaw = float(np.arctan2(dy, dx))
                quat = _yaw_to_quat_xyzw(robot_yaw)
                spawn_pose_7d = np.array(
                    [robot_xy[0], robot_xy[1], _CHASSIS_Z, quat[0], quat[1], quat[2], quat[3]],
                    dtype=float,
                )

            # 底盘 y 远离沙发两端扶手（沿沙发长度方向，避免碰扶手）
            if not self._furniture_sampler.y_within_clearance(
                "/World/KeTing_ShaFa_01_12",
                float(robot_xy[1]),
                self.config.sofa_arm_clearance,
            ):
                continue
            dist = float(np.linalg.norm(np.asarray(target_pos[:2]) - robot_xy))
            if dist <= reachable_radius:
                loguru_logger.debug(
                    "MomanipBasePickTask 放置：mode={} dist={:.2f} furniture_near_fail={}",
                    mode, dist, furniture_near_fail,
                )
                return spawn_pose_7d, robot_yaw, target_pos, mode

        # fallback：地面模式 + floor 半径，保证总能给出一个位置。
        loguru_logger.warning(
            "MomanipBasePickTask 放置：{} 次重试均失败（家具采点失败 {} 次），回退地面模式",
            self.config.max_placement_retries, furniture_near_fail,
        )
        spawn_pose_7d = self._navmesh_sampler.sample_pose(
            self._rng, footprint_radius=self.config.floor_footprint_radius
        )
        robot_yaw = _quat_xyzw_to_yaw(spawn_pose_7d[3:7])
        robot_xy = spawn_pose_7d[:2]
        target_pos = _sample_position_in_sector(
            self._rng,
            robot_xy,
            robot_yaw,
            self.config.target_radius_min,
            self.config.target_radius_max,
            self.config.target_yaw_half_angle,
            self.config.object_drop_z,
        )
        return spawn_pose_7d, robot_yaw, target_pos, _PLACEMENT_FLOOR

    def _target_object_id(self) -> str | None:
        spec_by_prim = getattr(self, "_spec_by_prim", None)
        if isinstance(spec_by_prim, dict):
            spec = spec_by_prim.get(self._target_prim_path)
            if spec is not None:
                return str(spec.object_id)
        if self._target_prim_path == MOMANIP_AIR_CON_REMOTE_PRIM_PATH:
            return "air_conditioner_remote_control"
        if self._target_prim_path == MOMANIP_REMOTE_CONTROL_PRIM_PATH:
            return "remote_control"
        return None

    def _load_target_grasp_library(self) -> dict[str, Any] | None:
        object_id = self._target_object_id()
        if object_id is None:
            return None
        if object_id not in self._grasp_library_cache:
            self._grasp_library_cache[object_id] = load_grasp_library(
                object_id,
                root=self.config.grasp_library_root,
            )
        return self._grasp_library_cache[object_id]

    def _library_candidate_tcp_depth(self, candidate: dict[str, Any]) -> float:
        from .grasp_resolution import enabled

        if enabled(task=self):
            return float(DEFAULT_TCP_DEPTH)
        override = self.config.grasp_tall_container_side_tcp_depth
        if (
            override is not None
            and candidate.get("family") == "side"
            and candidate.get("grasp_profile") == "tall_container"
        ):
            try:
                return float(override)
            except (TypeError, ValueError):
                pass
        try:
            depth = float(candidate.get("tcp_depth", DEFAULT_TCP_DEPTH))
        except (TypeError, ValueError):
            depth = float(DEFAULT_TCP_DEPTH)
        return max(depth, float(self.config.grasp_min_tcp_depth))

    def _grasp_accessible_side(
        self,
        *,
        base_pos: np.ndarray,
        obj_center_world: np.ndarray,
        is_furniture: bool,
    ) -> tuple[np.ndarray | None, str]:
        """Resolve the established v0 target-to-robot/platform grasp side."""
        accessible_side_xy = (
            np.asarray(base_pos, dtype=float)[:2]
            - np.asarray(obj_center_world, dtype=float)[:2]
        )
        accessible_side_source = "robot_to_object"
        platform_center = self.task_info.get("active_platform_obb_center_xy")
        platform_access_dir = self.task_info.get("active_platform_access_dir_xy")
        if is_furniture and platform_access_dir is not None:
            platform_access = np.asarray(platform_access_dir, dtype=float)[:2]
            if float(np.linalg.norm(platform_access)) > 1e-6:
                accessible_side_xy = platform_access
                accessible_side_source = "platform_access_dir"
        elif is_furniture and platform_center is not None:
            platform_outward = np.asarray(obj_center_world, dtype=float)[:2] - np.asarray(
                platform_center,
                dtype=float,
            )[:2]
            if float(np.linalg.norm(platform_outward)) > 1e-6:
                accessible_side_xy = platform_outward
                accessible_side_source = "platform_outward"

        accessible_side_norm = float(np.linalg.norm(accessible_side_xy))
        accessible_side_unit = (
            accessible_side_xy / accessible_side_norm
            if accessible_side_norm > 1e-6
            else None
        )
        return accessible_side_unit, accessible_side_source

    def _enhanced_runtime_grasp_geometry_enabled(self) -> bool:
        """Whether a variant opts into mesh-classified grasp candidates."""

        return False

    def _library_candidate_min_accessible_side_alignment(
        self,
        candidate: dict[str, Any],
        *,
        width_safe: bool,
        pitch_abs_deg: float,
    ) -> float:
        """Use one coarse access gate across nonround families and profiles."""

        if ROUND_TAG in (candidate.get("tags") or ()):
            return -1.0  # Final-base IK and swept collision checks decide feasibility.
        return float(self.config.grasp_min_accessible_side_alignment)

    def _select_library_grasp(
        self,
        *,
        target_state: Any,
        robot_world_pose: Any,
        obj_center_world: np.ndarray,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float] | None:
        self.task_info.pop("recovery_clean_grasp_priority", None)
        if not self.config.use_grasp_library:
            self.task_info["grasp_library_status"] = "disabled"
            return None

        library = self._load_target_grasp_library()
        if library is None:
            self.task_info["grasp_library_status"] = "missing"
            return None

        body_pos = np.asarray(target_state.position, dtype=float)
        body_quat = np.asarray(target_state.orientation, dtype=float)
        base_pos = np.asarray(robot_world_pose[0], dtype=float)
        support_z_value = self.task_info.get("target_support_z")
        support_z = float(support_z_value) if support_z_value is not None else None
        is_furniture = self.task_info.get("target_placement_mode") != _PLACEMENT_FLOOR
        accessible_side_unit, accessible_side_source = self._grasp_accessible_side(
            base_pos=base_pos,
            obj_center_world=obj_center_world,
            is_furniture=is_furniture,
        )
        if accessible_side_unit is not None:
            self.task_info["grasp_accessible_side_source"] = accessible_side_source
            self.task_info["grasp_accessible_side_xy"] = [
                float(value) for value in accessible_side_unit
            ]

        library_center = library.get("geometry_center")
        local_offset = None
        if (
            self._target_center_offset_local is not None
            and isinstance(library_center, list)
            and len(library_center) == 3
        ):
            local_offset = self._target_center_offset_local - np.asarray(
                library_center,
                dtype=float,
            )
        if isinstance(library_center, list) and len(library_center) == 3:
            try:
                geometry_center_local = np.asarray(library_center, dtype=float)
                if local_offset is not None:
                    geometry_center_local = geometry_center_local + local_offset
                self.task_info["target_object_geometry_center_local_offset"] = [
                    float(value) for value in geometry_center_local
                ]
            except (TypeError, ValueError):
                pass

        effective_support_z = support_z
        object_top_z: float | None = None
        object_height_z: float | None = None
        dimensions = library.get("dimensions")
        if isinstance(dimensions, list) and len(dimensions) == 3:
            try:
                self.task_info["target_object_dimensions"] = [
                    float(value) for value in dimensions
                ]
            except (TypeError, ValueError):
                pass
        if (
            support_z is not None
            and isinstance(dimensions, list)
            and len(dimensions) == 3
            and isinstance(library_center, list)
            and len(library_center) == 3
        ):
            try:
                center_local = np.asarray(library_center, dtype=float)
                if local_offset is not None:
                    center_local = center_local + local_offset
                half = 0.5 * np.asarray(dimensions, dtype=float)
                signs = np.array(
                    [
                        [-1.0, -1.0, -1.0],
                        [-1.0, -1.0, 1.0],
                        [-1.0, 1.0, -1.0],
                        [-1.0, 1.0, 1.0],
                        [1.0, -1.0, -1.0],
                        [1.0, -1.0, 1.0],
                        [1.0, 1.0, -1.0],
                        [1.0, 1.0, 1.0],
                    ],
                    dtype=float,
                )
                corners_local = center_local[None, :] + signs * half[None, :]
                body_rot = quat_to_matrix(body_quat)
                corners_world = body_pos[None, :] + corners_local @ body_rot.T
                object_bottom_z = float(np.min(corners_world[:, 2]))
                object_top_z = float(np.max(corners_world[:, 2]))
                object_height_z = max(object_top_z - object_bottom_z, 0.0)
                if (
                    object_bottom_z
                    < support_z - float(self.config.grasp_support_z_mismatch_tol)
                ):
                    effective_support_z = object_bottom_z
                self.task_info["grasp_effective_support_z"] = effective_support_z
                self.task_info["grasp_object_bottom_z"] = object_bottom_z
                self.task_info["grasp_object_top_z"] = object_top_z
            except Exception:
                effective_support_z = support_z

        metadata_height = 0.0
        if isinstance(dimensions, list) and len(dimensions) == 3:
            try:
                metadata_height = float(dimensions[2])
            except (TypeError, ValueError):
                metadata_height = 0.0
        library_grasp_profile = str(library.get("grasp_profile", ""))

        library_grasps = list(library.get("grasps", []))
        body_z_world_alignment = abs(float(quat_to_matrix(body_quat)[2, 2]))
        enhanced_runtime_geometry = self._enhanced_runtime_grasp_geometry_enabled()
        target_spec = getattr(self, "_spec_by_prim", {}).get(self._target_prim_path)
        runtime_axis_aligned_box = bool(
            enhanced_runtime_geometry
            and mjcf_uses_single_axis_aligned_box_collision(
                getattr(target_spec, "mjcf_path", None)
            )
        )
        if enhanced_runtime_geometry:
            self.task_info["grasp_runtime_axis_aligned_box_collision"] = bool(
                runtime_axis_aligned_box
            )
        round_candidate = None
        if (self.config.grasp_round_yaw_coverage_enabled
                and not mjcf_uses_single_axis_aligned_box_collision(
                    getattr(target_spec, "mjcf_path", None))):
            round_candidate = make_robot_relative_round_side_candidate(
                library, body_quat_xyzw=body_quat,
                base_quat_xyzw=np.asarray(robot_world_pose[1], dtype=float), yaw_deg=0.0,
            )
            if round_candidate is not None:
                request = self.task_info.get(COVERAGE_KEY)
                if not isinstance(request, dict) or request["object_id"] != self._target_object_id():
                    coverage = getattr(self, "_round_grasp_coverage", None)
                    if coverage is None:
                        coverage = self._round_grasp_coverage = RoundGraspYawCoverage()
                    request = coverage.request(self._target_object_id(), self._rng)
                    self.task_info[COVERAGE_KEY] = request
                round_candidate = make_robot_relative_round_side_candidate(
                    library, body_quat_xyzw=body_quat,
                    base_quat_xyzw=np.asarray(robot_world_pose[1], dtype=float),
                    yaw_deg=float(request["requested_yaw_deg"]),
                )
                library_grasps = [round_candidate]
        if round_candidate is None:
            self.task_info.pop(COVERAGE_KEY, None)
        self.task_info["grasp_access_aligned_cylinder_side_enabled"] = bool(
            self.config.grasp_access_aligned_cylinder_side_enabled
        )
        if (
            round_candidate is None
            and bool(self.config.grasp_access_aligned_cylinder_side_enabled)
            and accessible_side_unit is not None
            and body_z_world_alignment >= 0.75
            and not runtime_axis_aligned_box
        ):
            radial_factory = (
                make_mesh_classified_access_aligned_cylinder_side_candidate
                if enhanced_runtime_geometry
                else make_access_aligned_cylinder_side_candidate
            )
            radial_kwargs: dict[str, Any] = {
                "body_quat_xyzw": body_quat,
                "accessible_side_world_xy": accessible_side_unit,
                "max_xy_aspect": float(
                    self.config.grasp_access_aligned_cylinder_max_xy_aspect
                ),
                "score_bonus": float(
                    self.config.grasp_access_aligned_cylinder_score_bonus
                ),
                "robot_right_bias_deg": float(
                    self.config.grasp_access_aligned_cylinder_robot_right_bias_deg
                ),
            }
            if enhanced_runtime_geometry:
                radial_kwargs.update(
                    {
                        "min_xy_circularity": float(
                            self.config.grasp_access_aligned_cylinder_min_xy_circularity
                        ),
                        "max_xy_radial_cv": float(
                            self.config.grasp_access_aligned_cylinder_max_xy_radial_cv
                        ),
                    }
                )
            radial_candidate = radial_factory(library, **radial_kwargs)
            if radial_candidate is not None:
                library_grasps.insert(0, radial_candidate)
                self.task_info["grasp_access_aligned_cylinder_side_generated"] = True
                self.task_info["grasp_access_aligned_cylinder_side_xy"] = [
                    float(value) for value in accessible_side_unit
                ]
            radial_top_down_candidate = (
                make_mesh_classified_access_aligned_cylinder_top_down_candidate(
                    library,
                    body_quat_xyzw=body_quat,
                    accessible_side_world_xy=accessible_side_unit,
                    max_xy_aspect=float(
                        self.config.grasp_access_aligned_cylinder_max_xy_aspect
                    ),
                    score_bonus=float(
                        self.config.grasp_access_aligned_cylinder_score_bonus
                    ),
                    robot_right_bias_deg=float(
                        self.config.grasp_access_aligned_cylinder_robot_right_bias_deg
                    ),
                    min_xy_circularity=float(
                        self.config.grasp_access_aligned_cylinder_min_xy_circularity
                    ),
                    max_xy_radial_cv=float(
                        self.config.grasp_access_aligned_cylinder_max_xy_radial_cv
                    ),
                )
                if enhanced_runtime_geometry
                else None
            )
            if radial_top_down_candidate is not None:
                library_grasps.insert(0, radial_top_down_candidate)
                self.task_info[
                    "grasp_access_aligned_cylinder_top_down_generated"
                ] = True
                self.task_info["grasp_access_aligned_cylinder_top_down_xy"] = [
                    float(value) for value in accessible_side_unit
                ]
        elif runtime_axis_aligned_box:
            self.task_info["grasp_access_aligned_cylinder_disabled_reason"] = (
                "runtime_axis_aligned_box_collision"
            )

        if round_candidate is None and body_z_world_alignment >= 0.996:
            library_grasps = bottle_body_height_candidates(library, library_grasps)
            if not library_grasps:
                raise ValueError("grasp_library:no_stable_bottle_body_height")

        rejected: dict[str, int] = {}
        rejected_examples: list[dict[str, Any]] = []
        accepted_examples: list[dict[str, Any]] = []
        accepted: list[
            tuple[float, dict[str, Any], np.ndarray, np.ndarray, float | None, bool]
        ] = []
        for candidate in library_grasps:
            try:
                target_pos_world, grasp_quat_world = transform_candidate_to_world(
                    candidate,
                    body_pos_world=body_pos,
                    body_quat_xyzw=body_quat,
                    local_position_offset=local_offset,
                )
            except Exception:
                rejected["transform_error"] = rejected.get("transform_error", 0) + 1
                continue
            grasp_rot_world = quat_to_matrix(grasp_quat_world)
            tcp_x_world = grasp_rot_world[:, 0]
            tcp_y_world = grasp_rot_world[:, 1]
            tcp_z_world_z = float(grasp_rot_world[2, 2])
            top_down_verticality = max(0.0, -float(tcp_x_world[2]))
            is_top_down_candidate = candidate.get("family") == "top_down"
            grasp_profile = str(candidate.get("grasp_profile"))
            top_down_profile_allowed = (
                not self.config.furniture_top_down_adjust_profiles
                or grasp_profile in set(self.config.furniture_top_down_adjust_profiles)
            )
            lying_tall_container_actual = (
                is_furniture
                and grasp_profile == "tall_container"
                and effective_support_z is not None
                and object_top_z is not None
                and object_height_z is not None
                and metadata_height > 1e-6
                and float(object_height_z) < 0.65 * metadata_height
            )
            lying_tall_container_z_adjust_allowed = (
                is_top_down_candidate and lying_tall_container_actual
            )
            top_down_z_adjust_allowed = (
                (
                    bool(self.config.furniture_top_down_adjust_target_z)
                    and is_furniture
                    and is_top_down_candidate
                    and top_down_profile_allowed
                    and effective_support_z is not None
                    and (
                        top_down_verticality
                        >= float(self.config.furniture_top_down_z_adjust_min_verticality)
                        or grasp_profile == "tall_container"
                    )
                )
                or lying_tall_container_z_adjust_allowed
            )
            if top_down_z_adjust_allowed and not candidate.get("body_height_selection"):
                target_pos_world = np.asarray(target_pos_world, dtype=float).copy()
                target_pos_world[2] = self._tabletop_top_down_target_z(
                    current_z=float(target_pos_world[2]),
                    support_z=float(effective_support_z),
                    object_top_z=object_top_z,
                    object_height_z=object_height_z,
                )
                if (
                    str(candidate.get("grasp_profile")) == "tall_container"
                    and object_top_z is not None
                    and object_height_z is not None
                    and metadata_height > 1e-6
                ):
                    # Some bottle assets settle on their side although their
                    # metadata z dimension is tall. In that case the generated
                    # local top-down target can sit near the table; lift it into
                    # the actual world AABB upper half.
                    if (
                        lying_tall_container_z_adjust_allowed
                        or float(object_height_z) < 0.55 * metadata_height
                    ):
                        desired_clearance = max(
                            float(
                                self.config.furniture_top_down_lying_tall_container_min_clearance
                            ),
                            float(object_height_z)
                            * float(
                                self.config.furniture_top_down_lying_tall_container_height_fraction
                            ),
                        )
                        top_margin = float(
                            self.config.furniture_top_down_grasp_top_margin
                        )
                        desired_z = float(effective_support_z) + desired_clearance
                        if float(object_height_z) > top_margin:
                            desired_z = min(
                                desired_z,
                                float(effective_support_z)
                                + float(object_height_z)
                                - top_margin,
                            )
                        desired_z = min(desired_z, float(object_top_z) - top_margin)
                        target_pos_world[2] = max(
                            float(target_pos_world[2]),
                            float(desired_z),
                        )
                        self.task_info["grasp_top_down_lying_tall_container_z"] = (
                            float(target_pos_world[2])
                        )
            candidate_for_runtime: dict[str, Any] = candidate
            if (
                is_furniture
                and candidate.get("family") == "top_down"
                and accessible_side_unit is not None
                and str(candidate.get("grasp_profile"))
                in set(self.config.furniture_top_down_edge_bias_profiles)
            ):
                target_pos_world = np.asarray(target_pos_world, dtype=float).copy()
                target_pos_world[:2] += (
                    float(self.config.furniture_top_down_edge_bias_distance)
                    * np.asarray(accessible_side_unit, dtype=float)[:2]
                )
                self.task_info["grasp_top_down_edge_bias_xy"] = [
                    float(value)
                    for value in (
                        float(self.config.furniture_top_down_edge_bias_distance)
                        * np.asarray(accessible_side_unit, dtype=float)[:2]
                    )
                ]
            if (
                bool(self.config.furniture_top_down_reachable_edge_bias)
                and is_furniture
                and candidate.get("family") == "top_down"
                and str(candidate.get("grasp_profile"))
                in set(self.config.furniture_top_down_reachable_edge_bias_profiles)
                and accessible_side_unit is not None
                and isinstance(dimensions, list)
                and len(dimensions) == 3
                and isinstance(library_center, list)
                and len(library_center) == 3
            ):
                try:
                    try:
                        pitch_abs_deg = abs(
                            float(
                                np.degrees(float(candidate.get("pitch_rad", 0.0)))
                            )
                        )
                    except (TypeError, ValueError):
                        pitch_abs_deg = float(
                            np.degrees(
                                np.arcsin(np.clip(top_down_verticality, 0.0, 1.0))
                            )
                        )
                    if pitch_abs_deg >= float(
                        self.config.furniture_top_down_reachable_edge_bias_min_pitch_abs_deg
                    ):
                        dims_arr = np.asarray(dimensions, dtype=float)
                        # Move horizontally perpendicular to the closing axis,
                        # toward the palm. Robot-side motion can instead move
                        # the entire object outside one finger's closing path.
                        access_world = np.cross(tcp_y_world, [0.0, 0.0, 1.0])
                        if float(np.dot(access_world, -tcp_x_world)) < 0.0:
                            access_world = -access_world
                        access_world /= max(float(np.linalg.norm(access_world)), 1e-9)
                        body_rot = quat_to_matrix(body_quat)
                        access_local = body_rot.T @ access_world
                        access_local_norm = float(np.linalg.norm(access_local[:2]))
                        if access_local_norm > 1e-6:
                            half_xy = 0.5 * dims_arr[:2]
                            support_dist = float(
                                np.sum(np.abs(access_local[:2]) * half_xy)
                            )
                            min_support = float(
                                self.config.furniture_top_down_reachable_edge_bias_min_support_dist
                            )
                            if support_dist >= min_support:
                                center_local = np.asarray(library_center, dtype=float)
                                if local_offset is not None:
                                    center_local = center_local + local_offset
                                current_local_raw = self._world_point_to_target_local(
                                    target_state,
                                    np.asarray(target_pos_world, dtype=float),
                                )
                                if current_local_raw is not None:
                                    current_local = np.asarray(
                                        current_local_raw,
                                        dtype=float,
                                    )
                                else:
                                    current_local = center_local.copy()
                                current_projection = float(
                                    np.dot(
                                        current_local[:2] - center_local[:2],
                                        access_local[:2],
                                    )
                                )
                                tcp_depth = max(
                                    self._library_candidate_tcp_depth(candidate),
                                    0.0,
                                )
                                tcp_x_local = body_rot.T @ np.asarray(
                                    tcp_x_world,
                                    dtype=float,
                                )
                                back_local = -tcp_depth * tcp_x_local
                                back_projection = float(
                                    np.dot(back_local[:2], access_local[:2])
                                )
                                nominal_projection = (
                                    current_projection + back_projection
                                )
                                outside_margin = max(
                                    0.0,
                                    float(
                                        self.config.furniture_top_down_reachable_edge_bias_outside_margin
                                    ),
                                )
                                required_nominal_projection = (
                                    support_dist + outside_margin
                                )
                                desired_projection_for_tcp = (
                                    required_nominal_projection - back_projection
                                )
                                min_target_inset = max(
                                    0.0,
                                    float(
                                        self.config.furniture_top_down_reachable_edge_bias_min_target_inset
                                    ),
                                )
                                max_target_projection = max(
                                    0.0,
                                    support_dist - min_target_inset,
                                )
                                desired_projection = min(
                                    max_target_projection,
                                    desired_projection_for_tcp,
                                )
                                bias_distance = float(
                                    desired_projection - current_projection
                                )
                                min_bias = float(
                                    self.config.furniture_top_down_reachable_edge_bias_min
                                )
                                if (
                                    nominal_projection
                                    < required_nominal_projection
                                    and bias_distance > min_bias
                                ):
                                    max_bias = float(
                                        self.config.furniture_top_down_reachable_edge_bias_max
                                    )
                                    compact_box_bias = False
                                    if (
                                        str(candidate.get("grasp_profile"))
                                        == "boxy_packaging"
                                        and float(np.max(dims_arr[:2]))
                                        <= float(
                                            self.config.furniture_top_down_compact_box_max_dimension
                                        )
                                    ):
                                        max_bias = min(
                                            max_bias,
                                            max(
                                                0.0,
                                                float(
                                                    self.config.furniture_top_down_compact_box_max_bias
                                                ),
                                            ),
                                        )
                                        compact_box_bias = True
                                    applied_bias = min(max_bias, bias_distance)
                                    # A support-function projection is not the
                                    # ray/box intersection for an oblique ray.
                                    # Bound the actual translated point against
                                    # each inset face in object coordinates.
                                    safe_half_xy = np.maximum(
                                        half_xy - min_target_inset, 0.0
                                    )
                                    offset_xy = current_local[:2] - center_local[:2]
                                    if np.any(np.abs(offset_xy) > safe_half_xy):
                                        applied_bias = 0.0
                                    else:
                                        for axis in range(2):
                                            direction = float(access_local[axis])
                                            if abs(direction) > 1e-9:
                                                face_distance = (
                                                    safe_half_xy[axis]
                                                    - np.sign(direction) * offset_xy[axis]
                                                ) / abs(direction)
                                                applied_bias = min(
                                                    applied_bias, max(0.0, float(face_distance))
                                                )
                                    target_pos_world = (
                                        np.asarray(target_pos_world, dtype=float).copy()
                                        + applied_bias * access_world
                                    )
                                    bias_payload = {
                                        "candidate_id": str(candidate.get("id", "")),
                                        "grasp_profile": str(
                                            candidate.get("grasp_profile", "")
                                        ),
                                        "applied_distance": float(applied_bias),
                                        "direction_source": "horizontal_grasp_approach",
                                        "requested_distance": float(bias_distance),
                                        "support_distance": float(support_dist),
                                        "outside_margin": float(outside_margin),
                                        "min_target_inset": float(min_target_inset),
                                        "current_projection": float(
                                            current_projection
                                        ),
                                        "back_projection": float(back_projection),
                                        "nominal_projection": float(
                                            nominal_projection
                                        ),
                                        "required_nominal_projection": float(
                                            required_nominal_projection
                                        ),
                                        "desired_projection": float(
                                            desired_projection
                                        ),
                                        "pitch_abs_deg": float(pitch_abs_deg),
                                        "compact_box_bias_limited": bool(
                                            compact_box_bias
                                        ),
                                        "access_world": [
                                            float(value) for value in access_world
                                        ],
                                        "access_local": [
                                            float(value) for value in access_local
                                        ],
                                        "dimensions": [
                                            float(value) for value in dims_arr
                                        ],
                                    }
                                    candidate_for_runtime = dict(candidate)
                                    candidate_for_runtime[
                                        "_top_down_reachable_edge_bias"
                                    ] = bias_payload
                                    bias_examples = self.task_info.setdefault(
                                        "grasp_top_down_reachable_edge_bias_examples",
                                        [],
                                    )
                                    if (
                                        isinstance(bias_examples, list)
                                        and len(bias_examples) < 24
                                    ):
                                        bias_examples.append(dict(bias_payload))
                except Exception as exc:
                    self.task_info[
                        "grasp_top_down_reachable_edge_bias_error"
                    ] = repr(exc)
            if (
                candidate.get("family") == "side"
                and str(candidate.get("grasp_profile")) == "tall_container"
                and not candidate.get("body_height_selection")
                and self.config.grasp_tall_container_side_target_height_fraction
                is not None
                and effective_support_z is not None
                and object_top_z is not None
                and object_height_z is not None
            ):
                try:
                    height_fraction = float(
                        self.config.grasp_tall_container_side_target_height_fraction
                    )
                except (TypeError, ValueError):
                    height_fraction = float("nan")
                if np.isfinite(height_fraction):
                    target_pos_world = np.asarray(target_pos_world, dtype=float).copy()
                    desired_z = float(effective_support_z) + float(
                        np.clip(height_fraction, 0.0, 1.0)
                    ) * float(object_height_z)
                    desired_z = max(
                        desired_z,
                        float(effective_support_z)
                        + float(self.config.grasp_tall_container_side_min_target_clearance),
                    )
                    desired_z = min(
                        desired_z,
                        float(object_top_z)
                        - float(self.config.furniture_top_down_grasp_top_margin),
                    )
                    target_pos_world[2] = float(desired_z)
                    self.task_info[
                        "grasp_tall_container_side_target_height_fraction_applied"
                    ] = float(height_fraction)
            tcp_depth = max(
                self._library_candidate_tcp_depth(candidate),
                0.0,
            )
            if (
                self.config.grasp_depth_strategy == "legacy"
                and candidate.get("family") == "side"
                and candidate.get("grasp_profile") != "tall_container"
                and "near_surface_target" in (candidate.get("tags") or ())
                and isinstance(dimensions, list)
                and len(dimensions) == 3
                and isinstance(library_center, list)
                and len(library_center) == 3
            ):
                try:
                    dims_arr = np.asarray(dimensions, dtype=float)
                    center_arr = np.asarray(library_center, dtype=float)
                    target_local = np.asarray(
                        candidate["target_pos_local"],
                        dtype=float,
                    )
                    approach_axis_local = np.asarray(
                        candidate["approach_axis_local"],
                        dtype=float,
                    )
                    approach_axis_local = approach_axis_local / max(
                        float(np.linalg.norm(approach_axis_local)),
                        1e-9,
                    )
                    approach_idx = int(np.argmax(np.abs(approach_axis_local)))
                    approach_depth = float(dims_arr[approach_idx])
                    outer_local = center_arr - approach_axis_local * (
                        0.5 * approach_depth
                    )
                    current_inset = float(
                        np.dot(target_local - outer_local, approach_axis_local)
                    )
                    target_inset_cfg = float(
                        self.config.grasp_side_near_surface_target_inset
                    )
                    min_tcp_outside_cfg = float(
                        self.config.grasp_side_near_surface_min_tcp_outside
                    )
                    if candidate.get("grasp_profile") == "boxy_packaging":
                        target_inset_cfg = float(
                            self.config.grasp_boxy_side_near_surface_target_inset
                        )
                        min_tcp_outside_cfg = float(
                            self.config.grasp_boxy_side_near_surface_min_tcp_outside
                        )
                    desired_inset = min(
                        target_inset_cfg,
                        0.45 * approach_depth,
                        max(0.0, tcp_depth - min_tcp_outside_cfg),
                    )
                    if (
                        np.isfinite(current_inset)
                        and np.isfinite(desired_inset)
                        and desired_inset > current_inset + 1e-6
                    ):
                        inset_delta = float(desired_inset - current_inset)
                        target_pos_world = (
                            np.asarray(target_pos_world, dtype=float).copy()
                            + inset_delta * np.asarray(tcp_x_world, dtype=float)
                        )
                        candidate_for_runtime = dict(candidate)
                        candidate_for_runtime[
                            "_side_surface_inset_adjustment"
                        ] = {
                            "candidate_id": str(candidate.get("id", "")),
                            "grasp_profile": str(candidate.get("grasp_profile", "")),
                            "current_inset": float(current_inset),
                            "target_inset": float(desired_inset),
                            "delta": float(inset_delta),
                            "approach_depth": float(approach_depth),
                            "tcp_depth": float(tcp_depth),
                            "min_tcp_outside": float(min_tcp_outside_cfg),
                        }
                except Exception:
                    pass
            pregrasp_offset = float(candidate.get("pregrasp_offset", 0.05))
            grasp_tcp_pos = target_pos_world - tcp_depth * tcp_x_world
            pregrasp_tcp_pos = grasp_tcp_pos - pregrasp_offset * tcp_x_world

            reasons: list[str] = []
            required_width = float(candidate.get("required_width", 1e9))
            max_width = float(self.config.grasp_max_gripper_width)
            safe_width_limit = max_width - max(
                0.0,
                float(self.config.grasp_width_safety_margin),
            )
            width_safe = required_width <= safe_width_limit
            if required_width > max_width:
                reasons.append("width")
            max_approach_z = float(self.config.grasp_max_approach_z)
            if (
                candidate.get("family") == "side"
                and candidate.get("grasp_profile") == "tall_container"
            ):
                max_approach_z = max(
                    max_approach_z,
                    float(self.config.grasp_tall_container_side_max_approach_z),
                )
            if float(tcp_x_world[2]) > max_approach_z:
                reasons.append("approach_from_below")
            if (
                lying_tall_container_actual
                and candidate.get("family") == "side"
                and abs(float(tcp_y_world[2]))
                > float(
                    self.config.grasp_lying_tall_container_side_max_open_axis_world_z
                )
            ):
                reasons.append("side_open_axis_vertical")
            tcp_z_threshold = (
                min(float(self.config.grasp_side_min_tcp_z_world_z), -0.02)
                if candidate.get("family") == "side" and lying_tall_container_actual
                else (
                    float(self.config.grasp_side_min_tcp_z_world_z)
                    if candidate.get("family") == "side"
                    else float(self.config.grasp_library_min_tcp_z_world_z)
                )
            )
            if candidate.get("family") == "top_down":
                tcp_z_threshold = max(
                    tcp_z_threshold,
                    float(self.config.grasp_top_down_min_tcp_z_world_z),
                )
            if (
                bool(self.config.grasp_library_require_tcp_z_world_up)
                and tcp_z_world_z < tcp_z_threshold
            ):
                reasons.append("tcp_z_world_z")
            if effective_support_z is not None:
                target_clearance = float(target_pos_world[2] - effective_support_z)
                min_target_clearance = float(self.config.grasp_min_target_clearance)
                if candidate.get("family") == "side":
                    tags = candidate.get("tags") or ()
                    if "low_tabletop_side" in tags:
                        min_target_clearance = max(
                            min_target_clearance,
                            float(
                                self.config.grasp_low_tabletop_side_min_target_clearance
                            ),
                        )
                    elif candidate.get("grasp_profile") == "tall_container":
                        min_target_clearance = max(
                            min_target_clearance,
                            float(
                                self.config.grasp_tall_container_side_min_target_clearance
                            ),
                        )
                    else:
                        min_target_clearance = max(
                            min_target_clearance,
                            float(self.config.grasp_side_min_target_clearance),
                        )
                if target_clearance < min_target_clearance:
                    reasons.append("target_clearance")
                min_tcp_z = min(float(grasp_tcp_pos[2]), float(pregrasp_tcp_pos[2]))
                if min_tcp_z < effective_support_z + float(
                    self.config.grasp_min_tcp_clearance
                ):
                    reasons.append("tcp_clearance")
            else:
                target_clearance = None
                min_target_clearance = None
                min_tcp_z = None
            accessible_alignment: float | None = None
            approach_back_xy = -np.asarray(tcp_x_world[:2], dtype=float)
            approach_back_norm = float(np.linalg.norm(approach_back_xy))
            try:
                pitch_abs_deg_for_alignment = abs(
                    float(np.degrees(float(candidate.get("pitch_rad", 0.0))))
                )
            except (TypeError, ValueError):
                pitch_abs_deg_for_alignment = 180.0
            skip_accessible_alignment = (
                candidate.get("family") == "top_down"
                and pitch_abs_deg_for_alignment
                <= float(
                    self.config.grasp_skip_accessible_alignment_top_down_pitch_abs_deg
                )
            )
            if (
                accessible_side_unit is not None
                and approach_back_norm
                >= float(self.config.grasp_min_accessible_side_horizontal)
            ):
                accessible_alignment = float(
                    np.dot(approach_back_xy / approach_back_norm, accessible_side_unit)
                )
                min_accessible_alignment = (
                    self._library_candidate_min_accessible_side_alignment(
                        candidate,
                        width_safe=width_safe,
                        pitch_abs_deg=pitch_abs_deg_for_alignment,
                    )
                )
                if (
                    not skip_accessible_alignment
                ) and accessible_alignment < min_accessible_alignment:
                    reasons.append("accessible_side_alignment")
            if reasons:
                for reason in reasons:
                    rejected[reason] = rejected.get(reason, 0) + 1
                if len(rejected_examples) < 24:
                    rejected_examples.append(
                        {
                            "id": str(candidate.get("id", "")),
                            "family": str(candidate.get("family", "")),
                            "profile": str(candidate.get("grasp_profile", "")),
                            "reasons": list(reasons),
                            "target_clearance": (
                                float(target_clearance)
                                if target_clearance is not None
                                else None
                            ),
                            "min_target_clearance": (
                                float(min_target_clearance)
                                if min_target_clearance is not None
                                else None
                            ),
                            "min_tcp_z": (
                                float(min_tcp_z) if min_tcp_z is not None else None
                            ),
                            "effective_support_z": (
                                float(effective_support_z)
                                if effective_support_z is not None
                                else None
                            ),
                            "tcp_z_world_z": float(tcp_z_world_z),
                            "accessible_alignment": (
                                float(accessible_alignment)
                                if accessible_alignment is not None
                                else None
                            ),
                            "required_width": float(required_width),
                            "width_safe": bool(width_safe),
                            "tags": list(candidate.get("tags") or ()),
                        }
                    )
                continue

            if len(accepted_examples) < 24:
                accepted_examples.append(
                    {
                        "id": str(candidate.get("id", "")),
                        "family": str(candidate.get("family", "")),
                        "profile": str(candidate.get("grasp_profile", "")),
                        "score": float(candidate.get("score", 0.0)),
                        "target_clearance": (
                            float(target_clearance)
                            if target_clearance is not None
                            else None
                        ),
                        "min_target_clearance": (
                            float(min_target_clearance)
                            if min_target_clearance is not None
                            else None
                        ),
                        "min_tcp_z": float(min_tcp_z)
                        if min_tcp_z is not None
                        else None,
                        "effective_support_z": float(effective_support_z)
                        if effective_support_z is not None
                        else None,
                        "tcp_z_world_z": float(tcp_z_world_z),
                        "accessible_alignment": (
                            float(accessible_alignment)
                            if accessible_alignment is not None
                            else None
                        ),
                        "required_width": float(required_width),
                        "width_safe": bool(width_safe),
                        "tags": list(candidate.get("tags") or ()),
                    }
                )
            accepted.append(
                (
                    float(candidate.get("score", 0.0)),
                    candidate_for_runtime,
                    target_pos_world,
                    grasp_quat_world,
                    accessible_alignment,
                    width_safe,
                )
            )

        lying_tall_container_actual_for_object = (
            is_furniture
            and library_grasp_profile == "tall_container"
            and effective_support_z is not None
            and object_top_z is not None
            and object_height_z is not None
            and metadata_height > 1e-6
            and float(object_height_z) < 0.65 * metadata_height
            and isinstance(dimensions, list)
            and len(dimensions) == 3
        )
        labels_for_special_grasp = {
            str(item).lower()
            for item in (
                *(library.get("semantic_categories") or ()),
                *(library.get("fuzzy_names") or ()),
            )
        }
        use_short_flat_personal_care_special = False
        if lying_tall_container_actual_for_object and isinstance(dimensions, list):
            try:
                dim_x, dim_y, dim_z = (float(value) for value in dimensions)
                min_xy = min(dim_x, dim_y)
                max_xy = max(dim_x, dim_y)
                use_short_flat_personal_care_special = (
                    dim_z <= 0.22
                    and max_xy <= 0.095
                    and min_xy <= 0.055
                    and bool(
                        labels_for_special_grasp
                        & {
                            "bathroom",
                            "hygiene",
                            "listerine_bottle",
                            "mouthwash_bottle",
                            "oral_care_bottle",
                            "personal_care",
                            "travel_size_bottle",
                        }
                    )
                )
            except (TypeError, ValueError):
                use_short_flat_personal_care_special = False
        if lying_tall_container_actual_for_object:
            dims_arr = np.asarray(dimensions, dtype=float)
            body_rot = quat_to_matrix(body_quat)
            max_width = float(self.config.grasp_max_gripper_width)
            safe_width_limit = max_width - max(
                0.0,
                float(self.config.grasp_width_safety_margin),
            )
            width_margin = 0.006
            horizontal_axis_options: list[tuple[float, float, int, np.ndarray]] = []
            for axis_idx in range(3):
                axis_world = np.asarray(body_rot[:, axis_idx], dtype=float)
                horizontal = axis_world.copy()
                horizontal[2] = 0.0
                horizontal_norm = float(np.linalg.norm(horizontal))
                required_width = float(dims_arr[axis_idx]) + width_margin
                if horizontal_norm < 0.35 or required_width > safe_width_limit:
                    continue
                horizontal_axis_options.append(
                    (required_width, -horizontal_norm, axis_idx, horizontal)
                )
            special_debug: list[dict[str, Any]] = []
            for required_width, _neg_horizontal_norm, axis_idx, horizontal in sorted(
                horizontal_axis_options
            ):
                tcp_x_world = np.array([0.0, 0.0, -1.0], dtype=float)
                tcp_y_world = np.asarray(horizontal, dtype=float)
                tcp_y_world = tcp_y_world / max(
                    float(np.linalg.norm(tcp_y_world)),
                    1e-9,
                )
                tcp_z_world = np.cross(tcp_x_world, tcp_y_world)
                tcp_z_world = tcp_z_world / max(
                    float(np.linalg.norm(tcp_z_world)),
                    1e-9,
                )
                accessible_alignment = None
                if accessible_side_unit is not None:
                    accessible_alignment = float(
                        np.dot(tcp_z_world[:2], accessible_side_unit)
                    )
                    if accessible_alignment < 0.0:
                        tcp_y_world = -tcp_y_world
                        tcp_z_world = -tcp_z_world
                        accessible_alignment = -accessible_alignment
                grasp_rot_world = np.column_stack(
                    [tcp_x_world, tcp_y_world, tcp_z_world]
                )
                top_margin = float(self.config.furniture_top_down_grasp_top_margin)
                desired_clearance = max(
                    float(
                        self.config.furniture_world_top_down_lying_tall_container_min_clearance
                    ),
                    float(object_height_z)
                    * float(
                        self.config.furniture_world_top_down_lying_tall_container_height_fraction
                    ),
                )
                desired_z = float(effective_support_z) + desired_clearance
                if float(object_height_z) > top_margin:
                    desired_z = min(
                        desired_z,
                        float(effective_support_z)
                        + float(object_height_z)
                        - top_margin,
                    )
                desired_z = min(desired_z, float(object_top_z) - top_margin)
                target_pos_world = np.asarray(obj_center_world, dtype=float).copy()
                target_pos_world[2] = max(
                    float(target_pos_world[2]),
                    float(desired_z),
                )
                grasp_quat_world = np.asarray(
                    matrix_to_quat(grasp_rot_world),
                    dtype=float,
                )
                axis_name = "xyz"[axis_idx]
                preferred_width = 0.080
                axis_preference = 0.08 if axis_idx == 0 else 0.0
                axis_score = (
                    2.35
                    - 1.6 * abs(float(required_width) - preferred_width)
                    + 0.30 * float(accessible_alignment or 0.0)
                    + axis_preference
                )
                special_candidate: dict[str, Any] = {
                    "id": f"lying_tall_container_world_top_down_open_{axis_name}",
                    "family": "top_down",
                    "grasp_profile": "tall_container",
                    "shape_class": "tall",
                    "pitch_rad": 0.0,
                    "preferred_pitch_abs_deg": 0.0,
                    "required_width": float(required_width),
                    "tcp_depth": float(DEFAULT_TCP_DEPTH),
                    "pregrasp_offset": 0.08,
                    "score": float(axis_score),
                    "tags": [
                        "table_safe",
                        "top_down",
                        "world_top_down",
                        "lying_tall_container_actual",
                        "lying_tall_container_top_down",
                        "tall_container",
                        "tall",
                    ],
                }
                if float(required_width) <= safe_width_limit:
                    special_candidate["tags"].append("preferred_open_narrow")
                if len(accepted_examples) < 24:
                    accepted_examples.append(
                        {
                            "id": str(special_candidate["id"]),
                            "family": "top_down",
                            "profile": "tall_container",
                            "score": float(special_candidate["score"]),
                            "target_clearance": float(
                                target_pos_world[2] - float(effective_support_z)
                            ),
                            "min_target_clearance": float(
                                self.config.grasp_min_target_clearance
                            ),
                            "min_tcp_z": float(
                                target_pos_world[2] + float(DEFAULT_TCP_DEPTH)
                            ),
                            "effective_support_z": float(effective_support_z),
                            "tcp_z_world_z": float(grasp_rot_world[2, 2]),
                            "accessible_alignment": (
                                float(accessible_alignment)
                                if accessible_alignment is not None
                                else None
                            ),
                            "required_width": float(required_width),
                            "width_safe": bool(required_width <= safe_width_limit),
                            "tags": list(special_candidate["tags"]),
                        }
                    )
                accepted.append(
                    (
                        float(special_candidate["score"]),
                        special_candidate,
                        target_pos_world,
                        grasp_quat_world,
                        accessible_alignment,
                        bool(required_width <= safe_width_limit),
                    )
                )
                special_debug.append(
                    {
                        "axis": axis_name,
                        "score": float(axis_score),
                        "required_width": float(required_width),
                        "target_clearance": float(
                            target_pos_world[2] - float(effective_support_z)
                        ),
                        "accessible_alignment": (
                            float(accessible_alignment)
                            if accessible_alignment is not None
                            else None
                        ),
                        "tcp_y_world": [float(value) for value in tcp_y_world],
                        "tcp_z_world": [float(value) for value in tcp_z_world],
                    }
                )
            if special_debug:
                self.task_info["grasp_lying_tall_container_world_top_down"] = (
                    special_debug
                )
            axis_side_debug: list[dict[str, Any]] = []
            if use_short_flat_personal_care_special and accessible_side_unit is not None:
                up = np.array([0.0, 0.0, 1.0], dtype=float)
                for required_width, _neg_horizontal_norm, axis_idx, horizontal in sorted(
                    horizontal_axis_options
                ):
                    open_axis_world = np.asarray(horizontal, dtype=float)
                    open_axis_world = open_axis_world / max(
                        float(np.linalg.norm(open_axis_world)),
                        1e-9,
                    )
                    best_pose: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
                    for sign in (1.0, -1.0):
                        tcp_y_world = sign * open_axis_world
                        tcp_x_world = np.cross(tcp_y_world, up)
                        tcp_x_world = tcp_x_world / max(
                            float(np.linalg.norm(tcp_x_world)),
                            1e-9,
                        )
                        tcp_z_world = np.cross(tcp_x_world, tcp_y_world)
                        tcp_z_world = tcp_z_world / max(
                            float(np.linalg.norm(tcp_z_world)),
                            1e-9,
                        )
                        approach_back_alignment = float(
                            np.dot(-tcp_x_world[:2], accessible_side_unit)
                        )
                        if best_pose is None or approach_back_alignment > best_pose[0]:
                            best_pose = (
                                approach_back_alignment,
                                tcp_x_world,
                                tcp_y_world,
                                tcp_z_world,
                            )
                    if best_pose is None or best_pose[0] < -0.05:
                        continue
                    approach_back_alignment, tcp_x_world, tcp_y_world, tcp_z_world = (
                        best_pose
                    )
                    grasp_rot_world = np.column_stack(
                        [tcp_x_world, tcp_y_world, tcp_z_world]
                    )
                    desired_clearance = max(0.050, float(object_height_z) * 0.62)
                    top_margin = float(self.config.furniture_top_down_grasp_top_margin)
                    desired_z = min(
                        float(effective_support_z) + desired_clearance,
                        float(object_top_z) - top_margin,
                    )
                    target_pos_world = np.asarray(obj_center_world, dtype=float).copy()
                    target_pos_world[2] = max(
                        float(target_pos_world[2]),
                        float(desired_z),
                    )
                    grasp_quat_world = np.asarray(
                        matrix_to_quat(grasp_rot_world),
                        dtype=float,
                    )
                    axis_name = "xyz"[axis_idx]
                    preferred_width = 0.075
                    axis_score = (
                        2.70
                        - 1.4 * abs(float(required_width) - preferred_width)
                        + 0.35 * approach_back_alignment
                    )
                    axis_side_candidate: dict[str, Any] = {
                        "id": f"lying_tall_container_axis_side_open_{axis_name}",
                        "family": "side",
                        "grasp_profile": "tall_container",
                        "shape_class": "tall",
                        "pitch_rad": 0.0,
                        "preferred_pitch_abs_deg": 0.0,
                        "required_width": float(required_width),
                        "tcp_depth": float(DEFAULT_TCP_DEPTH),
                        "pregrasp_offset": 0.08,
                        "score": float(axis_score),
                        "tags": [
                            "side",
                            "axis_side",
                            "world_side",
                            "lying_tall_container_actual",
                            "tall_container",
                            "tall",
                        ],
                    }
                    if len(accepted_examples) < 24:
                        accepted_examples.append(
                            {
                                "id": str(axis_side_candidate["id"]),
                                "family": "side",
                                "profile": "tall_container",
                                "score": float(axis_side_candidate["score"]),
                                "target_clearance": float(
                                    target_pos_world[2] - float(effective_support_z)
                                ),
                                "min_target_clearance": float(
                                    self.config.grasp_tall_container_side_min_target_clearance
                                ),
                                "min_tcp_z": float(target_pos_world[2]),
                                "effective_support_z": float(effective_support_z),
                                "tcp_z_world_z": float(grasp_rot_world[2, 2]),
                                "accessible_alignment": float(
                                    approach_back_alignment
                                ),
                                "required_width": float(required_width),
                                "width_safe": True,
                                "tags": list(axis_side_candidate["tags"]),
                            }
                        )
                    accepted.append(
                        (
                            float(axis_side_candidate["score"]),
                            axis_side_candidate,
                            target_pos_world,
                            grasp_quat_world,
                            float(approach_back_alignment),
                            True,
                        )
                    )
                    axis_side_debug.append(
                        {
                            "axis": axis_name,
                            "score": float(axis_score),
                            "required_width": float(required_width),
                            "target_clearance": float(
                                target_pos_world[2] - float(effective_support_z)
                            ),
                            "accessible_alignment": float(approach_back_alignment),
                            "tcp_x_world": [float(value) for value in tcp_x_world],
                            "tcp_y_world": [float(value) for value in tcp_y_world],
                            "tcp_z_world": [float(value) for value in tcp_z_world],
                        }
                    )
            if axis_side_debug:
                self.task_info["grasp_lying_tall_container_axis_side"] = (
                    axis_side_debug
                )
            if accessible_side_unit is not None:
                tcp_x_world = -np.asarray(accessible_side_unit, dtype=float)
            else:
                tcp_x_world = None
            if tcp_x_world is not None:
                tcp_x_world_3d = np.array(
                    [float(tcp_x_world[0]), float(tcp_x_world[1]), 0.0],
                    dtype=float,
                )
                tcp_x_norm_3d = float(np.linalg.norm(tcp_x_world_3d))
                if tcp_x_norm_3d > 1e-6:
                    tcp_x_world_3d /= tcp_x_norm_3d
                    tcp_y_world = np.cross(
                        np.array([0.0, 0.0, 1.0], dtype=float),
                        tcp_x_world_3d,
                    )
                    tcp_y_world = tcp_y_world / max(
                        float(np.linalg.norm(tcp_y_world)),
                        1e-9,
                    )
                    tcp_z_world = np.cross(tcp_x_world_3d, tcp_y_world)
                    tcp_z_world = tcp_z_world / max(
                        float(np.linalg.norm(tcp_z_world)),
                        1e-9,
                    )
                    side_width = 0.0
                    for axis_idx in range(3):
                        side_width += abs(
                            float(np.dot(body_rot[:, axis_idx], tcp_y_world))
                        ) * float(dims_arr[axis_idx])
                    required_width = float(side_width) + width_margin
                    if required_width <= safe_width_limit:
                        grasp_rot_world = np.column_stack(
                            [tcp_x_world_3d, tcp_y_world, tcp_z_world]
                        )
                        desired_clearance = max(
                            float(
                                self.config.furniture_world_top_down_lying_tall_container_min_clearance
                            ),
                            float(object_height_z) * 0.58,
                        )
                        top_margin = float(
                            self.config.furniture_top_down_grasp_top_margin
                        )
                        desired_z = min(
                            float(effective_support_z) + desired_clearance,
                            float(object_top_z) - top_margin,
                        )
                        target_pos_world = np.asarray(
                            obj_center_world,
                            dtype=float,
                        ).copy()
                        target_pos_world[2] = max(
                            float(target_pos_world[2]),
                            float(desired_z),
                        )
                        grasp_quat_world = np.asarray(
                            matrix_to_quat(grasp_rot_world),
                            dtype=float,
                        )
                        side_candidate: dict[str, Any] = {
                            "id": "lying_tall_container_world_side",
                            "family": "side",
                            "grasp_profile": "tall_container",
                            "shape_class": "tall",
                            "pitch_rad": 0.0,
                            "preferred_pitch_abs_deg": 0.0,
                            "required_width": float(required_width),
                            "tcp_depth": float(DEFAULT_TCP_DEPTH),
                            "pregrasp_offset": 0.08,
                            "score": 2.65,
                            "tags": [
                                "side",
                                "world_side",
                                "lying_tall_container_actual",
                                "tall_container",
                                "tall",
                            ],
                        }
                        if len(accepted_examples) < 24:
                            accepted_examples.append(
                                {
                                    "id": str(side_candidate["id"]),
                                    "family": "side",
                                    "profile": "tall_container",
                                    "score": float(side_candidate["score"]),
                                    "target_clearance": float(
                                        target_pos_world[2] - float(effective_support_z)
                                    ),
                                    "min_target_clearance": float(
                                        self.config.grasp_tall_container_side_min_target_clearance
                                    ),
                                    "min_tcp_z": float(target_pos_world[2]),
                                    "effective_support_z": float(effective_support_z),
                                    "tcp_z_world_z": float(grasp_rot_world[2, 2]),
                                    "accessible_alignment": 1.0,
                                    "required_width": float(required_width),
                                    "width_safe": True,
                                    "tags": list(side_candidate["tags"]),
                                }
                            )
                        accepted.append(
                            (
                                float(side_candidate["score"]),
                                side_candidate,
                                target_pos_world,
                                grasp_quat_world,
                                1.0,
                                True,
                            )
                        )
                        self.task_info["grasp_lying_tall_container_world_side"] = {
                            "required_width": float(required_width),
                            "target_clearance": float(
                                target_pos_world[2] - float(effective_support_z)
                            ),
                            "tcp_x_world": [float(value) for value in tcp_x_world_3d],
                            "tcp_y_world": [float(value) for value in tcp_y_world],
                            "tcp_z_world": [float(value) for value in tcp_z_world],
                        }

        if round_candidate is not None:
            accepted = [item for item in accepted if ROUND_TAG in (item[1].get("tags") or ())]
            if not accepted:
                self.task_info["grasp_library_rejected"] = rejected
                raise RuntimeError("round_grasp_yaw:no_safe_side_candidate")
        self.task_info["grasp_library_status"] = "loaded"
        self.task_info["grasp_library_candidate_count"] = len(library.get("grasps", []))
        self.task_info["grasp_library_rejected"] = rejected
        self.task_info["grasp_library_rejected_examples"] = rejected_examples
        self.task_info["grasp_library_accepted_examples"] = accepted_examples
        self.task_info["grasp_library_accepted_count"] = len(accepted)
        if not accepted:
            self.task_info["grasp_library_status"] = "all_rejected"
            return None

        def _is_near_vertical_top_down(candidate: dict[str, Any]) -> bool:
            try:
                pitch_abs_deg = abs(
                    float(np.degrees(float(candidate.get("pitch_rad", 0.0))))
                )
            except (TypeError, ValueError):
                return False
            return (
                candidate.get("family") == "top_down"
                and pitch_abs_deg
                <= float(
                    self.config.grasp_skip_accessible_alignment_top_down_pitch_abs_deg
                )
            )

        width_safe_accepted = [item for item in accepted if item[5]]
        selection_pool = width_safe_accepted or accepted
        normal_top_down_pool = [
            item for item in selection_pool if not _is_near_vertical_top_down(item[1])
        ]
        if normal_top_down_pool:
            selection_pool = normal_top_down_pool
        self.task_info["grasp_library_width_safe_accepted_count"] = len(
            width_safe_accepted
        )
        self.task_info["grasp_library_width_safety_relaxed"] = not bool(
            width_safe_accepted
        )
        self.task_info["grasp_library_near_vertical_top_down_fallback"] = not bool(
            normal_top_down_pool
        )
        accepted_by_family: dict[
            str,
            list[
                tuple[
                    float,
                    dict[str, Any],
                    np.ndarray,
                    np.ndarray,
                    float | None,
                    bool,
                ]
            ],
        ] = {}
        for item in selection_pool:
            family = str(item[1].get("family", "unknown"))
            accepted_by_family.setdefault(family, []).append(item)

        def _library_selection_score(
            item: tuple[
                float,
                dict[str, Any],
                np.ndarray,
                np.ndarray,
                float | None,
                bool,
            ],
        ) -> float:
            base_score, candidate, _target, _quat, accessible_alignment, width_safe = item
            score = float(base_score)
            try:
                pitch_abs_deg = abs(float(np.degrees(float(candidate.get("pitch_rad", 0.0)))))
            except (TypeError, ValueError):
                pitch_abs_deg = float(self.config.grasp_library_pitch_target_abs_deg)
            try:
                pitch_target = float(candidate.get("preferred_pitch_abs_deg"))
            except (TypeError, ValueError):
                pitch_target = float(self.config.grasp_library_pitch_target_abs_deg)
            if not np.isfinite(pitch_target):
                pitch_target = float(self.config.grasp_library_pitch_target_abs_deg)
            pitch_weight = float(self.config.grasp_library_pitch_target_weight)
            if (
                candidate.get("family") == "top_down"
                and candidate.get("grasp_profile") == "tall_container"
            ):
                if (
                    self.config.grasp_library_tall_container_top_down_pitch_target_abs_deg
                    is not None
                ):
                    try:
                        pitch_target = float(
                            self.config.grasp_library_tall_container_top_down_pitch_target_abs_deg
                        )
                    except (TypeError, ValueError):
                        pass
                if (
                    self.config.grasp_library_tall_container_top_down_pitch_target_weight
                    is not None
                ):
                    try:
                        pitch_weight = float(
                            self.config.grasp_library_tall_container_top_down_pitch_target_weight
                        )
                    except (TypeError, ValueError):
                        pass
            pitch_excess_start = float(
                self.config.grasp_library_pitch_excess_start_deg
            )
            if (
                candidate.get("family") == "top_down"
                and candidate.get("grasp_profile") == "tall_box"
            ):
                pitch_excess_start = max(pitch_excess_start, 75.0)
            score -= float(pitch_weight) * abs(pitch_abs_deg - pitch_target)
            score -= float(self.config.grasp_library_pitch_excess_weight) * max(
                0.0,
                pitch_abs_deg - pitch_excess_start,
            )
            try:
                required_width = float(candidate.get("required_width", np.nan))
            except (TypeError, ValueError):
                required_width = float("nan")
            if (
                candidate.get("family") == "top_down"
                and candidate.get("grasp_profile") == "boxy_packaging"
            ):
                score -= float(
                    self.config.grasp_library_boxy_packaging_low_pitch_weight
                ) * max(
                    0.0,
                    float(self.config.grasp_library_boxy_packaging_low_pitch_start_deg)
                    - pitch_abs_deg,
                )
                if (
                    np.isfinite(required_width)
                    and required_width
                    >= float(
                        self.config.grasp_library_boxy_packaging_wide_top_down_width_threshold
                    )
                    and "wide_required_width" in (candidate.get("tags") or ())
                ):
                    score -= float(
                        self.config.grasp_library_boxy_packaging_wide_top_down_penalty
                    )
            try:
                tcp_z_world_z = float(quat_to_matrix(_quat)[2, 2])
            except Exception:
                tcp_z_world_z = -1.0
            min_tcp_z_world_z = max(
                0.0,
                float(self.config.grasp_library_min_tcp_z_world_z),
            )
            if candidate.get("family") == "top_down":
                min_tcp_z_world_z = max(
                    min_tcp_z_world_z,
                    float(self.config.grasp_top_down_min_tcp_z_world_z),
                )
            if tcp_z_world_z < min_tcp_z_world_z:
                score -= float(self.config.grasp_library_tcp_z_world_z_weight) * (
                    (min_tcp_z_world_z - tcp_z_world_z)
                    / max(min_tcp_z_world_z, 1e-6)
                )
            if (accessible_alignment is not None
                    and ROUND_TAG not in (candidate.get("tags") or ())
                    and not _is_near_vertical_top_down(candidate)):
                score += (
                    float(self.config.grasp_library_accessible_alignment_weight)
                    * float(accessible_alignment)
                )
            if (
                candidate.get("family") == "side"
                and candidate.get("grasp_profile") == "tall_box"
                and np.isfinite(required_width)
                and required_width
                >= float(self.config.grasp_library_wide_side_width_threshold)
            ):
                score -= float(self.config.grasp_library_wide_side_penalty)
            if (
                candidate.get("family") == "side"
                and candidate.get("grasp_profile") == "tall_container"
            ):
                score -= float(
                    self.config.grasp_library_tall_container_side_penalty
                )
                if (
                    np.isfinite(required_width)
                    and required_width
                    <= float(
                        self.config.grasp_library_narrow_tall_container_side_width_threshold
                    )
                ):
                    score -= float(
                        self.config.grasp_library_narrow_tall_container_side_penalty
                    )
            if (
                candidate.get("family") == "top_down"
                and candidate.get("grasp_profile") == "tall_container"
                and np.isfinite(required_width)
                and required_width
                >= float(
                    self.config.grasp_library_tall_container_wide_top_down_width_threshold
                )
            ):
                score -= float(
                    self.config.grasp_library_tall_container_wide_top_down_penalty
                )
            if not width_safe:
                score -= float(self.config.grasp_library_width_unsafe_penalty)
            return float(score)

        selection_ranked = sorted(
            selection_pool,
            key=lambda item: (
                -_library_selection_score(item),
                str(item[1].get("family", "")),
                str(item[1].get("id", "")),
            ),
        )
        # A matched clean hint is a search priority, not a geometry override.
        # Reorder only candidates that survived the current pose's filters.
        hint = self.task_info.get("recovery_clean_hint") or {}
        if (
            self.task_info.get("episode_variant") == "recovery"
            and self.task_info.get("intervention_type") == "target_object_switch"
            and hint.get("object_id") == self._target_object_id()
            and hint.get("grasp_candidate_id")
            and not isinstance(self.task_info.get(COVERAGE_KEY), dict)
        ):
            preferred_id = hint["grasp_candidate_id"]
            matched = any(item[1].get("id") == preferred_id for item in selection_ranked)
            self.task_info["recovery_clean_grasp_priority"] = {
                "candidate_id": preferred_id,
                "available_after_geometry_filters": matched,
            }
            if matched:
                # Keep the normal best grasp first: a different hinted grasp
                # can hide a nearby feasible stand and inflate switch difficulty.
                # Prefer the clean grasp only among fallback candidates.
                natural_id = selection_ranked[0][1].get("id")
                selection_ranked.sort(key=lambda item: (
                    item[1].get("id") != natural_id,
                    item[1].get("id") != preferred_id,
                ))
        # A caller retrying the same initial state demotes grasps that already
        # failed there; they stay available as the last fallback. Empty by default.
        demoted = tuple(getattr(self, "grasp_selection_demoted_ids", ()) or ())
        if demoted:
            selection_ranked.sort(key=lambda item: item[1].get("id") in demoted)
            self.task_info["grasp_selection_demoted_ids"] = list(demoted)
        from .grasp_depth import make_region

        ranked_runtime_candidates: list[dict[str, Any]] = []
        for rank, item in enumerate(selection_ranked[:16]):
            base_score, runtime_candidate, runtime_target, runtime_quat, runtime_alignment, runtime_width_safe = item
            runtime_tcp_depth = float(
                max(self._library_candidate_tcp_depth(runtime_candidate), 0.0)
            )
            runtime_tcp_x_world = quat_to_matrix(
                np.asarray(runtime_quat, dtype=float)
            )[:, 0]
            runtime_nominal_tcp_world = (
                np.asarray(runtime_target, dtype=float)
                - runtime_tcp_depth * runtime_tcp_x_world
            )
            runtime_nominal_obj_to_tcp = float(
                np.linalg.norm(
                    np.asarray(obj_center_world, dtype=float)
                    - runtime_nominal_tcp_world
                )
            )
            runtime_profile_min_threshold = (
                self._library_grasp_profile_threshold_min(runtime_candidate)
            )
            runtime_grasp_point_local = self._world_point_to_target_local(
                target_state, np.asarray(runtime_target, dtype=float)
            )
            runtime_nominal_tcp_local = self._world_point_to_target_local(
                target_state, runtime_nominal_tcp_world
            )
            runtime_dynamic_threshold = runtime_nominal_obj_to_tcp + max(
                0.0,
                float(self.config.pick_grasp_dist_threshold_margin),
            )
            runtime_dynamic_threshold = max(
                float(self.config.pick_grasp_dist_threshold),
                runtime_profile_min_threshold,
                runtime_dynamic_threshold,
            )
            runtime_dynamic_threshold = min(
                float(self.config.pick_grasp_dist_threshold_max),
                runtime_dynamic_threshold,
            )
            runtime_tags = list(runtime_candidate.get("tags", []))
            runtime_selected = {
                "id": runtime_candidate.get("id"),
                "family": runtime_candidate.get("family"),
                "score": float(base_score),
                "selection_score": float(_library_selection_score(item)),
                "pitch_abs_deg": abs(
                    float(
                        np.degrees(float(runtime_candidate.get("pitch_rad", 0.0)))
                    )
                ),
                "tcp_z_world_z": float(quat_to_matrix(runtime_quat)[2, 2]),
                "required_width": float(runtime_candidate.get("required_width", 0.0)),
                "preferred_pitch_abs_deg": float(
                    runtime_candidate.get("preferred_pitch_abs_deg", 0.0)
                ),
                "grasp_profile": runtime_candidate.get("grasp_profile"),
                "shape_class": runtime_candidate.get("shape_class"),
                "tags": runtime_tags,
                "source": "grasp_library",
            }
            ranked_runtime_candidates.append(
                {
                    "rank": int(rank),
                    "id": runtime_candidate.get("id"),
                    "family": runtime_candidate.get("family"),
                    "score": float(base_score),
                    "selection_score": float(_library_selection_score(item)),
                    "accessible_alignment": (
                        None
                        if runtime_alignment is None
                        else float(runtime_alignment)
                    ),
                    "selected_grasp_accessible_side_alignment": (
                        None
                        if runtime_alignment is None
                        else float(runtime_alignment)
                    ),
                    "width_safe": bool(runtime_width_safe),
                    "target_pos": [float(value) for value in runtime_target],
                    "target_grasp_quat_xyzw": [
                        float(value) for value in runtime_quat
                    ],
                    "target_grasp_pitch": float(
                        runtime_candidate.get("pitch_rad", 0.0)
                    ),
                    "target_gripper_width": float(
                        runtime_candidate.get(
                            "required_width",
                            self.config.init_gripper_width,
                        )
                    ),
                    "target_grasp_tcp_depth": float(runtime_tcp_depth),
                    "target_grasp_nominal_obj_to_tcp": float(
                        runtime_nominal_obj_to_tcp
                    ),
                    "grasp_region": make_region(
                        self._target_prim_path, runtime_selected, runtime_grasp_point_local
                    ) if runtime_grasp_point_local is not None else None,
                    "target_grasp_point_local_offset": runtime_grasp_point_local,
                    "target_grasp_nominal_tcp_local_offset": (
                        runtime_nominal_tcp_local
                    ),
                    "target_grasp_dist_threshold": float(
                        runtime_dynamic_threshold
                    ),
                    "target_grasp_dist_threshold_profile_min": float(
                        runtime_profile_min_threshold
                    ),
                    "target_pregrasp_offset": float(
                        runtime_candidate.get("pregrasp_offset", 0.05)
                    ),
                    "top_down_reachable_edge_bias": runtime_candidate.get(
                        "_top_down_reachable_edge_bias"
                    ),
                    "selected_grasp_candidate": runtime_selected,
                }
            )
        self.task_info["grasp_library_ranked_candidates"] = ranked_runtime_candidates
        family_candidates = selection_ranked
        selected_index = 0
        (
            score,
            candidate,
            target_pos_world,
            grasp_quat_world,
            accessible_alignment,
            width_safe,
        ) = family_candidates[selected_index]
        selection_score = _library_selection_score(family_candidates[selected_index])
        selected_lying_tall_container_actual = (
            is_furniture
            and candidate.get("grasp_profile") == "tall_container"
            and effective_support_z is not None
            and object_top_z is not None
            and object_height_z is not None
            and metadata_height > 1e-6
            and float(object_height_z) < 0.65 * metadata_height
        )
        if effective_support_z is not None:
            self.task_info["selected_grasp_target_clearance"] = float(
                target_pos_world[2] - float(effective_support_z)
            )
        self.task_info["grasp_lying_tall_container_actual"] = bool(
            selected_lying_tall_container_actual
        )
        self.task_info["grasp_library_selection"] = "best_score_pitch_filtered"
        self.task_info["grasp_library_accepted_families"] = {
            name: len(items) for name, items in accepted_by_family.items()
        }
        if accessible_alignment is not None:
            self.task_info["selected_grasp_accessible_side_alignment"] = float(
                accessible_alignment
            )
        selected_side_inset_adjustment = candidate.get(
            "_side_surface_inset_adjustment"
        )
        if selected_side_inset_adjustment is not None:
            self.task_info["grasp_side_surface_inset_adjustment"] = (
                selected_side_inset_adjustment
            )
        selected_reachable_edge_bias = candidate.get(
            "_top_down_reachable_edge_bias"
        )
        if selected_reachable_edge_bias is not None:
            self.task_info["grasp_top_down_reachable_edge_bias"] = (
                selected_reachable_edge_bias
            )
        self.task_info["selected_grasp_width_safe"] = bool(width_safe)
        selected_tags = list(candidate.get("tags", []))
        if selected_lying_tall_container_actual:
            selected_tags.append("lying_tall_container_actual")
            if candidate.get("family") == "top_down":
                selected_tags.append("lying_tall_container_top_down")
        self.task_info["selected_grasp_candidate"] = {
            "id": candidate.get("id"),
            "family": candidate.get("family"),
            "score": float(score),
            "selection_score": float(selection_score),
            "pitch_abs_deg": abs(
                float(np.degrees(float(candidate.get("pitch_rad", 0.0))))
            ),
            "tcp_z_world_z": float(quat_to_matrix(grasp_quat_world)[2, 2]),
            "required_width": float(candidate.get("required_width", 0.0)),
            "preferred_pitch_abs_deg": float(
                candidate.get("preferred_pitch_abs_deg", 0.0)
            ),
            "grasp_profile": candidate.get("grasp_profile"),
            "shape_class": candidate.get("shape_class"),
            "tags": selected_tags,
            "source": "grasp_library",
        }
        loguru_logger.info(
            "MomanipBasePickTask selected grasp: object={} profile={} "
            "family={} id={} pitch_abs={:.1f} tcp_z_world_z={:.3f} "
            "width={:.3f} score={:.3f}",
            self._target_object_id(),
            candidate.get("grasp_profile"),
            candidate.get("family"),
            candidate.get("id"),
            abs(float(np.degrees(float(candidate.get("pitch_rad", 0.0))))),
            float(quat_to_matrix(grasp_quat_world)[2, 2]),
            float(candidate.get("required_width", 0.0)),
            float(selection_score),
        )
        return candidate, target_pos_world, grasp_quat_world, float(score)

    def _update_grasp_target(
        self,
        snapshot: PhysicsSnapshot,
        info: dict[str, Any],
        *,
        force_reselect: bool = False,
    ) -> None:
        """跟踪物品位姿；落稳后（z 稳定）冻结 target 并计算抓取姿态。

        target 位置 = 物品中心（rigid body 世界位置）。
        target 姿态：TCP y 轴对齐物品 ±x（选投影在底盘 +x 的那个），TCP x 轴对齐
        物品 -z，再绕 TCP y 轴随机旋转 -10~-20°。
        """
        if self.task_info.get("target_ready", False) and not force_reselect:
            return  # 已冻结，不再更新

        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        robot_world_pose = info.get("robot_world_pose")
        if target_state is None or robot_world_pose is None:
            return
        obj_quat_xyzw = np.asarray(target_state.orientation, dtype=float)
        # 抓取目标用物体几何中心（非 body 原点"默认 0 点"），供 planner 沿 TCP x 后退定位。
        obj_pos = self._target_center_world(snapshot)
        if obj_pos is None:
            return
        # 落稳前每步跟踪物品位姿与 _target_place_z（成功判定基线随物品移动）。
        self.task_info["target_pos"] = obj_pos.tolist()
        self.task_info["target_quat_xyzw"] = obj_quat_xyzw.tolist()
        self._target_place_z = float(obj_pos[2])

        z = float(obj_pos[2])
        if (
            self._prev_target_z is not None
            and abs(z - self._prev_target_z) < self.config.target_z_stable_tol
        ):
            self._target_z_stable_count += 1
        else:
            self._target_z_stable_count = 0
        self._prev_target_z = z
        pose_stability = self._target_pose_window.update(obj_pos, obj_quat_xyzw)
        self.task_info["target_pose_stability"] = pose_stability
        settled = force_reselect or (
            self.step_count >= self.config.settle_steps
            and self._target_z_stable_count >= self.config.target_z_stable_steps
            and pose_stability["stable"]
        )
        if not settled:
            return

        library_grasp = self._select_library_grasp(
            target_state=target_state,
            robot_world_pose=robot_world_pose,
            obj_center_world=obj_pos,
        )
        if library_grasp is not None:
            candidate, target_pos_world, grasp_quat_xyzw, _score = library_grasp
            tcp_depth = float(
                max(self._library_candidate_tcp_depth(candidate), 0.0)
            )
            tcp_x_world = quat_to_matrix(np.asarray(grasp_quat_xyzw, dtype=float))[:, 0]
            nominal_tcp_world = (
                np.asarray(target_pos_world, dtype=float) - tcp_depth * tcp_x_world
            )
            nominal_obj_to_tcp = float(
                np.linalg.norm(np.asarray(obj_pos, dtype=float) - nominal_tcp_world)
            )
            profile_min_threshold = self._library_grasp_profile_threshold_min(candidate)
            dynamic_threshold = nominal_obj_to_tcp + max(
                0.0,
                float(self.config.pick_grasp_dist_threshold_margin),
            )
            dynamic_threshold = max(
                float(self.config.pick_grasp_dist_threshold),
                profile_min_threshold,
                dynamic_threshold,
            )
            dynamic_threshold = min(
                float(self.config.pick_grasp_dist_threshold_max),
                dynamic_threshold,
            )
            self.task_info["target_pos"] = target_pos_world.tolist()
            self.task_info["target_quat_xyzw"] = obj_quat_xyzw.tolist()
            self.task_info["target_grasp_quat_xyzw"] = list(grasp_quat_xyzw)
            self.task_info["target_grasp_pitch"] = float(
                candidate.get("pitch_rad", 0.0)
            )
            self.task_info["target_gripper_width"] = float(
                candidate.get("required_width", self.config.init_gripper_width)
            )
            self.task_info["target_grasp_tcp_depth"] = float(
                tcp_depth
            )
            self.task_info["target_grasp_nominal_obj_to_tcp"] = nominal_obj_to_tcp
            grasp_point_local = self._world_point_to_target_local(
                target_state, np.asarray(target_pos_world, dtype=float)
            )
            nominal_tcp_local = self._world_point_to_target_local(
                target_state, nominal_tcp_world
            )
            if grasp_point_local is not None:
                self.task_info["target_grasp_point_local_offset"] = grasp_point_local
            if nominal_tcp_local is not None:
                self.task_info["target_grasp_nominal_tcp_local_offset"] = (
                    nominal_tcp_local
                )
            self.task_info["target_grasp_dist_threshold"] = float(dynamic_threshold)
            self.task_info["target_grasp_dist_threshold_profile_min"] = float(
                profile_min_threshold
            )
            self.task_info["target_pregrasp_offset"] = float(
                candidate.get("pregrasp_offset", 0.05)
            )
            self._freeze_grasp_depth_region()
            self.task_info["target_ready"] = True
            return

        self.task_info["selected_grasp_candidate"] = {
            "id": "heuristic_top_down",
            "family": "heuristic",
            "score": 0.0,
            "source": "fallback_heuristic",
        }

        # 物品落稳，计算抓取姿态并冻结。
        base_quat_xyzw = np.asarray(robot_world_pose[1], dtype=float)
        R_w_obj = quat_to_matrix(obj_quat_xyzw)
        R_w_base = quat_to_matrix(base_quat_xyzw)

        # 抓取基础姿态（不依赖物体 z 朝向，物体翻面也成立）：
        #   TCP x(接近轴) = 世界 -z（始终俯抓向下）
        #   TCP y(夹爪开合) = 物体 x 轴的水平投影方向，sign 选投影到 spawn 底盘 +x
        #   TCP z = TCP x × TCP y（右手系）
        # 物体 x 近垂直时退用物体 y 的水平投影；再退化用底盘 +x 兜底。
        approach = np.array([0.0, 0.0, -1.0], dtype=float)
        base_x_world = R_w_base[:, 0]
        h = R_w_obj[:, 0].copy()
        h[2] = 0.0
        if float(np.linalg.norm(h)) < 1e-6:
            h = R_w_obj[:, 1].copy()
            h[2] = 0.0
        if float(np.linalg.norm(h)) < 1e-6:
            h = base_x_world.copy()
            h[2] = 0.0
        h = h / float(np.linalg.norm(h))
        sign = 1.0 if float(np.dot(h, base_x_world)) >= 0.0 else -1.0
        tcp_y = sign * h
        tcp_z = np.cross(approach, tcp_y)
        tcp_z = tcp_z / float(np.linalg.norm(tcp_z))
        R_w_tcp_base = np.column_stack([approach, tcp_y, tcp_z])

        theta = float(
            self._rng.uniform(
                np.radians(self.config.grasp_pitch_deg_min),
                np.radians(self.config.grasp_pitch_deg_max),
            )
        )
        c, s = np.cos(theta), np.sin(theta)
        R_y = np.array(
            [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float
        )
        # 绕 TCP y 轴旋转（局部，右乘）。
        R_w_tcp = R_w_tcp_base @ R_y
        grasp_quat_xyzw = matrix_to_quat(R_w_tcp)

        if (
            self.config.furniture_top_down_adjust_target_z
            and self.task_info.get("target_placement_mode") != _PLACEMENT_FLOOR
            and self.task_info.get("target_support_z") is not None
        ):
            obj_pos = np.asarray(obj_pos, dtype=float).copy()
            obj_pos[2] = self._tabletop_top_down_target_z(
                current_z=float(obj_pos[2]),
                support_z=float(self.task_info["target_support_z"]),
            )
            self.task_info["selected_grasp_target_clearance"] = float(
                obj_pos[2] - float(self.task_info["target_support_z"])
            )

        self.task_info["target_pos"] = obj_pos.tolist()
        self.task_info["target_quat_xyzw"] = obj_quat_xyzw.tolist()
        self.task_info["target_grasp_quat_xyzw"] = list(grasp_quat_xyzw)
        self.task_info["target_grasp_tcp_depth"] = float(self.config.grasp_min_tcp_depth)
        self.task_info["target_pregrasp_offset"] = 0.05
        # 暴露 pitch 角（绕 TCP y 的随机量），供 planner 翻腕时"先翻 z 再重施 pitch"（不镜像 pitch）。
        self.task_info["target_grasp_pitch"] = theta
        tcp_x_world = quat_to_matrix(np.asarray(grasp_quat_xyzw, dtype=float))[:, 0]
        nominal_tcp_world = (
            np.asarray(obj_pos, dtype=float)
            - float(self.config.grasp_min_tcp_depth) * tcp_x_world
        )
        grasp_point_local = self._world_point_to_target_local(target_state, obj_pos)
        nominal_tcp_local = self._world_point_to_target_local(
            target_state, nominal_tcp_world
        )
        if grasp_point_local is not None:
            self.task_info["target_grasp_point_local_offset"] = grasp_point_local
        if nominal_tcp_local is not None:
            self.task_info["target_grasp_nominal_tcp_local_offset"] = nominal_tcp_local
        self._freeze_grasp_depth_region()
        self.task_info["target_ready"] = True

    def _freeze_grasp_depth_region(self) -> None:
        from .grasp_depth import make_region, REGION_KEY, REPORT_KEY

        self.task_info.pop(REGION_KEY, None)
        self.task_info.pop(REPORT_KEY, None)
        self.task_info.pop("grasp_resolution", None)
        self.task_info.pop("grasp_depth_planning_cap_m", None)
        self.task_info.pop("grasp_depth_planning_retries", None)
        self.task_info.pop("grasp_execution", None)
        self._grasp_depth_observer = None
        self._grasp_execution_monitor = None
        anchor = self.task_info.get("target_grasp_point_local_offset")
        if anchor is not None:
            self.task_info[REGION_KEY] = make_region(
                self._target_prim_path, self.task_info.get("selected_grasp_candidate"), anchor
            )

    def _library_grasp_profile_threshold_min(self, candidate: dict[str, Any]) -> float:
        base_min = max(
            float(self.config.pick_grasp_dist_threshold),
            float(self.config.pick_grasp_dist_threshold_library_min),
        )
        profile = str(candidate.get("grasp_profile") or "")
        family = str(candidate.get("family") or "")
        profile_min = {
            "boxy_packaging": 0.095,
            "long_packaging": 0.120,
            "flat_packaging": 0.090,
            "tall_box": 0.095,
            "tall_container": 0.090,
            "generic_object": 0.090,
        }.get(profile, base_min)
        if family == "side":
            profile_min = min(profile_min, 0.090)
        return float(
            min(
                float(self.config.pick_grasp_dist_threshold_max),
                max(base_min, profile_min),
            )
        )

    def _tabletop_top_down_target_z(
        self,
        *,
        current_z: float,
        support_z: float,
        object_top_z: float | None = None,
        object_height_z: float | None = None,
    ) -> float:
        desired_clearance = float(
            self.config.furniture_top_down_grasp_min_target_clearance
        )
        if object_height_z is not None and object_height_z > 0.0:
            desired_clearance = max(
                desired_clearance,
                float(object_height_z)
                * float(self.config.furniture_top_down_grasp_height_fraction),
            )
        desired_z = float(support_z) + desired_clearance
        top_margin = float(self.config.furniture_top_down_grasp_top_margin)
        if object_height_z is not None and object_height_z > top_margin:
            desired_z = min(desired_z, float(support_z) + object_height_z - top_margin)
        if object_top_z is not None:
            desired_z = min(desired_z, float(object_top_z) - top_margin)
        return max(float(current_z), desired_z)

    def _compute_target_center_offset_local(
        self,
        simulator: Any,
    ) -> np.ndarray | None:
        """物体几何中心相对 body 原点的局部 offset（刚体常量）。

        用世界 AABB 中心反解：offset = R_base^T @ (aabb_center_world - body_pos_world)。
        对中心对称物体（遥控器近似长方体）该量为常量、与朝向无关，落稳/翻滚后仍精确。
        复用 FurnitureSurfaceSampler._get_body_aabb 枚举 geom 算世界 AABB。
        """
        try:
            min_xyz, max_xyz = FurnitureSurfaceSampler._get_body_aabb(
                simulator, self._target_prim_path
            )
        except Exception:
            return None
        aabb_center = (
            np.asarray(min_xyz, dtype=float) + np.asarray(max_xyz, dtype=float)
        ) / 2.0
        obj = simulator.get_object(self._target_prim_path)
        body_pos, body_quat_xyzw = obj.get_world_pose()
        body_pos = np.asarray(body_pos, dtype=float)
        r_base = quat_to_matrix(np.asarray(body_quat_xyzw, dtype=float))
        return r_base.T @ (aabb_center - body_pos)

    def _target_center_world(
        self,
        snapshot: PhysicsSnapshot,
    ) -> np.ndarray | None:
        """物体几何中心世界位置 = body 原点 + R_base @ offset_local。

        用 snapshot 的 body pose 实时还原，物品被抓/移动时中心实时跟随。
        """
        if self._target_center_offset_local is None:
            return None
        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        if target_state is None:
            return None
        body_pos = np.asarray(target_state.position, dtype=float)
        r_base = quat_to_matrix(np.asarray(target_state.orientation, dtype=float))
        return body_pos + r_base @ self._target_center_offset_local

    def _world_point_to_target_local(
        self,
        target_state: Any,
        point_world: np.ndarray,
    ) -> list[float] | None:
        if target_state is None:
            return None
        point = np.asarray(point_world, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return None
        body_pos = np.asarray(target_state.position, dtype=float)
        r_base = quat_to_matrix(np.asarray(target_state.orientation, dtype=float))
        local = r_base.T @ (point - body_pos)
        return [float(value) for value in local]

    def _target_local_point_world(
        self,
        snapshot: PhysicsSnapshot,
        key: str,
    ) -> np.ndarray | None:
        local_raw = self.task_info.get(key)
        if local_raw is None:
            return None
        try:
            local = np.asarray(local_raw, dtype=float)
        except (TypeError, ValueError):
            return None
        if local.shape != (3,) or not np.all(np.isfinite(local)):
            return None
        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        if target_state is None:
            return None
        body_pos = np.asarray(target_state.position, dtype=float)
        r_base = quat_to_matrix(np.asarray(target_state.orientation, dtype=float))
        return body_pos + r_base @ local

    def _target_nominal_tcp_world(
        self,
        snapshot: PhysicsSnapshot,
    ) -> np.ndarray | None:
        resolution = self.task_info.get("grasp_resolution") or {}
        if self.config.grasp_depth_strategy == "unified" and resolution.get("status") == "resolved":
            return self._target_local_vector_world(snapshot, np.asarray(resolution["tcp_local_m"]))
        point_local = self._task_info_vector3("target_grasp_point_local_offset")
        target_quat = self._task_info_vector4("target_quat_xyzw")
        grasp_quat = self._task_info_vector4("target_grasp_quat_xyzw")
        tcp_depth_raw = self.task_info.get("target_grasp_tcp_depth")
        try:
            tcp_depth = float(tcp_depth_raw)
        except (TypeError, ValueError):
            tcp_depth = float(self.config.grasp_min_tcp_depth)
        if (
            point_local is not None
            and target_quat is not None
            and grasp_quat is not None
            and np.isfinite(tcp_depth)
        ):
            target_rot = quat_to_matrix(target_quat)
            grasp_rot = quat_to_matrix(grasp_quat)
            tcp_x_local = target_rot.T @ grasp_rot[:, 0]
            nominal_tcp_local = point_local - max(0.0, tcp_depth) * tcp_x_local
            self.task_info["target_grasp_nominal_tcp_local_offset"] = [
                float(value) for value in nominal_tcp_local
            ]
            return self._target_local_vector_world(snapshot, nominal_tcp_local)
        return self._target_local_point_world(
            snapshot, "target_grasp_nominal_tcp_local_offset"
        )

    def _target_local_vector_world(
        self,
        snapshot: PhysicsSnapshot,
        local: np.ndarray,
    ) -> np.ndarray | None:
        local = np.asarray(local, dtype=float)
        if local.shape != (3,) or not np.all(np.isfinite(local)):
            return None
        target_state = find_rigid_body_state(snapshot, self._target_prim_path)
        if target_state is None:
            return None
        body_pos = np.asarray(target_state.position, dtype=float)
        r_base = quat_to_matrix(np.asarray(target_state.orientation, dtype=float))
        return body_pos + r_base @ local

    def _task_info_vector3(self, key: str) -> np.ndarray | None:
        return self._task_info_vector(key, size=3)

    def _task_info_vector4(self, key: str) -> np.ndarray | None:
        return self._task_info_vector(key, size=4)

    def _task_info_vector(self, key: str, *, size: int) -> np.ndarray | None:
        raw = self.task_info.get(key)
        if raw is None:
            return None
        try:
            value = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            return None
        if value.shape != (size,) or not np.all(np.isfinite(value)):
            return None
        return value

    def _right_eef_pos_world(
        self,
        snapshot: PhysicsSnapshot,
    ) -> np.ndarray | None:
        eef_state = find_rigid_body_state(
            snapshot, str(self.config.right_eef_prim_path)
        )
        if eef_state is None:
            return None
        return np.asarray(eef_state.position, dtype=float)

    def _eef_rest_metrics(self, position, info):
        from long_horizon_vla.utils.momanip_eef_rest import position_metrics
        return position_metrics(
            position, self.config.right_eef_base_pos_target,
            self.config.right_eef_base_pos_tolerance,
            planned_target=info.get("planned_right_eef_reset_pos_base",
                                    self.task_info.get("planned_right_eef_reset_pos_base")),
            allow_planned_target=self.config.right_eef_rest_use_planned_target,
        )

    def _right_eef_pos_in_base(
        self,
        snapshot: PhysicsSnapshot,
        info: dict[str, Any],
    ) -> np.ndarray | None:
        # 将右手 TCP 世界位置转换到底盘坐标系。
        robot_world_pose = info.get("robot_world_pose")
        if robot_world_pose is None:
            return None
        eef_pos_world = self._right_eef_pos_world(snapshot)
        if eef_pos_world is None:
            return None
        base_pos = np.asarray(robot_world_pose[0], dtype=float)
        base_quat_xyzw = np.asarray(robot_world_pose[1], dtype=float)
        base_pose_mat = make_transform(base_pos, quat_to_matrix(base_quat_xyzw))
        eef_pose_world = make_transform(eef_pos_world, np.eye(3, dtype=float))
        eef_pose_base = invert_transform(base_pose_mat) @ eef_pose_world
        return np.asarray(eef_pose_base[:3, 3], dtype=float)

    def _reset_group_joint_error(self, snapshot: PhysicsSnapshot,
                                 info: dict[str, Any], group: str) -> float | None:
        names = ([f"leg_joint{i}" for i in range(1, 6)] if group == "torso"
                 else [f"left_arm_joint{i}" for i in range(1, 8)])
        positions = joint_position_map(find_joint_state(
            snapshot, str(info.get("robot_prim_path", "/World/robot"))))
        planned = info.get(f"planned_{group}_reset_joints",
                           self.task_info.get(f"planned_{group}_reset_joints"))
        targets = planned if isinstance(planned, dict) else self._INIT_JOINT_POSITIONS
        values = np.asarray([positions.get(n, np.nan) for n in names], dtype=float)
        target = np.asarray([targets.get(n, np.nan) for n in names], dtype=float)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(target)):
            return None
        return float(np.max(np.abs(values - target)))

    def _right_arm_reset_joint_error(
        self,
        snapshot: PhysicsSnapshot,
        info: dict[str, Any],
    ) -> float | None:
        robot_prim_path = str(info.get("robot_prim_path", "/World/robot"))
        joint_state = find_joint_state(snapshot, robot_prim_path)
        positions = joint_position_map(joint_state)
        planned_reset = info.get("planned_right_arm_reset_joints")
        if planned_reset is None:
            planned_reset = self.task_info.get("planned_right_arm_reset_joints")
        planned_reset_arr = (
            np.asarray(planned_reset, dtype=float)
            if planned_reset is not None
            else None
        )
        if planned_reset_arr is not None and planned_reset_arr.shape != (7,):
            planned_reset_arr = None
        errors: list[float] = []
        for idx in range(1, 8):
            name = f"right_arm_joint{idx}"
            if name not in positions or name not in self._INIT_JOINT_POSITIONS:
                return None
            target = (
                float(planned_reset_arr[idx - 1])
                if planned_reset_arr is not None
                else float(self._INIT_JOINT_POSITIONS[name])
            )
            errors.append(
                abs(float(positions[name]) - target)
            )
        return max(errors) if errors and np.all(np.isfinite(errors)) else None


__all__ = ["MomanipBasePickTask", "MomanipBasePickTaskConfig"]
