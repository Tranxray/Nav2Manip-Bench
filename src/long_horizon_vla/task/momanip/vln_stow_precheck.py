"""Check the clean local stow before committing to distant navigation."""

from copy import copy

import numpy as np
from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth

from long_horizon_vla.solver.ik_pyroki_plan import PyrokiPlanner
from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile
from .base_pick_task import _CHASSIS_Z


def precheck_local_stow(task, *, route, start_yaw, final_yaw, target_xy, placement_mode):
    """Reuse online projection with configured clean joints, without live writes.

    This predicts commanded geometry only. The online check still uses measured
    joints after navigation and remains authoritative for execution.
    """
    env = getattr(task, "_vln_reset_precheck_env", None)
    agent = getattr(task, "agent", None)
    robot = getattr(env, "plan_robot", None)
    collision = getattr(env, "plan_robot_coll", None)
    if agent is None or robot is None or collision is None:
        return False, {"ok": False, "reason": "stow_precheck_model_unavailable"}
    cfg = agent.config
    if not (
        placement_mode != "floor"
        and cfg.base_nav_pre_stow_enabled
        and cfg.base_nav_stow_overlap_enabled
        and cfg.base_nav_pre_stow_use_fixed_right_arm_joints
        and cfg.base_nav_stow_overlap_distance_reference == "platform_edge"
    ):
        return True, {
            "ok": True, "skipped": True,
            "reason": "stow_precheck_requires_fixed_platform_edge_overlap",
        }
    probe = copy(agent)
    probe.env = env
    # Match execution: the shared pick projection checks dynamic obstacles
    # before the additional VLN scene projection. Chassis route validation
    # alone does not cover the moving arm and grippers.
    probe._vln_stage = "pick_approach"
    probe.planner = PyrokiPlanner(
        planning_robot=robot, ik_backend=cfg.ik_backend,
        robot_coll=collision, world_coll=[],
    )
    info = dict(task.task_info)
    info.update(env=env, planning=robot, self_collision=collision)
    for key in ("base_nav_stow_overlap_start_frame_override",
                "base_nav_stow_overlap_trigger_distance_override"):
        info.pop(key, None)
    obb = getattr(task, "_active_platform_obb", None)
    if obb is not None:
        center, axes, half = obb
        info.update(active_platform_obb_center_xy=np.asarray(center).tolist(),
                    active_platform_obb_axes_xy=np.asarray(axes).tolist(),
                    active_platform_obb_half_extents_xy=np.asarray(half).tolist())
    support_z = getattr(task, "_last_target_support_z", None)
    if support_z is None:
        return False, {"ok": False, "reason": "stow_precheck_support_unavailable"}
    info["target_support_z"] = float(support_z)
    initial_joints = dict(task._INIT_JOINT_POSITIONS)
    profile = get_momanip_galbot_asset_profile()
    initial_joints[profile.right_gripper_joint] = desc_gripper_width_to_angle_depth(
        float(task.config.init_gripper_width)
    )[0]
    initial_joints[profile.left_gripper_joint] = desc_gripper_width_to_angle_depth(0.0)[0]
    initial = probe._extract_joint_vector(initial_joints, cfg.whole_joints)
    close_gripper = probe._base_nav_right_gripper_should_close(info)
    if close_gripper:
        initial = probe._with_closed_navigation_grippers_q(initial)
    positions = np.column_stack((np.asarray(route)[:, :2], np.full(len(route), _CHASSIS_Z)))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1))]
    fraction = lengths / lengths[-1] if lengths[-1] > 1e-9 else np.ones(len(lengths))
    yaw = float(start_yaw) + probe._wrapped_angle(float(final_yaw) - float(start_yaw)) * fraction
    quaternions = np.column_stack((np.cos(yaw / 2), np.zeros(len(yaw)),
                                  np.zeros(len(yaw)), np.sin(yaw / 2)))
    stow = probe._base_nav_stow_q(
        current_q=initial, base_pos=positions[0], base_wxyz=quaternions[0],
    )
    if close_gripper:
        stow = probe._with_right_gripper_width_q(stow, width=cfg.gripper_approach_width)
    torso = probe._high_platform_torso_joint_targets(
        support_z=support_z, is_furniture=True, info=info,
    )
    validation_q = probe._with_joint_targets(stow, torso) if torso else stow
    ok, projection = probe._base_nav_robot_projection_safe(
        current_q=validation_q, stow_overlap_start_q=initial,
        stow_overlap_target_q=stow,
        stow_overlap_target_pos_world=np.r_[np.asarray(target_xy)[:2], support_z],
        torso_joint_targets=torso, base_pos_knots=positions,
        base_wxyz_knots=quaternions, info=info, source="reset_local_stow",
    )
    if ok and not projection.get("full_robot_projection_required"):
        return False, {
            "ok": False, "reason": "stow_precheck_projection_unavailable",
            "projection": projection,
        }
    projection = dict(projection)
    projection["settled_start_baseline"] = False
    projection["configured_clean_start_baseline"] = True
    return bool(ok), {
        "ok": bool(ok), "method": "configured_clean_stow_projection",
        "reason": None if ok else "local_stow_projection_collision",
        "projection": projection,
    }
