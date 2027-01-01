"""Correct upper-surface entries without treating template labels as geometry.

The upper-grip/footprint/TCP-height criteria follow the v1.3 overhead audit.
Planning tests the final straight entry segment; runtime acceptance uses the
measured orientation. This is a bounding-box grip proxy, not contact geometry.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import ConvexHull

from long_horizon_vla.solver import matrix_to_quat, quat_to_matrix
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state

PLAN_ANGLE_DEG = 45.0
MIN_ANGLE_DEG = 44.0
REPORT_KEY = "overhead_grasp_angle"
_SIGNS = np.asarray(list(itertools.product((-1, 1), repeat=3)))


def plane_angle(rotation, normal):
    """Signed downward angle of TCP +X to the measured support plane."""
    return float(np.rad2deg(np.arcsin(np.clip(-rotation[:, 0] @ normal, -1, 1))))


def measure(position, rotation, depth, vertices, normal):
    reference = np.asarray(position) + depth * rotation[:, 0]
    heights = vertices @ normal
    bottom, top = float(heights.min()), float(heights.max())
    if top - bottom < 0.003:
        raise ValueError("degenerate_target_height")
    tangent = np.cross([0.0, 1.0, 0.0], normal)
    tangent /= np.linalg.norm(tangent)
    basis = np.column_stack((tangent, np.cross(normal, tangent)))
    equations = ConvexHull(vertices @ basis).equations
    clearance = -float(np.max(equations[:, :2] @ (reference @ basis) + equations[:, 2]))
    return {
        "angle_deg": plane_angle(rotation, normal),
        "tcp_height_m": float(position @ normal),
        "target_top_m": top,
        "grip_height_fraction": float((reference @ normal - bottom) / (top - bottom)),
        "ref_above_top_m": float(reference @ normal - top),
        "footprint_clearance_m": clearance,
    }


def upper_entry(contact, approach):
    """No family/asset tests: distinguish upper entry from descending side entry."""
    if (
        contact["grip_height_fraction"] < 0.5
        or contact["ref_above_top_m"] > 0.005
        or contact["footprint_clearance_m"] < -0.005
        or contact["tcp_height_m"] < contact["target_top_m"] - 0.003
    ):
        return False
    return any(
        row["ref_above_top_m"] >= 0.003
        and row["footprint_clearance_m"] >= -0.005
        and row["tcp_height_m"] - contact["tcp_height_m"] >= 0.010
        for row in approach
    )


def steepen(rotation, normal):
    """Tilt about TCP +Y, retaining the grasp point and exact jaw opening axis."""
    opening = rotation[:, 1]
    projected = normal - (normal @ opening) * opening
    length = float(np.linalg.norm(projected))
    sine = float(np.sin(np.deg2rad(PLAN_ANGLE_DEG)))
    if length < sine:
        raise ValueError("opening_axis_prevents_45_degree_entry")
    down = -projected / length
    horizontal = np.cross(opening, down)
    if horizontal @ rotation[:, 0] < 0:
        horizontal = -horizontal
    x = (sine / length) * down + np.sqrt(
        max(0.0, 1 - (sine / length) ** 2)
    ) * horizontal
    return np.column_stack((x, opening, np.cross(x, opening)))


def scene_geometry(planner, observation, info):
    snapshot = observation["snapshot"]
    dimensions = np.asarray(
        planner._task_info_value(info, "target_object_dimensions"), dtype=float
    )
    center = np.asarray(
        planner._task_info_value(info, "target_object_geometry_center_local_offset"),
        dtype=float,
    )
    if (
        dimensions.shape != (3,)
        or center.shape != (3,)
        or not np.all(np.isfinite(dimensions))
        or not np.all(np.isfinite(center))
        or np.any(dimensions <= 0)
    ):
        raise ValueError("missing_or_invalid_object_box")
    target = find_rigid_body_state(snapshot, info["target_prim_path"])
    if target is None:
        raise ValueError("missing_target_pose")
    platform = planner._task_info_value(info, "platform_id")
    if not platform:
        platform = (planner._task_info_value(info, "active_platform") or {}).get(
            "prim_path"
        )
    normal = np.array([0.0, 0.0, 1.0])
    if platform:
        support = find_rigid_body_state(snapshot, platform)
        if support is None:
            raise ValueError("missing_support_pose")
        normal = quat_to_matrix(np.asarray(support.orientation))[:, 2]
        if normal[2] < 0:
            normal = -normal
    elif info.get("target_placement_mode", "floor") != "floor":
        raise ValueError("missing_support_identifier")
    if normal[2] < 0.9:
        raise ValueError("support_local_z_not_near_vertical")
    vertices = (center + 0.5 * _SIGNS * dimensions) @ quat_to_matrix(
        np.asarray(target.orientation)
    ).T
    vertices += np.asarray(target.position)
    return vertices, normal


def prepare_entry(planner, observation, info, target, rotation, depth, offset):
    """Run after target retargeting, before IK; unaffected poses are identical."""
    if not planner.config.overhead_grasp_angle_guard_enabled:
        return rotation
    report = {
        "applicable": False,
        "adjusted": False,
        "planned_angle_deg": PLAN_ANGLE_DEG,
        "minimum_angle_deg": MIN_ANGLE_DEG,
    }
    try:
        vertices, normal = scene_geometry(planner, observation, info)
        from long_horizon_vla.runtime.gripper import (
            desc_gripper_width_to_angle_depth,
        )

        # The approach jaws are open; use width-dependent finger reach, as in
        # the audit, instead of the planner's fixed nominal TCP offset.
        open_depth = float(
            desc_gripper_width_to_angle_depth(planner._active_gripper_approach_width)[1]
        )
        close_depth = float(
            desc_gripper_width_to_angle_depth(planner._active_gripper_close_width)[1]
        )
        tcp = target - depth * rotation[:, 0]
        contact = measure(tcp, rotation, close_depth, vertices, normal)
        approach = [
            measure(
                tcp - distance * rotation[:, 0], rotation, open_depth, vertices, normal
            )
            for distance in np.linspace(
                0.0, offset, max(2, int(np.ceil(offset / 0.001)) + 1)
            )
        ]
        applies = upper_entry(contact, approach)
        report.update(
            applicable=applies,
            original_angle_deg=contact["angle_deg"],
            geometry=contact,
            support_normal=normal.tolist(),
        )
    except (KeyError, TypeError, ValueError) as exc:
        # Unknown geometry cannot justify changing a potentially valid side grasp.
        report["reason"] = str(exc)
        planner._update_runtime_info(info, {REPORT_KEY: report})
        return rotation
    if applies and contact["angle_deg"] < MIN_ANGLE_DEG - 1e-6:
        try:
            rotation = steepen(rotation, normal)
        except ValueError as exc:
            planner._mark_planning_failed(info, "overhead_grasp_angle:" + str(exc))
            report["reason"] = str(exc)
        else:
            report["adjusted"] = True
            # The task's nominal TCP proximity check must use the same new axis.
            planner._update_runtime_info(
                info,
                {
                    "target_grasp_quat_xyzw": list(matrix_to_quat(rotation)),
                },
            )
    report["result_angle_deg"] = plane_angle(rotation, normal)
    planner._update_runtime_info(info, {REPORT_KEY: report})
    return rotation


def validate_closure(planner, info, commands, start_q, base_pose):
    report = info.get(REPORT_KEY) or {}
    if not report.get("applicable"):
        return True
    normal = np.asarray(report["support_normal"])
    q = np.asarray(start_q, dtype=float)
    minimum = 90.0
    checked = 0
    for command in commands:
        q = planner._command_joint_vector(q, command, info["robot_prim_path"])
        if command.metadata.get("phase") != "gripper_close":
            continue
        _, quat = planner._tcp_helper._tcp_world_pose(base_pose, q)
        angle = plane_angle(quat_to_matrix(np.asarray(quat)), normal)
        minimum = min(minimum, angle)
        checked += 1
        if not np.isfinite(angle) or angle < MIN_ANGLE_DEG - 1e-6:
            planner._mark_planning_failed(
                info, "overhead_grasp_angle:closure_FK_below_44_deg"
            )
            return False
    if not checked:
        planner._mark_planning_failed(
            info, "overhead_grasp_angle:missing_closure_commands"
        )
        return False
    planner._update_runtime_info(
        info, {REPORT_KEY: dict(report, closure_fk_min_angle_deg=minimum)}
    )
    return True


def validate_runtime(planner, observation, info, command):
    report = planner._task_info_value(info, REPORT_KEY) or {}
    if not report.get("applicable"):
        return validate_unpredicted_entry(planner, observation, info, command, report)
    if not report.get("applicable") or command.metadata.get("phase") not in {
        "gripper_close",
        "lift",
    }:
        return True
    snapshot = observation.get("snapshot")
    tcp = (
        find_rigid_body_state(
            snapshot, info["robot_prim_path"] + "/" + planner.config.eef_link
        )
        if snapshot is not None
        else None
    )
    angle = (
        plane_angle(
            quat_to_matrix(np.asarray(tcp.orientation)),
            np.asarray(report["support_normal"]),
        )
        if tcp is not None
        else float("nan")
    )
    if not np.isfinite(angle) or angle < MIN_ANGLE_DEG - 1e-6:
        planner._mark_planning_failed(
            info, "overhead_grasp_angle:measured_closure_below_44_deg"
        )
        return False
    previous = report.get("measured_close_min_angle_deg", 90.0)
    planner._update_runtime_info(
        info,
        {REPORT_KEY: dict(report, measured_close_min_angle_deg=min(previous, angle))},
    )
    return True


def validate_unpredicted_entry(planner, observation, info, command, report):
    """Reject measured upper entries missed by the nominal straight-path proxy.

    A recovery path or IK residual can differ from the planned geometry. Use
    the audit's final 0.5 s and closed bilateral contact, including jaw-dependent
    reach, before deciding that such a path is actually an upper entry.
    """
    phase = command.metadata.get("phase")
    if phase not in {"pregrasp", "grasp", "grasp_settle", "gripper_close", "lift"}:
        return True
    snapshot = observation.get("snapshot")
    if snapshot is None:
        return True
    try:
        from long_horizon_vla.runtime.gripper import (
            desc_gripper_angle_to_width,
            desc_gripper_width_to_angle_depth,
        )

        from long_horizon_vla.utils.snapshot_accessors import (
            find_joint_state,
            joint_position_map,
        )

        vertices, normal = scene_geometry(planner, observation, info)
        tcp = find_rigid_body_state(
            snapshot, info["robot_prim_path"] + "/" + planner.config.eef_link
        )
        if tcp is None:
            return True
        joints = joint_position_map(find_joint_state(snapshot, info["robot_prim_path"]))
        width = desc_gripper_angle_to_width(joints["right_gripper_r_knuckle_joint"])
        depth = float(desc_gripper_width_to_angle_depth(width)[1])
        current = measure(
            np.asarray(tcp.position),
            quat_to_matrix(np.asarray(tcp.orientation)),
            depth,
            vertices,
            normal,
        )
        now = float(snapshot.simulation_time)
    except (KeyError, TypeError, ValueError):
        return True
    history = [
        (t, row)
        for t, row in getattr(planner, "_overhead_entry_samples", [])
        if 0 <= now - t <= 0.5 + 1e-6
    ]
    planner._overhead_entry_samples = history + [(now, current)]
    closed_contact = planner._task_info_value(
        info, "right_gripper_closed_for_grasp"
    ) and planner._task_info_value(info, "bilateral_finger_target_contact")
    if (
        closed_contact
        and upper_entry(current, [row for _, row in history])
        and abs(current["angle_deg"]) < MIN_ANGLE_DEG - 1e-6
    ):
        planner._update_runtime_info(
            info,
            {
                REPORT_KEY: dict(
                    report,
                    runtime_upper_entry_rejected=True,
                    measured_geometry=current,
                )
            },
        )
        planner._mark_planning_failed(
            info, "overhead_grasp_angle:measured_upper_entry_below_44_deg"
        )
        return False
    return True
