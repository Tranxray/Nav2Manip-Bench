"""Opt-in axial grasp refinement; unknown geometry keeps the original plan.

The rear envelope includes visual and collision meshes of the palm, flange,
and knuckles, over the complete gripper joint cycle. Only the two distal
finger links are permitted to enter the target envelope. No simulation state
is changed by these queries.
"""
from __future__ import annotations

from copy import copy, deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


def clone_containers(value: Any) -> Any:
    """Detach diagnostics while retaining opaque simulator/planning handles."""
    if isinstance(value, dict):
        return {k: clone_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_containers(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_containers(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def isolated_planner(planner: Any, info: dict) -> tuple[Any, dict]:
    trial = copy(planner)
    trial.config = copy(planner.config)
    trial._tcp_helper = copy(planner._tcp_helper)
    trial._fallback_rng = deepcopy(planner._fallback_rng)
    trial._pending = copy(planner._pending)
    trial._platform_collision_cache = dict(planner._platform_collision_cache)
    trial_info = clone_containers(info)
    env = planner.env or info.get('env')
    if env is None or getattr(env, 'task', None) is None:
        raise ValueError('missing task environment')
    trial.env = copy(env)
    trial.env.task = copy(env.task)
    trial.env.task.task_info = clone_containers(env.task.task_info)
    if isinstance(getattr(env.task, '_rng', None), np.random.Generator):
        trial.env.task._rng = deepcopy(env.task._rng)
    trial_info['env'] = trial.env
    return trial, trial_info


def _mesh_points(model, data, geom: int) -> np.ndarray:
    import mujoco
    kind = int(model.geom_type[geom])
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        pts = np.asarray(model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])], dtype=float)
    elif kind in {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
                  int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                  int(mujoco.mjtGeom.mjGEOM_CYLINDER)}:
        half = np.array(model.geom_size[geom], dtype=float)
        if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            half[:] = half[0]
        elif kind in {int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)}:
            radius, length = half[:2]
            half = np.array([radius, radius, length + (radius if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0)])
        pts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    else:
        raise ValueError(f'unsupported geometry type {kind}')
    return pts @ np.asarray(data.geom_xmat[geom]).reshape(3, 3).T + data.geom_xpos[geom]


@lru_cache(maxsize=2)
def rear_envelope(mjcf_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact extrema for the supported single-hinge rear-link geometry.

    Each rear vertex coordinate is c+a*cos(theta)+b*sin(theta). Taking its
    extrema over a full revolution conservatively includes every jaw width.
    Unsupported articulated topologies fail closed instead of approximating.
    """
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(Path(mjcf_path).resolve()))
    data = mujoco.MjData(model)
    tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_tcp_link')
    if tcp < 0:
        raise ValueError('missing gripper TCP')
    geoms = []
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        name = model.body(body).name or ''
        if not name.startswith('right_gripper_') or name in {'right_gripper_l_finger_link', 'right_gripper_r_finger_link'}:
            continue
        moving = 0
        while body and (model.body(body).name or '').startswith('right_gripper_'):
            moving += int(model.body_jntnum[body])
            body = int(model.body_parentid[body])
        if moving > 1:
            raise ValueError('unsupported rear-link articulation')
        geoms.append(g)
    if not geoms:
        raise ValueError('missing rear geometry')
    coupled = []
    for suffix, scale in [('r_knuckle', 1), ('l_knuckle', 1), ('l_inner_knuckle', 1), ('r_inner_knuckle', -1)]:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'right_gripper_{suffix}_joint')
        if joint < 0:
            raise ValueError('unsupported gripper profile')
        coupled.append((int(model.jnt_qposadr[joint]), scale))
    def points(angle):
        for address, scale in coupled:
            data.qpos[address] = scale * angle
        mujoco.mj_kinematics(model, data)
        vertices = np.concatenate([_mesh_points(model, data, g) for g in geoms])
        return (vertices - data.xpos[tcp]) @ data.xmat[tcp].reshape(3, 3)
    p0, p90, p180 = (points(a) for a in (0., np.pi / 2, np.pi))
    c = (p0 + p180) / 2
    a = (p0 - p180) / 2
    b = p90 - c
    if not np.allclose(points(np.pi / 4), c + (a + b) / np.sqrt(2), atol=1e-7):
        raise ValueError('rear articulation is not single-hinge sinusoidal')
    radius = np.hypot(a, b)
    lower, upper = np.min(c - radius, axis=0), np.max(c + radius, axis=0)
    lower.setflags(write=False)
    upper.setflags(write=False)
    return lower, upper


def target_vertices(simulator: Any, target_prim: str) -> np.ndarray:
    model, data = simulator.model._model, simulator.data._data
    points = []
    if not target_prim:
        raise ValueError('missing target prim')
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        while body:
            name = model.body(body).name or ''
            if name == target_prim or name.startswith(target_prim + '/'):
                points.append(_mesh_points(model, data, g))
                break
            body = int(model.body_parentid[body])
    if not points:
        raise ValueError('missing target geometry')
    pts = np.concatenate(points)
    if not np.all(np.isfinite(pts)):
        raise ValueError('nonfinite target geometry')
    if len(pts) > 32:
        from scipy.spatial import ConvexHull, QhullError
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:
            pass
    return pts


def clearance(vertices: np.ndarray, position: np.ndarray, rotation: np.ndarray,
              rear: tuple[np.ndarray, np.ndarray]) -> float:
    """Conservative separating-plane gap between target and rear envelope."""
    local = (vertices - position) @ rotation
    lo, hi = rear
    return float(np.max(np.maximum(local.min(axis=0) - hi, lo - local.max(axis=0))))


def section_bounds(triangles: np.ndarray, heights=(-0.005, 0., 0.005)) -> np.ndarray:
    """XY bounds of actual mesh/plane intersections, not a whole-object hull.

    Three sections span the central 10 mm of the finger contact height. A
    large shoulder/taper or missing section is rejected by engagement_geometry.
    """
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.all(np.isfinite(triangles)):
        raise ValueError('invalid target triangles')
    a = triangles.reshape(-1, 3)
    b = triangles[:, [1, 2, 0], :].reshape(-1, 3)
    dz = b[:, 2] - a[:, 2]
    nonparallel = np.abs(dz) > 1e-10
    bounds = []
    for height in heights:
        t = np.zeros(len(a))
        np.divide(height - a[:, 2], dz, out=t, where=nonparallel)
        valid = nonparallel & (t >= 0.) & (t <= 1.)
        points = np.concatenate((a[valid] + t[valid, None] * (b[valid] - a[valid]),
                                 a[np.abs(a[:, 2] - height) < 1e-9]))
        if len(points) < 3:
            raise ValueError('missing_grasp_height_section')
        bounds.append([points[:, :2].min(axis=0), points[:, :2].max(axis=0)])
    return np.asarray(bounds)


def engagement_geometry(simulator, target_prim, position, rotation, *, grasp_point) -> dict:
    """Estimate side-grasp engagement at the planned TCP and contact width.

    This is an amplitude heuristic, not a contact/stability certificate. Whole
    target geometry remains mandatory for the independent rear-clearance gate.
    """
    import mujoco
    from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth
    from scipy.spatial import ConvexHull
    model, data = simulator.model._model, simulator.data._data
    triangles = []
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        belongs = False
        while body:
            name = model.body(body).name or ''
            if name == target_prim or name.startswith(target_prim + '/'):
                belongs = True
                break
            body = int(model.body_parentid[body])
        if not belongs:
            continue
        points = (_mesh_points(model, data, g) - position) @ rotation
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[g])
            start = int(model.mesh_faceadr[mesh])
            faces = np.asarray(model.mesh_face[start:start + int(model.mesh_facenum[mesh])])
        elif int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX):
            faces = ConvexHull(points).simplices
        else:
            raise ValueError('unsupported_section_geometry')
        triangles.append(points[faces])
    if not triangles:
        raise ValueError('missing_section_geometry')
    bounds = section_bounds(np.concatenate(triangles))
    centers = bounds.mean(axis=1)
    spans = bounds[:, 1] - bounds[:, 0]
    reference = (np.asarray(grasp_point, dtype=float) - position) @ rotation
    if not np.all(np.isfinite(reference)) or np.max(np.abs(centers[:, 0] - reference[0])) > 0.010:
        # E.g. an intentional end grasp on a long carton. Its distant section
        # midpoint is not the selected contact region, so do not "correct" it.
        raise ValueError('section_midpoint_not_selected_grasp_region')
    if np.any(spans <= 0.003):
        raise ValueError('degenerate_grasp_height_section')
    if np.max(np.ptp(centers, axis=0)) > 0.003 or np.max(np.ptp(spans, axis=0)) > 0.004:
        raise ValueError('nonuniform_grasp_height_section')
    width = float(np.max(spans[:, 1]))
    if not 0.005 <= width <= 0.11 or np.max(np.abs(centers[:, 1])) > width * 0.25:
        raise ValueError('unsupported_or_offcenter_section_width')
    _, tip = desc_gripper_width_to_angle_depth(width)
    # Use the shallowest of the three sections, so a minor taper cannot hide
    # the least engaged portion of the grasp region.
    midpoint = float(np.max(centers[:, 0]))
    return dict(estimated_engagement_m=float(tip - midpoint),
                estimated_contact_width_m=width, estimated_fingertip_x_m=float(tip),
                section_midpoint_x_m=midpoint, section_bounds_xy_m=bounds.tolist(),
                selected_grasp_point_x_m=float(reference[0]),
                section_heights_m=[-0.005, 0., 0.005],
                metric='section_midpoint_to_width_conditioned_fingertip_v1')


def candidate_offsets(*, engagement: float, gap: float, maximum: float,
                      margin: float, minimum_engagement: float = 0.012,
                      target_engagement: float = 0.014) -> list[float]:
    if (not np.all(np.isfinite([engagement, gap, maximum, margin, minimum_engagement, target_engagement]))
            or maximum <= 0 or margin < 0 or minimum_engagement < 0
            or target_engagement < minimum_engagement or target_engagement > 0.025):
        return []
    if engagement >= minimum_engagement:
        return []
    desired = min(maximum, 0.012, target_engagement - engagement, gap - margin)
    return [float(x) for x in (desired, desired / 2) if x >= 0.001]


def approach_poses(planner, commands, info, start_q):
    import jax
    import jax.numpy as jnp
    from long_horizon_vla.solver import quat_to_matrix
    q = np.asarray(start_q, dtype=float)
    frames, phases = [], []
    for command in commands:
        phase = command.metadata.get('phase')
        if phase in {'lift', 'post_grasp_base_retreat', 'return_rest'}:
            break
        q = planner._command_joint_vector(q, command, info['robot_prim_path'])
        frames.append(q.copy())
        phases.append(phase)
    if not frames or 'grasp' not in phases:
        raise ValueError('missing grasp commands')
    p = planner._tcp_helper._require_planner()
    fk = np.asarray(jax.vmap(p.robot.forward_kinematics)(
        p._to_internal_joint_order(jnp.asarray(np.stack(frames)))))
    tcp = fk[:, list(p.robot.links.names).index(planner.config.eef_link)]
    if not np.all(np.isfinite(tcp)):
        raise ValueError('nonfinite approach FK')
    base_pos, base_quat = info['robot_world_pose']
    base_rot = quat_to_matrix(np.asarray(base_quat))
    rotations = planner._rotation_matrices_from_wxyz(tcp[:, :4])
    return (tcp[:, 4:] @ base_rot.T + np.asarray(base_pos),
            np.einsum('ij,njk->nik', base_rot, rotations), phases)


def refine_plan(planner, observation, info, baseline, start_q):
    """Try bounded translations on an isolated planner; retain baseline on failure."""
    from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile
    from long_horizon_vla.solver import quat_to_matrix
    from long_horizon_vla.utils.snapshot_accessors import find_joint_state, joint_position_map
    report = {'version': 'v1.4.1', 'strategy': 'adaptive_section_engagement_v1',
              'applied_m': 0., 'status': 'kept_original', 'attempts': []}
    def finish(reason):
        report['reason'] = reason
        planner._update_runtime_info(info, {'grasp_forward_refinement': report})
        return baseline
    # Replanning an already refined candidate must not accumulate shifts.
    # Recovery reset clears this marker when it reselects a new grasp, so that
    # new candidate receives the same checks as a clean-episode candidate.
    previous = info.get('grasp_forward_refinement') or {}
    if previous.get('status') == 'applied':
        return baseline
    if (info.get('selected_grasp_candidate') or {}).get('family') != 'side':
        return finish('unsupported_grasp_family')
    try:
        env = planner.env or info.get('env')
        sim = env._require_simulator()
        vertices = target_vertices(sim, str(info.get('target_prim_path', '')))
        rear = rear_envelope(get_momanip_galbot_asset_profile().mjcf_path)
        if start_q is None:
            js = find_joint_state(observation['snapshot'], info['robot_prim_path'])
            start_q = planner._extract_joint_vector(joint_position_map(js), planner.config.whole_joints)
        base_positions, base_rotations, phases = approach_poses(planner, baseline, info, start_q)
        index = max(i for i, phase in enumerate(phases) if phase == 'grasp')
        original_p, original_r = base_positions[index], base_rotations[index]
        target = np.asarray(info['target_pos'], dtype=float)
        # Match the actual wrist-roll convention, preserving its approach axis.
        axis = np.asarray(info['planner_grasp_tcp_x_world'], dtype=float)
        inset = -float(np.min((vertices - target) @ axis))
        gap = clearance(vertices, original_p, original_r, rear)
        margin = float(planner.config.grasp_forward_refinement_clearance_m)
        geometry = engagement_geometry(sim, str(info.get('target_prim_path', '')), original_p, original_r,
                                       grasp_point=target)
        minimum_engagement = float(planner.config.grasp_forward_refinement_min_engagement_m)
        target_engagement = float(planner.config.grasp_forward_refinement_target_engagement_m)
        report.update(geometry, min_engagement_m=minimum_engagement,
                      target_engagement_m=target_engagement)
        offsets = candidate_offsets(engagement=geometry['estimated_engagement_m'], gap=gap,
                                    maximum=float(planner.config.grasp_forward_refinement_max_m), margin=margin,
                                    minimum_engagement=minimum_engagement, target_engagement=target_engagement)
        report.update(original_inset_m=inset, original_rear_gap_m=gap,
                      rear_envelope_lower_m=rear[0].tolist(), rear_envelope_upper_m=rear[1].tolist(),
                      margin_m=margin)
        if not offsets:
            return finish('already_sufficiently_engaged' if geometry['estimated_engagement_m'] >= minimum_engagement
                          else 'no_safe_or_valid_offset')
        object_rot = quat_to_matrix(np.asarray(info['target_quat_xyzw'], dtype=float))
        for delta in offsets:
            trial, trial_info = isolated_planner(planner, info)
            shift = delta * axis
            local_shift = object_rot.T @ shift
            changes = {'target_pos': (target + shift).tolist()}
            for key in ('target_grasp_point_local_offset', 'target_grasp_nominal_tcp_local_offset'):
                changes[key] = (np.asarray(info[key], dtype=float) + local_shift).tolist()
            trial._update_runtime_info(trial_info, changes)
            attempt = {'requested_m': delta}
            report['attempts'].append(attempt)
            try:
                commands = trial._compute_unmodified_grasp_plan(observation, trial_info, start_q_override=start_q)
                if not commands or trial._planning_failed or trial._collision_failed:
                    raise ValueError(trial._planning_failure_reason or 'plan_rejected')
                positions, rotations, trial_phases = approach_poses(trial, commands, trial_info, start_q)
                end = max(i for i, phase in enumerate(trial_phases) if phase == 'grasp')
                difference = positions[end] - original_p
                advance = float(difference @ axis)
                lateral = float(np.linalg.norm(difference - advance * axis))
                angle = float(np.arccos(np.clip((np.trace(original_r.T @ rotations[end]) - 1) / 2, -1., 1.)))
                gaps = [clearance(vertices, p, r, rear) for p, r in zip(positions, rotations)]
                attempt.update(realized_advance_m=advance, lateral_change_m=lateral,
                               orientation_change_deg=float(np.rad2deg(angle)), min_rear_gap_m=min(gaps))
                if not (0.5 * delta <= advance <= delta + 0.001 and lateral <= 0.001 and angle <= np.deg2rad(0.5)):
                    raise ValueError('FK_refinement_not_axial_or_not_realized')
                if min(gaps) < margin:
                    raise ValueError('rear_envelope_clearance')
                final_geometry = engagement_geometry(sim, str(info.get('target_prim_path', '')),
                                                     positions[end], rotations[end], grasp_point=target)
                predicted = final_geometry['estimated_engagement_m']
                attempt['predicted_engagement_m'] = predicted
                if (predicted < geometry['estimated_engagement_m'] + 0.5 * delta
                        or predicted > target_engagement + 0.001):
                    raise ValueError('engagement_not_improved_or_overshot')
                report.update(status='applied', applied_m=delta, reason='validated_axial_translation')
                # Commit only after all checks; trial failures cannot poison live diagnostics.
                original_env, original_config = planner.env, planner.config
                real_env = original_env or info.get('env')
                real_env.task.task_info.clear()
                real_env.task.task_info.update(trial.env.task.task_info)
                planner.__dict__.update(trial.__dict__)
                planner.env, planner.config = original_env, original_config
                trial_info['env'] = real_env
                info.update(trial_info)
                planner._update_runtime_info(info, {'grasp_forward_refinement': report})
                return commands
            except Exception as exc:  # Optional refinement must not discard a valid baseline.
                attempt['rejected'] = f'{type(exc).__name__}:{exc}'
        return finish('all_refinements_rejected')
    except Exception as exc:  # Missing/unsupported geometry keeps the baseline.
        return finish(f'geometry_or_validation_unavailable:{type(exc).__name__}:{exc}')
