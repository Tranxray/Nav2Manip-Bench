"""Keep a sampled target fixed while repairing an unsafe robot spawn."""
from copy import deepcopy
import time

import numpy as np


def repair_spawn(task, sample, query):
    """Preserve an admitted sample exactly, including the sampler RNG state.

    Alternatives keep the original target, radius and approach sector. They
    require the existing target-access route and context-platform checks.
    This runs before the remaining object group is sampled.
    """
    pose, yaw, target, mode = sample
    target_xy = np.asarray(target[:2], dtype=float)
    far_configured = bool(getattr(task.config, 'far_spawn_enabled', False))
    declared_near_fallback = (far_configured
        and task.task_info.get('far_spawn_enabled') is False
        and task.task_info.get('far_spawn_failure_reason') == 'no_far_spawn_candidate')
    # Preserve the shared sampler's explicit fallback policy. A later
    # clearance repair of an actual far proposal must preserve its distance.
    far = far_configured and not declared_near_fallback
    if declared_near_fallback:
        task.task_info['far_spawn_distance'] = None
    if far:
        far_min = float(task.config.far_spawn_distance_min)
        far_max = float(task.config.far_spawn_distance_max)
        if not np.isfinite([far_min, far_max]).all():
            raise ValueError('Invalid far spawn distance range')
        far_min, far_max = max(0., far_min), max(0., far_min, far_max)
    report = dict(checked=0, rejected=0, repaired=False, original_xy=list(pose[:2]))
    if declared_near_fallback:
        report['distance_policy'] = 'declared_near_fallback'
    task.task_info['initial_navigation_clearance'] = report

    def safe(xy, heading):
        distance = float(np.linalg.norm(np.asarray(xy)[:2] - target_xy))
        if far and (not np.isfinite(distance) or distance < far_min
                    or (far_max > far_min and distance > far_max)):
            ok, detail = False, dict(reason='far_spawn_distance_out_of_range',
                                     distance=distance, minimum=far_min, maximum=far_max)
        else:
            ok, detail = query(xy, heading)
        report['checked'] += 1
        if not ok:
            report['rejected'] += 1
            report['last_rejection'] = detail
        return ok

    def record_far(xy):
        if far:
            task.task_info.update(far_spawn_enabled=True,
                far_spawn_distance=float(np.linalg.norm(np.asarray(xy)[:2] - target_xy)),
                far_spawn_distance_min=far_min, far_spawn_distance_max=far_max)
            task.task_info.pop('far_spawn_failure_reason', None)

    if safe(pose[:2], yaw):
        report['original_accepted'] = True
        record_far(pose[:2])
        return sample
    report['original_accepted'] = False
    direction = task._furniture_sampler.get_front_dir_xy(mode)
    angle_center = angle_half = None
    lo, hi = task.config.furniture_robot_dist_min, task.config.furniture_robot_dist_max
    if direction is not None:
        angle_center = float(np.arctan2(direction[1], direction[0]))
        angle_half = task.config.furniture_front_yaw_half_angle
        lo, hi = task.config.front_furniture_robot_dist_min, task.config.front_furniture_robot_dist_max
    # A rejected route must not publish navigation metadata for that proposal.
    saved_route = {key: deepcopy(getattr(task, key, None)) for key in (
        '_validated_nav_goal_xy', '_validated_nav_path_xy',
        '_last_target_candidate_nav_route', '_last_target_candidate_access_check')}
    saved_info = deepcopy(task.task_info)

    repair_deadline = None

    def valid(xy):
        if repair_deadline is not None and time.monotonic() >= repair_deadline:
            report['deadline_reached'] = True
            return False
        heading = float(np.arctan2(*(target_xy - xy)[::-1]))
        if not safe(xy, heading):
            return False
        if not task._robot_spawn_context_platform_clearance(xy)[0]:
            return False
        route_options = dict(robot_xy=xy, placement_mode=mode)
        if repair_deadline is not None:
            route_options['deadline'] = repair_deadline
        if task._target_candidate_support_reachable(target, **route_options):
            route = getattr(task, '_last_target_candidate_nav_route', None)
            task._validated_nav_goal_xy = deepcopy(route.get('goal_xy')) if route else None
            task._validated_nav_path_xy = deepcopy(route.get('path_xy')) if route else None
            return True
        for key, value in saved_route.items():
            setattr(task, key, deepcopy(value))
        task.task_info.clear()
        task.task_info.update(deepcopy(saved_info))
        task.task_info['initial_navigation_clearance'] = report
        return False

    if far:
        # Match the shared far sampler's global navmesh proposals. Repairing
        # clearance must not replace a far start with a furniture-near start.
        report.update(distance_policy='far_spawn', distance_min=far_min,
                      distance_max=far_max, far_proposals=0)
        # Share one existing target-pair access budget across all proposals.
        # Restarting an8s route budget for256proposals can take tens of minutes,
        # and omitting the deadline leaves the coarse stand gate unbounded.
        budget = float(getattr(task.config, 'clutter_reset_target_pair_timeout_s', 8.))
        if not np.isfinite(budget) or budget < 0.:
            raise ValueError('Invalid far clearance repair time budget')
        repair_started = time.monotonic()
        repair_deadline = repair_started + budget
        parent_deadline = getattr(task, '_native_fixed_pair_deadline', None)
        if parent_deadline is not None:
            repair_deadline = min(repair_deadline, float(parent_deadline))
        report.update(repair_timeout_s=budget, deadline_reached=False)
        xy = None
        for _ in range(max(1, int(task.config.far_spawn_max_attempts))):
            if time.monotonic() >= repair_deadline:
                report['deadline_reached'] = True
                break
            try:
                proposal = task._navmesh_sampler.sample_position_xy(
                    task._rng, footprint_radius=task._mode_footprint_radius[mode])
            except RuntimeError:
                break
            report['far_proposals'] += 1
            proposal = np.asarray(proposal, dtype=float)[:2]
            if valid(proposal):
                xy = proposal
                break
        report['repair_elapsed_s'] = time.monotonic() - repair_started
        if xy is None and time.monotonic() >= repair_deadline:
            report['deadline_reached'] = True
    else:
        xy = task._navmesh_sampler.sample_position_near(
            target_xy, dist_min=lo, dist_max=hi,
            footprint_radius=task._mode_footprint_radius[mode],
            angle_center=angle_center, angle_half=angle_half, position_validator=valid)
    if xy is None:
        report['exhausted'] = True
        if far:
            task.task_info.update(far_spawn_enabled=False, far_spawn_distance=None,
                                 far_spawn_failure_reason='far_spawn_clearance_exhausted')
        raise RuntimeError('Unable to sample a shared A/B robot start with navigation clearance')
    updated = np.asarray(pose, dtype=float).copy()
    heading = float(np.arctan2(*(target_xy - xy)[::-1]))
    updated[:2] = xy
    updated[3:] = [0., 0., np.sin(heading / 2), np.cos(heading / 2)]
    report.update(repaired=True, selected_xy=xy.tolist(), selected_yaw=heading)
    record_far(xy)
    return updated, heading, target, mode


def nominal_joint_positions(task):
    """Use the declared reset pose, including passive gripper joints."""
    from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth
    env = task._bound_env
    robot = env._require_simulator().get_robot(env.robot_prim_path)
    positions = dict(task._INIT_JOINT_POSITIONS)
    for module, width in [('right_gripper', task.config.init_gripper_width), ('left_gripper', 0.)]:
        active, passive, scales = robot._resolve_gripper_module_joints(module)
        angle, _ = desc_gripper_width_to_angle_depth(width)
        positions.update(zip([active, *passive], [angle, *[angle * s for s in scales]]))
    return positions
