"""Reviewed poses are proposals, never proof of a feasible grasp or route."""
from contextlib import contextmanager
from types import SimpleNamespace
import math

import mujoco
import numpy as np

from long_horizon_vla.task.native_placement_plans import point_options


def pose_key(xy, yaw):
    return tuple(np.round([*np.asarray(xy)[:2], math.atan2(math.sin(yaw), math.cos(yaw))], 6))


def reviewed_candidates(task, target_xy, *, nearby=False):
    """Only use witnesses belonging to the currently installed cleanup plan."""
    layout = getattr(task, '_native_layout', None)
    selection = getattr(task, '_native_selected_cleanup', None)
    if layout is None or selection is None:
        return []
    plan_id = selection.trace[0]['placement_plan_id']
    plans = [p for p in task._native_cleanup._support_plans(layout.target_support_id)
             if p['plan_id'] == plan_id]
    target = np.asarray(target_xy, dtype=float)[:2]
    xmin, xmax = task.config.platform_wall_spawn_target_base_x_range
    ymin, ymax = task.config.platform_wall_spawn_target_base_y_range
    result, seen = [], set()
    options = point_options(plans, target)
    # Exact witnesses first; local adjustments supplement rather than displace them.
    offsets = [(0., 0., 0.)]
    if nearby:
        offsets += [(dx, dy, 0.) for dx, dy in ((.04, 0), (-.04, 0), (0, .04), (0, -.04))]
        offsets += [(0., 0., a) for a in (-np.pi/24, np.pi/24)]
    for dx, dy, da in offsets:
        for option in options:
            witness = option['witness']
            yaw = float(witness['yaw_rad']) + da
            xy = np.asarray(witness['stand_xy'], dtype=float) + [dx, dy]
            key = pose_key(xy, yaw)
            if key in seen:
                continue
            seen.add(key)
            delta = target-xy
            c, s = math.cos(yaw), math.sin(yaw)
            local = np.array([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]])
            workspace = bool(xmin <= local[0] <= xmax and ymin <= local[1] <= ymax)
            result.append(dict(stand_xy=xy.tolist(), robot_yaw=yaw,
                target_base_xy=local.tolist(), workspace_ok=workspace,
                distance=float(np.linalg.norm(delta)), lateral=float(local[1]),
                source='native_reviewed_local' if (dx or dy or da) else 'native_reviewed',
                placement_plan_id=plan_id, witness_index=option['witness_index']))
    return result


@contextmanager
def stand_collision_query(task, *, nominal):
    """Transactional static contact query; no model/data clone or physics step.

    Reset queries use the unchanged initial posture. Planner proposals use the
    current posture. No cache survives a query batch, scene switch or object move.
    Exceptions propagate: an unavailable collision check must never admit a pose.
    """
    env = getattr(task, '_bound_env', None) or task.agent.env
    sim = env._require_simulator()
    # Reset runs before planner.env is bound. The task already owns the current
    # environment; hold its reentrant lock throughout the temporary queries.
    with sim.lock:
        with _locked_stand_collision_query(task, env, sim, nominal=nominal) as query:
            yield query


@contextmanager
def _locked_stand_collision_query(task, env, sim, *, nominal):
    agent = task.agent
    model, data = sim.model._model, sim.data._data
    robot_prim = env.robot_prim_path
    robot = sim.get_robot(robot_prim)
    base_id = model.body(robot_prim+'/base_link').id
    saved_qpos = data.qpos.copy()
    saved_base = model.body_pos[base_id].copy()
    previous_pair = getattr(agent, '_last_collision_pair', None)
    cache = {}
    chassis = [int(model.jnt_qposadr[model.joint(robot_prim+'/'+name).id])
               for name in ('omni_chassis_forward_joint', 'omni_chassis_side_joint', 'omni_chassis_yaw_joint')]
    query_qpos = saved_qpos.copy()
    if nominal:
        from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth
        for name, value in task._INIT_JOINT_POSITIONS.items():
            query_qpos[int(model.jnt_qposadr[model.joint(robot_prim+'/'+name).id])] = value
        for module, width in [('right_gripper', task.config.init_gripper_width), ('left_gripper', 0.)]:
            active, passive, scales = robot._resolve_gripper_module_joints(module)
            angle, _ = desc_gripper_width_to_angle_depth(width)
            for name, scale in zip([active, *passive], [1., *scales]):
                query_qpos[robot._joint_qpos_address[name]] = angle*scale

    def query(xy, yaw):
        key = pose_key(xy, yaw)
        if key in cache:
            return cache[key]
        try:
            data.qpos[:] = query_qpos
            data.qpos[chassis] = [*np.asarray(xy)[:2], yaw]
            model.body_pos[base_id] = saved_base
            mujoco.mj_kinematics(model, data)
            if nominal:
                from .base_pick_task import _CHASSIS_Z
                model.body_pos[base_id, 2] += _CHASSIS_Z-data.xpos[base_id, 2]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            # Fetch outside the legacy predicate, whose error handler is permissive.
            contacts = sim.get_contacts(include_force=False)
            clear = not agent._is_robot_colliding(SimpleNamespace(get_contacts=lambda: contacts),
                                                  {'robot_prim_path': robot_prim})
            cache[key] = clear
            return clear
        finally:
            data.qpos[:] = saved_qpos
            model.body_pos[base_id] = saved_base
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_collision(model, data)
            agent._last_collision_pair = previous_pair

    try:
        yield query
    finally:
        data.qpos[:] = saved_qpos
        model.body_pos[base_id] = saved_base
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        agent._last_collision_pair = previous_pair


def interleave_unique(first, second, *, key):
    """Keep online search opportunities even when many witnesses cover a point."""
    from itertools import zip_longest
    seen, result = set(), []
    for pair in zip_longest(first, second):
        for item in pair:
            if item is None:
                continue
            k = key(item)
            if k not in seen:
                seen.add(k)
                result.append(item)
    return result
