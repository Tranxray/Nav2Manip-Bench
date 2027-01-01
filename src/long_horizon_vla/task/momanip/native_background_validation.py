"""Reject unstable background proposals before publishing the episode layout."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import math

import mujoco
import numpy as np

from .base_pick_task import _contact_name_pair
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state

BACKGROUND_SETTLE_DURATION_S = 2.0


def probe_backgrounds(task, simulator, *, duration=BACKGROUND_SETTLE_DURATION_S):
    """Use the live collision model, then restore the complete integration state.

    No task step, controller command, episode metric or random draw is made.
    Normal execution still checks all retained objects on every task step.
    """
    placements = {p.spec.prim_path: p for p in task._clutter_object_placements
                  if p.role == 'scene_background'}
    if not placements:
        return {}
    model, data = simulator.model._model, simulator.data._data
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    saved = np.empty(mujoco.mj_stateSize(model, flags))
    mujoco.mj_getState(model, data, saved, flags)
    checks = deepcopy(task.task_info.get('clutter_support_checks'))
    geometry_failure = deepcopy(task.task_info.get('native_settled_geometry_failure'))
    failures, midpoint = {}, {}
    interval = max(1, round(.01 / model.opt.timestep))
    batches = math.ceil(duration / (interval * model.opt.timestep))
    try:
        simulator.forward()
        for step in range(batches + 1):
            if step:
                mujoco.mj_step(model, data, nstep=interval)
            for contact in simulator.get_contacts():
                pair = _contact_name_pair(contact, simulator)
                if pair is None:
                    raise RuntimeError('Native background contact participant unresolved')
                for side, name in enumerate(pair):
                    # Spawned object paths have one root and optional asset children.
                    root = '/'.join(name.split('/')[:3])
                    placement = placements.get(root)
                    if placement is None or root in failures:
                        continue
                    other = pair[1 - side]
                    if task._contact_name_is_under_prim(other, root):
                        continue
                    if not task._clutter_contact_is_assigned_support(placement, [other]):
                        failures[root] = dict(reason='unexpected_contact', pair=list(pair),
                                              simulation_time_s=step * interval * model.opt.timestep)
            if step in {batches // 2, batches}:
                snapshot = simulator.get_physics_snapshot()
                for prim, placement in placements.items():
                    if prim in failures:
                        continue
                    state = find_rigid_body_state(snapshot, prim)
                    if state is None:
                        failures[prim] = dict(reason='missing_state')
                    elif not task._clutter_supported(placement, state):
                        failures[prim] = dict(reason='outside_assigned_support',
                            support_check=deepcopy(task.task_info['clutter_support_checks'][prim]))
                    elif step == batches // 2:
                        midpoint[prim] = np.array(state.position)
                    elif np.linalg.norm(np.asarray(state.position) - midpoint[prim]) > .01:
                        failures[prim] = dict(reason='not_settled',
                            displacement_m=float(np.linalg.norm(np.asarray(state.position) - midpoint[prim])))
                    if prim not in failures:
                        obj = next(o for o in task._native_layout.objects if o.prim_path == prim)
                        reason = task._native_cleanup._settled_object_reason(
                            task._native_selected_cleanup, snapshot, obj)
                        if reason:
                            failures[prim] = dict(reason='settled_geometry_rejected',
                                geometry_reason=reason,
                                details=deepcopy(task.task_info.get('native_settled_geometry_failure')))
        return failures
    finally:
        mujoco.mj_setState(model, data, saved, flags)
        simulator.forward()
        # forward refreshes derived poses/contacts but may update warm-start
        # integration fields. Restore those too for an exact initial state.
        mujoco.mj_setState(model, data, saved, flags)
        if checks is None:
            task.task_info.pop('clutter_support_checks', None)
        else:
            task.task_info['clutter_support_checks'] = checks
        if geometry_failure is None:
            task.task_info.pop('native_settled_geometry_failure', None)
        else:
            task.task_info['native_settled_geometry_failure'] = geometry_failure


def retained_background_layout(layout, audit, failures):
    """Keep requested counts and distinguish physical rejection from zero draws."""
    removed = [o for o in layout.objects if o.prim_path in failures]
    if any(o.role != 'scene_background' for o in removed):
        raise ValueError('Background admission cannot remove target candidates')
    counts = Counter(o.support_id for o in removed)
    audit = deepcopy(audit)
    audit['physical_admission'] = dict(duration_s=BACKGROUND_SETTLE_DURATION_S,
        proposed_count=audit['placed_count'], rejected_count=len(removed),
        failures=[dict(object_id=o.object_id, support_id=o.support_id,
                       prim_path=o.prim_path, **failures[o.prim_path]) for o in removed])
    for row in audit['surfaces']:
        count = counts[row['support_id']]
        if count:
            row['placed_count'] -= count
            row['status'] = 'placement_shortfall'
            row['failures']['physical_admission_rejected'] = count
    rejected_ids = {o.object_id for o in removed}
    audit['instance_source_object_ids'] = {k:v for k,v in audit['instance_source_object_ids'].items()
                                         if k not in rejected_ids}
    audit['object_configs'] = [c for c in audit['object_configs'] if c['prim_path'] not in failures]
    audit['placed_count'] -= len(removed)
    return replace(layout, objects=tuple(o for o in layout.objects if o.prim_path not in failures)), audit
