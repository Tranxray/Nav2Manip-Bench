"""Restore and compare MuJoCo integration state in the live evaluator."""
from __future__ import annotations

from typing import Any

import numpy as np

from long_horizon_vla.benchmark.capture import MODEL_FIELDS, sha256_array


def _mj(env):
    sim = env._require_simulator()
    return sim, sim.model._model, sim.data._data


def integration_state(env) -> np.ndarray:
    import mujoco
    _, model, data = _mj(env)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def apply_integration_state(env, state: np.ndarray, model_state: dict[str, np.ndarray]) -> None:
    import mujoco
    _, model, data = _mj(env)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    if len(state) != mujoco.mj_stateSize(model, spec):
        raise ValueError("frozen integration state dimension differs from this model")
    for name, value in model_state.items():
        target = getattr(model, name)
        if target.shape != value.shape:
            raise ValueError(f"frozen model array shape mismatch: {name}")
        target[:] = value
    mujoco.mj_setState(model, data, state, spec)
    mujoco.mj_forward(model, data)
    # mj_forward refreshes derived buffers; reinstall the exact integration
    # state, including warmstart, before anything steps.
    mujoco.mj_setState(model, data, state, spec)


ROBOT_CONTACTS_OFF = "benchmark_robot_contacts_off"


def named_state(env) -> dict[str, Any]:
    """World-independent state: named joints and free bodies.

    Two worlds that compile different asset sets have different integration
    vectors; this form compares their shared entities by name.
    """
    import mujoco
    _, model, data = _mj(env)
    joints: dict[str, list[float]] = {}
    bodies: dict[str, list[float]] = {}
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        adr, kind = int(model.jnt_qposadr[j]), int(model.jnt_type[j])
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[j]))
            if body:
                bodies[body] = data.qpos[adr:adr + 7].tolist()
        elif name and kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            joints[name] = [float(data.qpos[adr]), float(data.qvel[int(model.jnt_dofadr[j])])]
    return {"time": float(data.time), "joints": joints, "free_bodies": bodies}


BASE_JOINTS = ("base_x_joint", "base_y_joint", "base_yaw_joint")


def base_qpos_addresses(env) -> dict[str, int]:
    """qpos indices of the planar base joints (x, y, yaw) in this world."""
    import mujoco
    _, model, _ = _mj(env)
    addresses = {}
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for key in BASE_JOINTS:
            if name.endswith("/" + key) or name == key:
                addresses[key] = int(model.jnt_qposadr[j])
    if len(addresses) != len(BASE_JOINTS):
        raise RuntimeError(f"robot base joints not found: {sorted(addresses)}")
    return addresses


def compare_named_states(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    joints = sorted(set(a["joints"]) & set(b["joints"]))
    bodies = sorted(set(a["free_bodies"]) & set(b["free_bodies"]))
    dq = [abs(a["joints"][k][0] - b["joints"][k][0]) for k in joints]
    dv = [abs(a["joints"][k][1] - b["joints"][k][1]) for k in joints]
    dp = [float(np.linalg.norm(np.subtract(a["free_bodies"][k][:3], b["free_bodies"][k][:3])))
          for k in bodies]
    worst = joints[int(np.argmax(dq))] if dq else None
    return {"common_joints": len(joints), "common_free_bodies": len(bodies),
            "only_a": sorted(set(a["free_bodies"]) - set(b["free_bodies"])),
            "only_b": sorted(set(b["free_bodies"]) - set(a["free_bodies"])),
            "max_joint_pos_abs_diff": max(dq, default=0.0), "worst_joint": worst,
            "max_joint_vel_abs_diff": max(dv, default=0.0),
            "max_free_body_pos_diff_m": max(dp, default=0.0),
            "time_diff": abs(a["time"] - b["time"])}
