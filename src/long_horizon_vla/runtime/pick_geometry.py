"""Read pick measurements from MuJoCo's last completed control step."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

_SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))


# Keep tip contact distinct from other load-bearing surfaces of the G1 hand.
LEFT_TIP = 1
RIGHT_TIP = 2
BOTH_TIPS = LEFT_TIP | RIGHT_TIP
_PALM = 4
_LEFT_KNUCKLE = 8
_RIGHT_KNUCKLE = 16
_HAND_LINKS = {
    "right_gripper_l_finger_link": LEFT_TIP,
    "right_gripper_r_finger_link": RIGHT_TIP,
    "right_gripper_base_link": _PALM,
    **{f"right_gripper_{side}_{joint}_link": bit
       for side, bit in (("l", _LEFT_KNUCKLE), ("r", _RIGHT_KNUCKLE))
       for joint in ("knuckle", "inner_knuckle")},
}


def bilateral_contact(mask: int) -> bool:
    """Both opposing sides must touch the target in the same control sample."""
    return bool(mask & (LEFT_TIP | _LEFT_KNUCKLE) and mask & (RIGHT_TIP | _RIGHT_KNUCKLE))


def right_gripper_mask(body_name: str) -> int:
    """Contact bits for a resolved G1 body path. Excludes the wrist and TCP."""
    return _HAND_LINKS.get(body_name.rsplit("/", 1)[-1], 0)


@dataclass(frozen=True)
class ObjectPose:
    pos: np.ndarray
    quat_xyzw: np.ndarray
    center: np.ndarray
    bottom_z: float


@dataclass(frozen=True)
class PickSample:
    """World poses in metres and xyzw order, plus the two task-relative poses."""

    tcp_pos: np.ndarray
    tcp_quat_xyzw: np.ndarray
    base_pos: np.ndarray
    base_quat_xyzw: np.ndarray
    eef_base_pos: np.ndarray
    target_pos: np.ndarray
    target_quat_xyzw: np.ndarray
    target_center: np.ndarray
    target_bottom_z: float
    obj_to_tcp: float
    relative_pose: tuple[np.ndarray, np.ndarray] | None
    objects: dict[str, ObjectPose]
    bilateral_finger_target_contact: bool
    platforms: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    right_gripper_target_contact: bool = False
    bilateral_gripper_target_contact: bool = False


def _rotation(q):
    # Keep the arithmetic of the task's xyzw rotation matrix. Only the
    # relative grasp pose explicitly normalizes its inputs.
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def _pose(data, body):
    return data.xpos[body].copy(), data.xquat[body, [1, 2, 3, 0]]


def _relative_pose(tcp, tcp_q, target):
    obj_q = target.quat_xyzw
    if not all(np.isfinite(v).all() for v in (tcp, tcp_q, target.pos, obj_q)):
        return None
    tcp_norm, obj_norm = np.linalg.norm(tcp_q), np.linalg.norm(obj_q)
    if min(tcp_norm, obj_norm) <= 1e-9:
        return None
    world_to_tcp = _rotation(tcp_q / tcp_norm).T
    return (world_to_tcp @ (target.pos - tcp),
            world_to_tcp @ _rotation(obj_q / obj_norm))


def _initial_center(model, data, ids, body):
    """Recover the target's local grasp reference from its S0 world AABB."""
    pos, quat = _pose(data, body)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for geom in ids:
        center, half = model.geom_aabb[geom].reshape(2, 3)
        origin = data.geom_xpos[geom]
        if np.any(half > 1e-9):
            rot = data.geom_xmat[geom].reshape(3, 3)
            corners = (origin + rot @ center) + (_SIGNS * half) @ rot.T
            low = np.minimum(low, corners.min(axis=0))
            high = np.maximum(high, corners.max(axis=0))
        else:
            low = np.minimum(low, origin - model.geom_size[geom])
            high = np.maximum(high, origin + model.geom_size[geom])
    if not len(ids):
        return np.zeros(3)
    return _rotation(quat).T @ ((low + high) / 2 - pos)


class PickGeometry:
    """Construct once after restoring S0, then sample after each control step.

    Measurements use the same pose and contact buffers as the evaluator's
    snapshot. Recomputing forward kinematics from integrated qpos would sample
    a different instant, even if done with a scratch copy of MjData.
    """

    def __init__(self, model, data, task_info, robot_prim_path):
        self.data = data
        self.target = task_info["target_prim_path"]
        self.tcp_id = model.body(f"{robot_prim_path}/right_gripper_tcp_link").id
        self.base_id = model.body(f"{robot_prim_path}/omni_chassis_base_link").id

        # Anonymous collision meshes inherit the nearest named ancestor.
        names = [model.body(i).name or "" for i in range(model.nbody)]
        owners = names.copy()
        for i in range(1, len(owners)):
            if not owners[i]:
                owners[i] = owners[model.body_parentid[i]]

        def is_target(name):
            return name == self.target or name.startswith(self.target + "/")

        target_geoms = []
        self._target_contact = []
        self._gripper = []
        for g, body in enumerate(model.geom_bodyid):
            # The reset sampler enumerates mapped bodies, i.e. named bodies.
            if is_target(names[body]):
                target_geoms.append(g)
            name = owners[body]
            self._target_contact.append(is_target(name))
            self._gripper.append(right_gripper_mask(name))

        self._platforms = {}
        platforms = [*(task_info.get("platforms") or []), task_info.get("active_platform")]
        for platform in platforms:
            if platform and platform.get("prim_path"):
                path = platform["prim_path"]
                self._platforms[path] = model.body(path).id

        self._objects = {}
        for spec in task_info["objects"]:
            path = spec["prim_path"]
            body = model.body(path).id
            center = np.asarray(spec["geometry_center"], dtype=float)
            size = np.asarray(spec["dimensions"], dtype=float)
            if center.shape != (3,) or size.shape != (3,):
                raise ValueError(f"Missing object box for {path}")
            # Bottom height always uses the metadata box. The target centre
            # for grasp proximity instead follows the reset-time AABB centre.
            corners = center + _SIGNS * (0.5 * size)
            if path == self.target:
                center = _initial_center(model, data, target_geoms, body)
            self._objects[path] = body, center, corners
        if self.target not in self._objects:
            raise ValueError("Missing pick target in task objects")

    def _target_gripper_mask(self) -> int:
        mask = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            a, b = contact.geom1, contact.geom2
            if self._target_contact[a]:
                mask |= self._gripper[b]
            if self._target_contact[b]:
                mask |= self._gripper[a]
            if mask & BOTH_TIPS == BOTH_TIPS:
                break
        return mask

    def sample(self) -> PickSample:
        objects = {}
        for path, (body, center, corners) in self._objects.items():
            pos, quat = _pose(self.data, body)
            rot = _rotation(quat)
            bottom = float((pos + corners @ rot.T)[:, 2].min())
            objects[path] = ObjectPose(pos, quat, pos + rot @ center, bottom)

        target = objects[self.target]
        tcp, tcp_q = _pose(self.data, self.tcp_id)
        base, base_q = _pose(self.data, self.base_id)
        # Preserve the task's homogeneous transform order for the rest check.
        world_to_base = np.eye(4)
        # Multiply the transposed rotation directly. Re-reading a row-major
        # copy can change the reduction order by one floating-point unit.
        rotation = _rotation(base_q)
        world_to_base[:3, :3] = rotation.T
        world_to_base[:3, 3] = -rotation.T @ base
        tcp_in_world = np.eye(4)
        tcp_in_world[:3, 3] = tcp
        eef_base_pos = (world_to_base @ tcp_in_world)[:3, 3].copy()

        mask = self._target_gripper_mask()
        return PickSample(
            tcp_pos=tcp, tcp_quat_xyzw=tcp_q, base_pos=base, base_quat_xyzw=base_q,
            eef_base_pos=eef_base_pos, target_pos=target.pos,
            target_quat_xyzw=target.quat_xyzw, target_center=target.center,
            target_bottom_z=target.bottom_z,
            obj_to_tcp=float(np.linalg.norm(target.center - tcp)),
            relative_pose=_relative_pose(tcp, tcp_q, target), objects=objects,
            platforms={p: _pose(self.data, i) for p, i in self._platforms.items()},
            bilateral_finger_target_contact=mask & BOTH_TIPS == BOTH_TIPS,
            right_gripper_target_contact=bool(mask),
            bilateral_gripper_target_contact=bilateral_contact(mask),
        )
