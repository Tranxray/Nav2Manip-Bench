from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from .math_utils import rotation_error


@dataclass(slots=True)
class IKSolverConfig:
    mjcf_path: str
    joint_names: Sequence[str]
    link_name: str
    max_iters: int = 200
    damping: float = 1e-3
    position_tolerance: float = 2e-3
    rotation_tolerance: float = 2e-2
    step_size_limit: float = 0.15
    # Keep redundant solutions away from physical stops.  A zero default
    # preserves existing callers; delta-EEF consumers should use the same
    # interior margin as their trajectory acceptance contract.
    joint_limit_margin: float = 0.0


class MujocoIKSolver:
    """Numerical IK solver backed by a standalone MuJoCo model."""

    def __init__(self, config: IKSolverConfig) -> None:
        self.config = config
        self._model = mujoco.MjModel.from_xml_path(config.mjcf_path)
        self._data = mujoco.MjData(self._model)
        self._joint_addr = {}
        self._dof_addr = {}
        self._lower_limit = []
        self._upper_limit = []
        for name in config.joint_names:
            joint_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"Joint {name} not found in {config.mjcf_path}")
            self._joint_addr[name] = self._model.jnt_qposadr[joint_id]
            self._dof_addr[name] = self._model.jnt_dofadr[joint_id]
            if self._model.jnt_limited[joint_id]:
                self._lower_limit.append(self._model.jnt_range[joint_id, 0])
                self._upper_limit.append(self._model.jnt_range[joint_id, 1])
            else:
                self._lower_limit.append(-np.pi)
                self._upper_limit.append(np.pi)
        self._lower_limit = np.array(self._lower_limit, dtype=float)
        self._upper_limit = np.array(self._upper_limit, dtype=float)
        margin = float(config.joint_limit_margin)
        if not np.isfinite(margin) or margin < 0.0:
            raise ValueError("joint_limit_margin must be finite and non-negative")
        self._lower_limit += margin
        self._upper_limit -= margin
        if np.any(self._lower_limit >= self._upper_limit):
            raise ValueError("joint_limit_margin leaves an empty joint range")
        self._link_body_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, config.link_name
        )
        if self._link_body_id < 0:
            raise ValueError(f"Link {config.link_name} not found in {config.mjcf_path}")
        self._template_qpos = self._data.qpos.copy()

    def _pack_full_qpos(self, partial: np.ndarray) -> np.ndarray:
        full_qpos = self._template_qpos.copy()
        for value, name in zip(partial, self.config.joint_names, strict=True):
            full_qpos[self._joint_addr[name]] = value
        return full_qpos

    def _current_pose(self) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_forward(self._model, self._data)
        pos = self._data.xpos[self._link_body_id].copy()
        rot = self._data.xmat[self._link_body_id].reshape(3, 3).copy()
        return pos, rot

    def _link_jacobian(self) -> np.ndarray:
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        mujoco.mj_jacBody(self._model, self._data, jacp, jacr, self._link_body_id)
        full_jac = np.vstack([jacp, jacr])
        cols = [self._dof_addr[name] for name in self.config.joint_names]
        return full_jac[:, cols]

    def solve(
        self,
        target_translation: Iterable[float],
        target_rotation: np.ndarray,
        *,
        initial_qpos: Iterable[float],
    ) -> tuple[bool, np.ndarray]:
        q = np.asarray(initial_qpos, dtype=float).copy()
        q = np.clip(q, self._lower_limit, self._upper_limit)
        for _ in range(self.config.max_iters):
            self._data.qpos[:] = self._pack_full_qpos(q)
            pos, rot = self._current_pose()
            pos_err = np.asarray(target_translation, dtype=float) - pos
            rot_err = rotation_error(target_rotation, rot)
            if (
                np.linalg.norm(pos_err) < self.config.position_tolerance
                and np.linalg.norm(rot_err) < self.config.rotation_tolerance
            ):
                return True, q.copy()
            J = self._link_jacobian()
            error_vec = np.concatenate([pos_err, rot_err])
            damping_matrix = self.config.damping * np.eye(len(self.config.joint_names))
            JT = J.T
            dq = np.linalg.solve(JT @ J + damping_matrix, JT @ error_vec)
            max_step = np.max(np.abs(dq))
            if max_step > self.config.step_size_limit:
                dq = dq / max_step * self.config.step_size_limit
            q = np.clip(q + dq, self._lower_limit, self._upper_limit)
        return False, q.copy()


__all__ = ["IKSolverConfig", "MujocoIKSolver"]
