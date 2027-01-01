"""Single previous-state seed IK for Momanip right-arm trajectory candidates.

This solver optimizes pose and joint bounds only. Returned finite candidates
must pass the caller's existing trajectory, self/world collision and physical
acceptance. It never calls Pyroki, retries a seed, or restarts a sequence.

The solver permits 32 evaluations and stops early on pose convergence.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

POSITION_TOLERANCE_M = 0.001
ROTATION_TOLERANCE_RAD = 0.02
MAX_NFEV = 32
RIGHT_ARM_NAMES = tuple(f"right_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_SLICE = slice(13, 20)


class StrictThresholdReached(Exception):
    """Internal successful early stop, supported across SciPy versions."""


class UrdfForwardKinematics:
    """Small dependency-free URDF FK for one base-to-target chain."""

    def __init__(
        self,
        urdf_path: Path,
        base_link: str = "base_link",
        target_link: str = "right_gripper_tcp_link",
    ) -> None:
        root = ElementTree.parse(urdf_path).getroot()
        by_child: dict[str, dict] = {}
        for element in root.findall("joint"):
            parent = element.find("parent")
            child = element.find("child")
            if parent is None or child is None:
                continue
            origin = element.find("origin")
            axis = element.find("axis")
            xyz = self._numbers(None if origin is None else origin.get("xyz"))
            rpy = self._numbers(None if origin is None else origin.get("rpy"))
            joint_axis = self._numbers(
                None if axis is None else axis.get("xyz"), (1.0, 0.0, 0.0)
            )
            fixed = np.eye(4)
            fixed[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            fixed[:3, 3] = xyz
            by_child[str(child.get("link"))] = {
                "name": str(element.get("name")),
                "type": str(element.get("type", "fixed")),
                "parent": str(parent.get("link")),
                "origin": fixed,
                "axis": joint_axis,
            }
        chain = []
        link = target_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(
                    f"Cannot resolve URDF chain {base_link} -> {target_link} at {link}"
                )
            joint = by_child[link]
            if any(item["name"] == joint["name"] for item in chain):
                raise ValueError("Cyclic URDF chain")
            chain.append(joint)
            link = joint["parent"]
        self.chain = tuple(reversed(chain))

    @staticmethod
    def _numbers(
        value: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> np.ndarray:
        return np.asarray(default if value is None else value.split(), dtype=np.float64)


class AdaptedFK:
    def __init__(self, urdf, positions, chain=None):
        self.chain = (
            chain if chain is not None else UrdfForwardKinematics(Path(urdf)).chain
        )
        self.fixed = dict(positions)
        self.indices = {n: i for i, n in enumerate(RIGHT_ARM_NAMES)}
        names = tuple(j["name"] for j in self.chain if j["name"] in self.indices)

        if names != RIGHT_ARM_NAMES:
            raise ValueError(f"Unsupported right-arm chain: {names}")

    def pose_and_jacobian(self, q20):
        positions = {**self.fixed, **dict(zip(RIGHT_ARM_NAMES, q20[RIGHT_ARM_SLICE]))}
        T = np.eye(4)
        origins = np.zeros((7, 3))
        axes = np.zeros((7, 3))
        kinds = [None] * 7
        for j in self.chain:
            T = T @ j["origin"]
            axis = np.asarray(j["axis"], float)
            norm = np.linalg.norm(axis)
            axis = axis / norm if norm else np.array([1.0, 0, 0])
            name = j["name"]
            kind = j["type"]
            if name in self.indices:
                i = self.indices[name]
                origins[i] = T[:3, 3]
                axes[i] = T[:3, :3] @ axis
                kinds[i] = kind
            motion = np.eye(4)
            value = positions.get(name, 0.0)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            elif kind == "prismatic":
                motion[:3, 3] = axis * value
            T = T @ motion
        linear = np.zeros((3, 7))
        angular = np.zeros((3, 7))
        for i, kind in enumerate(kinds):
            if kind in ("revolute", "continuous"):
                linear[:, i] = np.cross(axes[i], T[:3, 3] - origins[i])
                angular[:, i] = axes[i]
            elif kind == "prismatic":
                linear[:, i] = axes[i]
        return T, linear, angular

    def pose(self, q20):
        return self.pose_and_jacobian(q20)[0]


def right_log_jacobian_inverse(rotvec: np.ndarray) -> np.ndarray:
    """Inverse SO(3) right Jacobian for Log(R Exp(delta))."""
    vector = np.asarray(rotvec, dtype=float).reshape(3)
    theta = float(np.linalg.norm(vector))
    skew = np.asarray(
        [
            [0.0, -vector[2], vector[1]],
            [vector[2], 0.0, -vector[0]],
            [-vector[1], vector[0], 0.0],
        ],
        dtype=float,
    )
    if theta < 1.0e-7:
        coefficient = 1.0 / 12.0 + theta * theta / 720.0
    else:
        coefficient = 1.0 / (theta * theta) - (1.0 + math.cos(theta)) / (
            2.0 * theta * math.sin(theta)
        )
    return np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)


class PoseObjective:
    def __init__(
        self,
        arm_fk: AdaptedFK,
        q_fixed: np.ndarray,
        target: np.ndarray,
        continuity_reference: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> None:
        self.arm_fk = arm_fk
        self.q_fixed = np.asarray(q_fixed, dtype=float).copy()
        self.target = np.asarray(target, dtype=float)
        self.continuity_reference = np.asarray(continuity_reference, dtype=float)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.cached_arm: np.ndarray | None = None
        self.cached: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self.early_arm: np.ndarray | None = None
        self.function_calls = 0
        self.jacobian_calls = 0

    def evaluate(self, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        arm_array = np.asarray(arm, dtype=float)
        if self.cached_arm is not None and np.array_equal(arm_array, self.cached_arm):
            assert self.cached is not None
            return self.cached
        q20 = self.q_fixed.copy()
        q20[RIGHT_ARM_SLICE] = arm_array
        actual, linear, angular = self.arm_fk.pose_and_jacobian(q20)
        translation = actual[:3, 3] - self.target[:3, 3]
        rotvec = Rotation.from_matrix(
            self.target[:3, :3] @ actual[:3, :3].T
        ).as_rotvec()
        residual = np.concatenate(
            [
                translation / POSITION_TOLERANCE_M,
                rotvec / ROTATION_TOLERANCE_RAD,
            ]
        )
        jacobian = np.vstack(
            [
                linear / POSITION_TOLERANCE_M,
                (-right_log_jacobian_inverse(rotvec) @ angular)
                / ROTATION_TOLERANCE_RAD,
            ]
        )
        position_m = float(np.linalg.norm(translation))
        rotation_rad = float(np.linalg.norm(rotvec))
        self.cached_arm = arm_array.copy()
        self.cached = (residual, jacobian, position_m, rotation_rad)
        return self.cached

    def fun(self, arm: np.ndarray) -> np.ndarray:
        self.function_calls += 1
        residual, _, position, rotation = self.evaluate(arm)
        if position <= POSITION_TOLERANCE_M and rotation <= ROTATION_TOLERANCE_RAD:
            self.early_arm = np.asarray(arm, float).copy()
            raise StrictThresholdReached()
        return residual

    def jac(self, arm: np.ndarray) -> np.ndarray:
        self.jacobian_calls += 1
        _, jacobian, _, _ = self.evaluate(arm)
        return jacobian


def solve_single(fk, q_fixed, target, seed, reference, lower, upper, max_nfev):
    obj = PoseObjective(fk, q_fixed, target, reference, lower, upper)
    t = time.perf_counter()
    early = False
    try:
        result = least_squares(
            obj.fun,
            np.asarray(seed),
            jac=obj.jac,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            x_scale="jac",
            tr_solver="lsmr",
            tr_options={"regularize": True},
        )
        arm = np.asarray(result.x)
        status = int(result.status)
    except StrictThresholdReached:
        arm = obj.early_arm
        early = True
        status = "strict_pose_early_stop"
    _, _, pos, rot = obj.evaluate(arm)
    return {
        "right_arm_q": arm,
        "elapsed_s": time.perf_counter() - t,
        "position_residual_m": pos,
        "rotation_residual_rad": rot,
        "strict_success": bool(pos <= 0.001 and rot <= 0.02),
        "strict_threshold_early_stop": early,
        "nfev": obj.function_calls,
        "njev": obj.jacobian_calls,
        "optimizer_status": status,
        "seed_name": "previous_q",
        "candidate_count": 1,
    }


class SingleSeedIK:
    """Adapt the public Galbot joint order to the tested seven-axis solver."""

    def __init__(self, external_joint_names, urdf_path):
        self.names = tuple(external_joint_names)
        self.urdf = Path(urdf_path)
        self.chain = UrdfForwardKinematics(self.urdf).chain
        self.idx = np.array([self.names.index(n) for n in RIGHT_ARM_NAMES])
        self.limits = {}
        for joint in ElementTree.parse(self.urdf).getroot().findall("joint"):
            limit = joint.find("limit")
            if limit is not None:
                self.limits[joint.get("name")] = (
                    float(limit.get("lower", "-inf")),
                    float(limit.get("upper", "inf")),
                )

    def solve(self, req):
        # Import only for the public request contract; no Pyroki solve call.
        from .ik_pyroki_plan import select_target_link_and_target

        started = time.perf_counter()
        link, target = select_target_link_and_target(req)
        mask = np.ones(len(self.names), bool)
        for lock, indices in (
            (req.lock_legs, req.idxs_legs),
            (req.lock_l_arm, req.idxs_l_arm),
            (req.lock_r_arm, req.idxs_r_arm),
            (req.lock_head, req.head_idxs),
        ):
            if lock and indices is not None:
                mask[np.asarray(indices, int)] = False
        mask[-2:] = False
        if link != "right_gripper_tcp_link" or set(np.flatnonzero(mask)) != set(
            self.idx
        ):
            raise ValueError("single-seed IK requires only the right arm to be active")
        q = np.asarray(req.start_q, float)
        target = np.asarray(target, float)
        if q.shape != (len(self.names),) or not np.all(np.isfinite(q)):
            raise ValueError("invalid start joint state")
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise ValueError("invalid target pose")
        current = q[self.idx]
        lower = np.array([self.limits[n][0] for n in RIGHT_ARM_NAMES])
        upper = np.array([self.limits[n][1] for n in RIGHT_ARM_NAMES])
        for i, name in enumerate(RIGHT_ARM_NAMES):
            lower[i] = max(lower[i], (req.joint_lower_bounds or {}).get(name, -np.inf))
            upper[i] = min(upper[i], (req.joint_upper_bounds or {}).get(name, np.inf))
        if not np.all(np.isfinite([lower, upper])) or np.any(lower >= upper):
            raise ValueError("invalid or empty joint bounds")
        fk = AdaptedFK(self.urdf, dict(zip(self.names, q, strict=True)), self.chain)
        q20 = np.zeros(20)
        q20[RIGHT_ARM_SLICE] = current
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(target[[1, 2, 3, 0]]).as_matrix()
        transform[:3, 3] = target[4:]
        seed = np.clip(current, lower + 1e-9, upper - 1e-9)
        result = solve_single(fk, q20, transform, seed, current, lower, upper, MAX_NFEV)
        answer = q.copy()
        answer[self.idx] = result.pop("right_arm_q")
        if not np.all(np.isfinite(answer)):
            raise ValueError("nonfinite IK candidate")
        result.update(
            adapter_wall_s=time.perf_counter() - started,
            max_joint_delta_rad=float(np.max(np.abs(answer - q))),
            used_original=False,
        )
        return answer, result
