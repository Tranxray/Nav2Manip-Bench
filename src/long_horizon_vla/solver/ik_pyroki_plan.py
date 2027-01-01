import os
import time
from contextvars import ContextVar
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as onp
import pyroki as pk
import yourdfpy
from jax.typing import ArrayLike
from jaxls import Cost
from loguru import logger as loguru_logger
from pyroki.collision import HalfSpace, RobotCollision, Sphere

if TYPE_CHECKING:
    from long_horizon_vla.solver.sphere_self_collision import SelfCollisionSpheres

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# Set only while a Momanip episode is planning.  The callback keeps the trace
# in that episode's task_info; ordinary solver users pay no tracing overhead.
IK_TIMING_SINK: ContextVar[object | None] = ContextVar(
    "momanip_ik_timing_sink", default=None
)
IK_TIMING_PHASE: ContextVar[str] = ContextVar(
    "momanip_ik_timing_phase", default="unscoped"
)


def _recorded_ik_solve(path: str, solve_fn, *args, bounds_active: bool, **kwargs):
    sink = IK_TIMING_SINK.get()
    if sink is None:
        return solve_fn(*args, **kwargs)
    started = time.monotonic()
    status = "ok"
    error_type = None
    try:
        result = solve_fn(*args, **kwargs)
        # JAX dispatch is asynchronous.  The per-call measurement must include
        # device execution and any compilation triggered by this request.
        jax.block_until_ready(result)
        return result
    except Exception as exc:
        status = "exception"
        error_type = type(exc).__name__
        raise
    finally:
        sink(
            {
                "path": path,
                "phase": IK_TIMING_PHASE.get(),
                "solver_s": float(time.monotonic() - started),
                "status": status,
                "error_type": error_type,
                "bounds_active": bool(bounds_active),
            }
        )
init_joint_names = [
    "leg_joint1",  #  1  3  2
    "leg_joint2",
    "leg_joint3",
    "leg_joint4",
    "leg_joint5",
    "head_joint1",
    "head_joint2",
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_arm_joint7",
    "right_gripper_r_knuckle_joint",
    "left_gripper_r_knuckle_joint",
]


def get_indices(substring):
    return [i for i, name in enumerate(init_joint_names) if substring in name]


def build_null_space_arrays(
    null_space_targets: dict[str, float] | None,
    weight: float = 1.2,
    joint_names: Sequence[str] = init_joint_names,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """把 {joint_name: target} 映射成与 init_joint_names 对齐的 (q, w) 数组。

    指定关节权重为 weight、目标为给定值；其余权重 0（不偏置）。None/空 → 全 0。
    """
    q = onp.zeros(len(joint_names), dtype=float)
    w = onp.zeros(len(joint_names), dtype=float)
    if null_space_targets:
        for name, target_val in null_space_targets.items():
            if name in joint_names:
                idx = joint_names.index(name)
                q[idx] = float(target_val)
                w[idx] = float(weight)
    return jnp.asarray(q, dtype=jnp.float32), jnp.asarray(w, dtype=jnp.float32)


def build_joint_bound_arrays(
    lower_bounds: dict[str, float] | None,
    upper_bounds: dict[str, float] | None,
    joint_names: Sequence[str] = init_joint_names,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build optional per-joint hard-bound arrays aligned with planner joints."""
    lower = onp.zeros(len(joint_names), dtype=float)
    upper = onp.zeros(len(joint_names), dtype=float)
    lower_mask = onp.zeros(len(joint_names), dtype=float)
    upper_mask = onp.zeros(len(joint_names), dtype=float)
    for mapping, values, mask in (
        (lower_bounds, lower, lower_mask),
        (upper_bounds, upper, upper_mask),
    ):
        if not mapping:
            continue
        for name, value in mapping.items():
            if name not in joint_names:
                raise ValueError(f"Unknown joint bound name: {name!r}")
            index = joint_names.index(name)
            values[index] = float(value)
            mask[index] = 1.0
    return tuple(
        jnp.asarray(value, dtype=jnp.float32)
        for value in (lower, upper, lower_mask, upper_mask)
    )


@jaxls.Cost.factory(kind="constraint_leq_zero", name="OptionalJointBounds")
def optional_joint_bounds_constraint(
    vals,
    joint_var,
    lower,
    upper,
    lower_mask,
    upper_mask,
):
    q = vals[joint_var]
    return jnp.concatenate(
        [
            (lower - q) * lower_mask,
            (q - upper) * upper_mask,
        ]
    )


# print(get_indices("left_arm"))


def _as_index_array(idxs: Sequence[int]) -> jnp.ndarray:
    return jnp.asarray(idxs, dtype=jnp.int32)


def build_joint_mask(req: "PlanningRequest") -> jnp.ndarray:
    # 根据请求构建关节优化的启用/锁定掩码。
    idx_map = jnp.ones(len(init_joint_names), dtype=jnp.int32)
    if req.lock_legs and req.idxs_legs is not None:
        idx_map = idx_map.at[_as_index_array(req.idxs_legs)].set(0)
    if req.lock_l_arm and req.idxs_l_arm is not None:
        idx_map = idx_map.at[_as_index_array(req.idxs_l_arm)].set(0)
    if req.lock_r_arm and req.idxs_r_arm is not None:
        idx_map = idx_map.at[_as_index_array(req.idxs_r_arm)].set(0)
    if req.lock_head and req.head_idxs is not None:
        idx_map = idx_map.at[_as_index_array(req.head_idxs)].set(0)
    n = len(init_joint_names)
    idx_map = idx_map.at[jnp.array([n - 2, n - 1])].set(0)
    return idx_map


def build_arm_only_mask(req: "PlanningRequest", arm: str) -> jnp.ndarray:
    # 仅对指定手臂启用优化，其余关节锁定。
    idx_map = jnp.ones(len(init_joint_names), dtype=jnp.int32)
    if req.head_idxs is not None:
        idx_map = idx_map.at[_as_index_array(req.head_idxs)].set(0)
    if req.idxs_legs is not None:
        idx_map = idx_map.at[_as_index_array(req.idxs_legs)].set(0)
    if arm == "left":
        if req.idxs_r_arm is not None:
            idx_map = idx_map.at[_as_index_array(req.idxs_r_arm)].set(0)
    elif arm == "right":
        if req.idxs_l_arm is not None:
            idx_map = idx_map.at[_as_index_array(req.idxs_l_arm)].set(0)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    n = len(init_joint_names)
    idx_map = idx_map.at[jnp.array([n - 2, n - 1])].set(0)
    return idx_map


def select_target_link_and_target(req: "PlanningRequest") -> tuple[str, ArrayLike]:
    # 选择要追踪的末端连杆与目标位姿。
    if req.target_l_arm_pose_in_base is not None:
        return req.link_name_l_hand, req.target_l_arm_pose_in_base
    if req.target_r_arm_pose_in_base is not None:
        return req.link_name_r_hand, req.target_r_arm_pose_in_base
    if req.target_head_pose_in_base is not None:
        return req.link_name_head, req.target_head_pose_in_base
    raise ValueError("No target pose provided in request.")


@jdc.jit
def _compute_pose_error(
    robot: pk.Robot,
    joint_cfg: jax.Array,
    target_link_index: jax.Array,
    target_wxyz: jax.Array,
    target_position: jax.Array,
) -> jax.Array:
    """Compute position error between actual and target pose.

    Returns:
        pos_error: Position error (Euclidean distance in meters).
    """
    Ts_world_link = robot.forward_kinematics(joint_cfg)
    actual_pose = jaxlie.SE3(Ts_world_link[target_link_index])

    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )

    pose_error = (actual_pose.inverse() @ target_pose).log()
    pos_error = jnp.linalg.norm(pose_error[:3])

    return pos_error


@jdc.jit
def _compute_manip_yoshikawa(
    robot: pk.Robot,
    joint_cfg: jax.Array,
    target_link_index: jax.Array,
    joint_indices: Sequence[int] | None = None,
) -> jax.Array:
    """Compute Yoshikawa manipulability for a link."""
    jacobian = jax.jacfwd(
        lambda q: jaxlie.SE3(robot.forward_kinematics(q)).translation()
    )(joint_cfg)[target_link_index]
    if joint_indices is not None:
        jacobian = jacobian[:, jnp.asarray(joint_indices, dtype=jnp.int32)]
    JJT = jacobian @ jacobian.T
    return jnp.sqrt(jnp.maximum(0.0, jnp.linalg.det(JJT)))


def _manipulability_residual_subset(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    joint_var: jaxls.Var[jax.Array],
    target_link_indices: jax.Array,
    joint_indices: Sequence[int] | None = None,
    weight: jax.Array | float = 1.0,
) -> jax.Array:
    """Residual penalizing low manipulability using a subset of joints."""
    cfg = vals[joint_var]
    if target_link_indices.ndim == 0:
        vmapped_manip = _compute_manip_yoshikawa(
            robot, cfg, target_link_indices, joint_indices
        )
    else:
        vmapped_manip = jax.vmap(
            _compute_manip_yoshikawa, in_axes=(None, None, 0, None)
        )(robot, cfg, target_link_indices, joint_indices)
    residual = 1.0 / (vmapped_manip + 1e-6)
    return (residual * weight).flatten()


manipulability_cost_subset = Cost.factory(_manipulability_residual_subset)


if TYPE_CHECKING:

    @dataclass(slots=True)
    class PlanningRequest:
        """
        Defines the planning problem inputs.
        """

        start_base_pos: ArrayLike
        start_base_wxyz: ArrayLike
        start_q: ArrayLike

        target_base_pos: ArrayLike | None = None
        target_base_wxyz: ArrayLike | None = None

        target_l_arm_pose_in_base: ArrayLike | None = None
        target_r_arm_pose_in_base: ArrayLike | None = None
        target_head_pose_in_base: ArrayLike | None = None

        lock_base: bool = False
        lock_legs: bool = False
        lock_l_arm: bool = False
        lock_r_arm: bool = False
        lock_head: bool = False

        idxs_legs: list[int] | None = field(default_factory=lambda: get_indices("leg"))
        idxs_l_arm: list[int] | None = field(
            default_factory=lambda: get_indices("left_arm")
        )
        idxs_r_arm: list[int] | None = field(
            default_factory=lambda: get_indices("right_arm")
        )
        head_idxs: list[int] | None = field(default_factory=lambda: get_indices("head"))

        link_name_l_hand: str = "left_gripper_tcp_link"
        link_name_r_hand: str = "right_gripper_tcp_link"
        link_name_head: str = "head_end_effector_mount_link"

        # 可选 null-space 偏置：{joint_name: target_value}，在不影响 TCP 目标的前提下
        # 把指定关节拉向目标值（如回手时约束 joint2/3/4 接近初始构型）。None=不启用。
        null_space_targets: dict[str, float] | None = None
        null_space_weight: float = 1.2
        pose_cost_scale: float = 1.0
        joint_lower_bounds: dict[str, float] | None = None
        joint_upper_bounds: dict[str, float] | None = None
else:

    @jdc.pytree_dataclass
    class PlanningRequest:
        """
        Defines the planning problem inputs.
        """

        # Initial State
        start_base_pos: ArrayLike  # (3,)
        start_base_wxyz: ArrayLike  # (4,)
        start_q: ArrayLike  # (n_joints,)

        # Targets (in World Frame for Base, in Base Frame for others)
        # If a target is None, it is not considered.
        target_base_pos: ArrayLike | None = None  # (3,)
        target_base_wxyz: ArrayLike | None = None  # (4,)

        # Targets relative to the TARGET BASE POSE
        target_l_arm_pose_in_base: ArrayLike | None = None  # (7,) wxyz_xyz
        target_r_arm_pose_in_base: ArrayLike | None = None  # (7,) wxyz_xyz
        target_head_pose_in_base: ArrayLike | None = None  # (7,) wxyz_xyz

        # Locking/Masking Flags
        # True = Locked (Fixed to start val), False = Free to optimize
        lock_base: bool = False
        lock_legs: bool = False  # Assumes legs/torso affect head
        lock_l_arm: bool = False
        lock_r_arm: bool = False
        lock_head: bool = False

        # Joint Group Indices (Mapping group name to joint indices)
        # Required to know which joints belong to which group
        idxs_legs: list[int] | None = field(default_factory=lambda: get_indices("leg"))
        idxs_l_arm: list[int] | None = field(
            default_factory=lambda: get_indices("left_arm")
        )
        idxs_r_arm: list[int] | None = field(
            default_factory=lambda: get_indices("right_arm")
        )
        head_idxs: list[int] | None = field(default_factory=lambda: get_indices("head"))

        # Link Names for End Effectors
        link_name_l_hand: str = "left_gripper_tcp_link"
        link_name_r_hand: str = "right_gripper_tcp_link"
        link_name_head: str = "head_end_effector_mount_link"

        # 可选 null-space 偏置：{joint_name: target_value}，在不影响 TCP 目标的前提下
        # 把指定关节拉向目标值（如回手时约束 joint2/3/4 接近初始构型）。None=不启用。
        null_space_targets: dict[str, float] | None = None
        null_space_weight: float = 1.2
        pose_cost_scale: float = 1.0
        joint_lower_bounds: dict[str, float] | None = None
        joint_upper_bounds: dict[str, float] | None = None


class PyrokiPlanner:
    def __init__(
        self,
        planning_robot: pk.Robot,
        robot_coll: "SelfCollisionSpheres",
        world_coll: list[pk.collision.CollGeom] | None,
        world_robot_coll: "RobotCollision | None" = None,
        dt: float = 0.1,
        verbo: bool = False,
        ik_backend: str = "pyroki",
    ):

        if ik_backend not in {"pyroki", "scipy_single"}:
            raise ValueError(f"Unknown IK backend: {ik_backend}")
        self.ik_backend = ik_backend
        self._single_seed_ik = None
        self.last_ik_diagnostics = None
        self.robot = planning_robot
        self.robot_coll = robot_coll
        self.world_robot_coll = world_robot_coll or robot_coll
        self.world_coll = world_coll
        self.dt = dt
        self.link_names = list(planning_robot.links.names)
        self.verbo = verbo
        self._configure_joint_order()

    def _configure_joint_order(self) -> None:
        """Keep the public 23-DoF vector stable across legacy/official URDFs."""
        internal_names = tuple(self.robot.joints.actuated_names)
        if len(internal_names) != len(init_joint_names):
            raise ValueError(
                "Galbot planner expects 23 actuated joints, got "
                f"{len(internal_names)}: {internal_names}"
            )

        official_grippers = {"right_gripper_joint", "left_gripper_joint"}
        legacy_grippers = {
            "right_gripper_r_knuckle_joint",
            "left_gripper_r_knuckle_joint",
        }
        if official_grippers.issubset(internal_names):
            external_names = tuple(
                "right_gripper_joint"
                if name == "right_gripper_r_knuckle_joint"
                else "left_gripper_joint"
                if name == "left_gripper_r_knuckle_joint"
                else name
                for name in init_joint_names
            )
        elif legacy_grippers.issubset(internal_names):
            external_names = tuple(init_joint_names)
        else:
            raise ValueError(
                "Unsupported Galbot gripper joints in planning URDF: "
                f"{internal_names}"
            )
        if set(external_names) != set(internal_names):
            missing = sorted(set(external_names) - set(internal_names))
            extra = sorted(set(internal_names) - set(external_names))
            raise ValueError(
                "Planning URDF actuated joints do not match the public Galbot "
                f"joint vector; missing={missing}, extra={extra}"
            )

        self.external_joint_names = external_names
        self.internal_joint_names = internal_names
        self._internal_from_external = onp.asarray(
            [external_names.index(name) for name in internal_names], dtype=onp.int64
        )
        self._external_from_internal = onp.asarray(
            [internal_names.index(name) for name in external_names], dtype=onp.int64
        )

    def _to_internal_joint_order(self, values: ArrayLike) -> jnp.ndarray:
        array = jnp.asarray(values)
        if array.shape[-1] != len(self.external_joint_names):
            raise ValueError(
                "Expected Galbot joint vector with last dimension "
                f"{len(self.external_joint_names)}, got {array.shape}"
            )
        return array[..., self._internal_from_external]

    def _to_external_joint_order(self, values: ArrayLike) -> onp.ndarray:
        array = onp.asarray(values)
        if array.shape[-1] != len(self.internal_joint_names):
            raise ValueError(
                "Expected internal Galbot joint vector with last dimension "
                f"{len(self.internal_joint_names)}, got {array.shape}"
            )
        return onp.asarray(array[..., self._external_from_internal], dtype=float)

    def _compute_link_pose_in_base(
        self,
        link_name: str,
        qpos: ArrayLike,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        # 在机器人基座坐标系中计算指定连杆的位姿。
        robot = self.robot
        if not hasattr(robot, "forward_kinematics"):
            raise RuntimeError("Planning robot does not expose forward_kinematics.")

        link_names = list(robot.links.names)
        if link_name not in link_names:
            raise ValueError(f"Link {link_name} not found in planning robot.")
        link_idx = link_names.index(link_name)

        fk = robot.forward_kinematics(self._to_internal_joint_order(qpos))
        fk = jnp.asarray(fk)
        if fk.ndim != 2 or fk.shape[1] != 7:
            raise ValueError(f"Unexpected FK output shape: {fk.shape}")
        pose = fk[link_idx]
        wxyz = jnp.asarray(pose[:4], dtype=float)
        pos = jnp.asarray(pose[4:], dtype=float)
        return wxyz, pos

    def _apply_solution_mask(
        self,
        solution: jnp.ndarray,
        start_q: ArrayLike,
        joint_mask: jnp.ndarray,
    ) -> onp.ndarray:
        # 用掩码将未启用的关节值回填为 start_q。
        start_q_arr = jnp.asarray(start_q)
        solution_arr = jnp.asarray(solution)
        mask = jnp.asarray(joint_mask).astype(bool)
        return onp.asarray(jnp.where(mask, solution_arr, start_q_arr), dtype=float)

    def plan(self, req: PlanningRequest):
        # 规划基础位姿（当前未实现完整流程）。

        if req.target_base_pos is not None and req.target_base_wxyz is not None:
            T_world_base_target = jaxlie.SE3(
                jnp.concatenate(
                    [jnp.array(req.target_base_wxyz), jnp.array(req.target_base_pos)]
                )
            )
        else:
            # If no base target is specified, assume it stays at the start or
            # is determined by the optimizer.
            T_world_base_target = jaxlie.SE3(
                jnp.concatenate(
                    [jnp.array(req.start_base_wxyz), jnp.array(req.start_base_pos)]
                )
            )

    def _plan_single_seed(self, req: PlanningRequest) -> onp.ndarray:
        from long_horizon_vla.common.momanip_galbot_assets import (
            get_momanip_galbot_asset_profile,
        )
        from .ik_scipy_single import SingleSeedIK

        started = time.monotonic()
        self.last_ik_diagnostics = None
        try:
            if self._single_seed_ik is None:
                self._single_seed_ik = SingleSeedIK(
                    self.external_joint_names,
                    get_momanip_galbot_asset_profile().urdf_path,
                )
            answer, detail = self._single_seed_ik.solve(req)
            self.last_ik_diagnostics = detail
            return answer
        except (ValueError, FloatingPointError, onp.linalg.LinAlgError) as exc:
            self.last_ik_diagnostics = {"error": str(exc), "used_original": False}
            raise RuntimeError(f"Sequential IK SciPy solve failed: {exc}") from exc
        finally:
            sink = IK_TIMING_SINK.get()
            if sink is not None:
                detail = self.last_ik_diagnostics or {}
                sink({
                    **detail,
                    "path": "scipy_single",
                    "phase": IK_TIMING_PHASE.get(),
                    "solver_s": detail.get("elapsed_s", 0.0),
                    "call_wall_s": time.monotonic() - started,
                    "status": "exception" if "error" in detail else "ok",
                    "bounds_active": bool(req.joint_lower_bounds or req.joint_upper_bounds),
                })

    def plan_sta_base(self, req: PlanningRequest, use_man=False) -> onp.ndarray:
        if self.ik_backend == "scipy_single":
            return self._plan_single_seed(req)
        # 在固定底盘时做 IK 并按掩码回填未启用关节。
        start_q = self._to_internal_joint_order(req.start_q)
        self.idx_map = self._to_internal_joint_order(build_joint_mask(req))
        target_link_name, target = select_target_link_and_target(req)
        target_link_idx = jnp.array(self.robot.links.names.index(target_link_name))
        target = jnp.asarray(target)
        null_space_q, null_space_w = build_null_space_arrays(
            getattr(req, "null_space_targets", None),
            weight=float(getattr(req, "null_space_weight", 1.2)),
            joint_names=self.external_joint_names,
        )
        joint_bounds = build_joint_bound_arrays(
            getattr(req, "joint_lower_bounds", None),
            getattr(req, "joint_upper_bounds", None),
            joint_names=self.external_joint_names,
        )
        null_space_q = self._to_internal_joint_order(null_space_q)
        null_space_w = self._to_internal_joint_order(null_space_w)
        joint_bounds = tuple(
            self._to_internal_joint_order(value) for value in joint_bounds
        )
        solution = _recorded_ik_solve(
            "self_collision",
            _solve_ik_with_self_collision_jax,
            self.robot,
            self.robot_coll,
            self.world_coll,
            bounds_active=bool(req.joint_lower_bounds or req.joint_upper_bounds),
            target_link_idx=target_link_idx,
            target_position=target[4:],
            target_wxyz=target[:4],
            init_q=start_q,
            joint_mask=self.idx_map,
            add_manipulation=use_man,
            pose_cost_scale=float(req.pose_cost_scale),
            null_space_q=null_space_q,
            null_space_w=null_space_w,
            joint_lower_bounds=joint_bounds[0],
            joint_upper_bounds=joint_bounds[1],
            joint_lower_mask=joint_bounds[2],
            joint_upper_mask=joint_bounds[3],
        )

        pos_err = _compute_pose_error(
            robot=self.robot,
            joint_cfg=solution,
            target_link_index=jnp.array(self.robot.links.names.index(target_link_name)),
            target_wxyz=jnp.array(target[:4]),
            target_position=jnp.array(target[4:]),
        )
        if self.verbo:
            print(pos_err, "pos_err")
        internal_result = self._apply_solution_mask(solution, start_q, self.idx_map)
        return self._to_external_joint_order(internal_result)

    def _sta_base_collision_arguments(self, req: PlanningRequest, use_man: bool):
        """Share exact shapes, joint order and constraints for compile and solve."""
        start_q = self._to_internal_joint_order(req.start_q)
        joint_mask = self._to_internal_joint_order(build_joint_mask(req))
        target_link_name, target = select_target_link_and_target(req)
        target = jnp.asarray(target)
        target_link_idx = jnp.array(self.robot.links.names.index(target_link_name))
        null_space_q, null_space_w = build_null_space_arrays(
            getattr(req, "null_space_targets", None),
            weight=float(getattr(req, "null_space_weight", 1.2)),
            joint_names=self.external_joint_names,
        )
        joint_bounds = build_joint_bound_arrays(
            getattr(req, "joint_lower_bounds", None),
            getattr(req, "joint_upper_bounds", None),
            joint_names=self.external_joint_names,
        )
        null_space_q = self._to_internal_joint_order(null_space_q)
        null_space_w = self._to_internal_joint_order(null_space_w)
        joint_bounds = tuple(
            self._to_internal_joint_order(value) for value in joint_bounds
        )
        args = (self.robot, self.robot_coll, self.world_robot_coll, self.world_coll)
        kwargs = dict(
            base_position=req.start_base_pos,
            base_wxyz=req.start_base_wxyz,
            target_link_idx=target_link_idx,
            target_position=target[4:],
            target_wxyz=target[:4],
            init_q=start_q,
            joint_mask=joint_mask,
            add_manipulation=use_man,
            pose_cost_scale=float(req.pose_cost_scale),
            null_space_q=null_space_q,
            null_space_w=null_space_w,
            joint_lower_bounds=joint_bounds[0],
            joint_upper_bounds=joint_bounds[1],
            joint_lower_mask=joint_bounds[2],
            joint_upper_mask=joint_bounds[3],
        )
        return args, kwargs

    def prepare_sta_base_collision(
        self, req: PlanningRequest, use_man: bool = False
    ) -> None:
        """Compile the current collision IK shape without solving or moving joints.

        Call before an online search deadline. Compilation remains part of
        end-to-end elapsed time; all subsequent requests use the normal solver.
        """
        if self.ik_backend == "scipy_single":
            return
        args, kwargs = self._sta_base_collision_arguments(req, use_man)
        _solve_ik_with_world_collision_jax.lower(*args, **kwargs).compile()

    def plan_sta_base_collision(
        self,
        req: PlanningRequest,
        use_man: bool = False,
    ) -> onp.ndarray:
        if self.ik_backend == "scipy_single":
            return self._plan_single_seed(req)
        args, kwargs = self._sta_base_collision_arguments(req, use_man)
        self.idx_map = kwargs["joint_mask"]
        solution = _recorded_ik_solve(
            "world_collision", _solve_ik_with_world_collision_jax, *args,
            bounds_active=bool(req.joint_lower_bounds or req.joint_upper_bounds),
            **kwargs,
        )
        pos_err = _compute_pose_error(
            robot=self.robot,
            joint_cfg=solution,
            target_link_index=kwargs["target_link_idx"],
            target_wxyz=kwargs["target_wxyz"],
            target_position=kwargs["target_position"],
        )
        if self.verbo:
            print(pos_err, "pos_err")
        internal_result = self._apply_solution_mask(
            solution, kwargs["init_q"], self.idx_map
        )
        return self._to_external_joint_order(internal_result)

    def move_selected_arm_tcp(
        self,
        req: PlanningRequest,
        init_q: onp.ndarray,
        delta_z: float,
        target_link_name: str,
        move_axis: str = "z",
    ) -> onp.ndarray:
        # 沿末端指定轴移动并进行单臂 IK 求解。
        if target_link_name == req.link_name_l_hand:
            arm = "left"
        elif target_link_name == req.link_name_r_hand:
            arm = "right"
        else:
            raise ValueError("Selected target is not an arm.")

        target_wxyz, target_pos = self._compute_link_pose_in_base(
            target_link_name, init_q
        )
        rot_mat = jaxlie.SO3(jnp.asarray(target_wxyz)).as_matrix()
        axis_map = {"x": 0, "y": 1, "z": 2}
        axis_idx = axis_map.get(move_axis.lower())
        if axis_idx is None:
            raise ValueError(f"Invalid move_axis: {move_axis}")
        axis_vec = rot_mat[:, axis_idx]
        moved_pos = jnp.asarray(target_pos) + axis_vec * delta_z
        target_link_idx = jnp.array(self.robot.links.names.index(target_link_name))
        internal_init_q = self._to_internal_joint_order(init_q)
        joint_mask = self._to_internal_joint_order(build_arm_only_mask(req, arm))
        solution = _recorded_ik_solve(
            "single_arm_self_collision",
            _solve_ik_with_self_collision_jax,
            self.robot,
            self.robot_coll,
            self.world_coll,
            bounds_active=False,
            target_link_idx=target_link_idx,
            target_position=moved_pos,
            target_wxyz=target_wxyz,
            init_q=internal_init_q,
            joint_mask=joint_mask,
        )
        pos_err = _compute_pose_error(
            robot=self.robot,
            joint_cfg=solution,
            target_link_index=jnp.array(self.robot.links.names.index(target_link_name)),
            target_wxyz=target_wxyz,
            target_position=moved_pos,
        )
        if self.verbo:
            print(pos_err, "pos_err_axis")
        internal_start_q = self._to_internal_joint_order(req.start_q)
        internal_result = self._apply_solution_mask(
            solution, internal_start_q, joint_mask
        )
        return self._to_external_joint_order(internal_result)


# *********************IK*****************
@jax.jit
def _solve_ik_with_self_collision_jax(
    robot: pk.Robot,
    coll: RobotCollision,
    world_coll_list: Sequence[pk.collision.CollGeom],
    target_link_idx: jnp.ndarray,
    target_position: onp.ndarray,
    target_wxyz: onp.ndarray,
    init_q: onp.ndarray,
    joint_mask: jnp.ndarray,
    add_manipulation: bool = False,
    pose_cost_scale: float = 1.0,
    null_space_q: jnp.ndarray | None = None,
    null_space_w: jnp.ndarray | None = None,
    joint_lower_bounds: jnp.ndarray | None = None,
    joint_upper_bounds: jnp.ndarray | None = None,
    joint_lower_mask: jnp.ndarray | None = None,
    joint_upper_mask: jnp.ndarray | None = None,
) -> jax.Array:
    """Solve the basic IK problem with collision avoidance."""

    T_world_target = jaxlie.SE3(
        jnp.concatenate([jnp.array(target_wxyz), jnp.array(target_position)], axis=-1)
    )

    joint_var = robot.joint_var_cls(0)
    vars = [joint_var]

    if null_space_q is None:
        null_space_q = jnp.zeros_like(init_q)
    if null_space_w is None:
        null_space_w = jnp.zeros_like(init_q)
    if joint_lower_bounds is None:
        joint_lower_bounds = jnp.zeros_like(init_q)
    if joint_upper_bounds is None:
        joint_upper_bounds = jnp.zeros_like(init_q)
    if joint_lower_mask is None:
        joint_lower_mask = jnp.zeros_like(init_q)
    if joint_upper_mask is None:
        joint_upper_mask = jnp.zeros_like(init_q)

    w_vec = jnp.ones_like(init_q) * 0.01
    w_vec += (1.0 - joint_mask) * 1000.0
    # jax.debug.print("x = {}", w_vec)
    costs = [
        pk.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            target_pose=T_world_target,
            target_link_index=target_link_idx,
            pos_weight=50.0 * pose_cost_scale,
            ori_weight=10.0 * pose_cost_scale,
            # pos_weight=50.0,
            # ori_weight=20.0,
            joint_mask=joint_mask,
        ),
        pk.costs.limit_cost(
            robot,
            joint_var,
            weight=100.0,
        ),
        # pk.costs.pose_cost(
        #     robot,
        #     joint_var,
        #     target_pose=T_world_target,
        #     target_link_index=target_link_idx,
        #     pos_weight=5.0,
        #     ori_weight=1.0,
        # ),
        pk.costs.rest_cost(
            joint_var,
            rest_pose=jnp.array(init_q),
            # weight=0.01,
            weight=w_vec,
        ),
        # null-space 偏置：把指定关节拉向目标值（null_space_w=0 时无作用）。
        pk.costs.rest_cost(
            joint_var,
            null_space_q,
            null_space_w,
        ),
        pk.costs.self_collision_cost(
            robot,
            robot_coll=coll,
            joint_var=joint_var,
            margin=0.03,
            weight=0.4,
        ),
        optional_joint_bounds_constraint(
            joint_var,
            joint_lower_bounds,
            joint_upper_bounds,
            joint_lower_mask,
            joint_upper_mask,
        ),
    ]
    link_names = list(robot.links.names)
    right_link_idx = (
        link_names.index("right_gripper_tcp_link")
        if "right_gripper_tcp_link" in link_names
        else -1
    )
    left_link_idx = (
        link_names.index("left_gripper_tcp_link")
        if "left_gripper_tcp_link" in link_names
        else -1
    )
    actuated_names = tuple(robot.joints.actuated_names)
    right_joint_indices = jnp.asarray(
        [i for i, name in enumerate(actuated_names) if "right_arm" in name],
        dtype=jnp.int32,
    )
    left_joint_indices = jnp.asarray(
        [i for i, name in enumerate(actuated_names) if "left_arm" in name],
        dtype=jnp.int32,
    )
    target_is_right = jnp.equal(target_link_idx, right_link_idx)
    target_is_left = jnp.equal(target_link_idx, left_link_idx)
    joint_indices = jax.lax.cond(
        target_is_left,
        lambda _: left_joint_indices,
        lambda _: right_joint_indices,
        operand=None,
    )
    enable_manip = jax.lax.cond(
        add_manipulation, lambda _: 1.0, lambda _: 0.0, operand=None
    )
    manip_weight = enable_manip * (target_is_right | target_is_left).astype(jnp.float32)
    manip_cost = manipulability_cost_subset(
        robot,
        joint_var,
        target_link_indices=target_link_idx,
        joint_indices=joint_indices,
        weight=manip_weight,
    )
    costs.append(manip_cost)
    sol = (
        jaxls.LeastSquaresProblem(costs, vars)
        .analyze()
        .solve(
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
            initial_vals=jaxls.VarValues.make(
                [joint_var.with_value(jnp.array(init_q))]
            ),
        )
    )
    return sol[joint_var]


@jax.jit
def _solve_ik_with_world_collision_jax(
    robot: pk.Robot,
    coll: "SelfCollisionSpheres",
    world_coll_model: "RobotCollision | SelfCollisionSpheres",
    world_coll_list: list[pk.collision.CollGeom],
    *,
    base_position: jnp.ndarray,
    base_wxyz: jnp.ndarray,
    target_link_idx: jnp.ndarray,
    target_position: onp.ndarray,
    target_wxyz: onp.ndarray,
    init_q: onp.ndarray,
    joint_mask,
    add_manipulation: bool = False,
    pose_cost_scale: float = 1.0,
    null_space_q: jnp.ndarray | None = None,
    null_space_w: jnp.ndarray | None = None,
    joint_lower_bounds: jnp.ndarray | None = None,
    joint_upper_bounds: jnp.ndarray | None = None,
    joint_lower_mask: jnp.ndarray | None = None,
    joint_upper_mask: jnp.ndarray | None = None,
) -> jax.Array:
    """Solve IK with self-collision and optional world-collision avoidance."""
    T_world_target = jaxlie.SE3(
        jnp.concatenate([jnp.array(target_wxyz), jnp.array(target_position)], axis=-1)
    )

    joint_var = robot.joint_var_cls(0)
    vars = [joint_var]

    if null_space_q is None:
        null_space_q = jnp.zeros_like(init_q)
    if null_space_w is None:
        null_space_w = jnp.zeros_like(init_q)
    if joint_lower_bounds is None:
        joint_lower_bounds = jnp.zeros_like(init_q)
    if joint_upper_bounds is None:
        joint_upper_bounds = jnp.zeros_like(init_q)
    if joint_lower_mask is None:
        joint_lower_mask = jnp.zeros_like(init_q)
    if joint_upper_mask is None:
        joint_upper_mask = jnp.zeros_like(init_q)

    w_vec = jnp.ones_like(init_q) * 0.01
    w_vec += (1.0 - joint_mask) * 1000.0

    costs = [
        pk.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            target_pose=T_world_target,
            target_link_index=target_link_idx,
            pos_weight=50.0 * pose_cost_scale,
            ori_weight=10.0 * pose_cost_scale,
            joint_mask=joint_mask,
        ),
        pk.costs.limit_cost(
            robot,
            joint_var,
            weight=100.0,
        ),
        pk.costs.rest_cost(
            joint_var,
            rest_pose=jnp.array(init_q),
            weight=w_vec,
        ),
        pk.costs.rest_cost(
            joint_var,
            null_space_q,
            null_space_w,
        ),
        pk.costs.self_collision_cost(
            robot,
            robot_coll=coll,
            joint_var=joint_var,
            margin=0.03,
            weight=0.4,
        ),
        optional_joint_bounds_constraint(
            joint_var,
            joint_lower_bounds,
            joint_upper_bounds,
            joint_lower_mask,
            joint_upper_mask,
        ),
    ]

    @jaxls.Cost.factory(
        kind="constraint_leq_zero", name="SphereWorldCollisionConstraint"
    )
    def sphere_world_collision_con(vals, joint_var):
        q = vals[joint_var]
        T_world_base = jaxlie.SE3.from_rotation_and_translation(
            jaxlie.SO3(base_wxyz),
            base_position,
        )

        dists = world_coll_model.compute_world_collision_distance(
            robot, q, base_pose=T_world_base, world_coll=world_coll_list
        )

        # Runtime NaN Check using jax.debug.print
        # This will only print to stdout if NaN is detected during solve
        nan_count = jnp.sum(jnp.isnan(dists))
        jax.debug.callback(
            lambda c: (
                print(
                    f"⚠️ [Solver Warning] {c} NaN distances detected in collision check!"
                )
                if c > 0
                else None
            ),
            nan_count,
        )

        margin = 0.01
        return margin - dists  # 约束: 距离 > 0.01

    if world_coll_list:
        costs.append(sphere_world_collision_con(joint_var))

    link_names = list(robot.links.names)
    right_link_idx = (
        link_names.index("right_gripper_tcp_link")
        if "right_gripper_tcp_link" in link_names
        else -1
    )
    left_link_idx = (
        link_names.index("left_gripper_tcp_link")
        if "left_gripper_tcp_link" in link_names
        else -1
    )
    actuated_names = tuple(robot.joints.actuated_names)
    right_joint_indices = jnp.asarray(
        [i for i, name in enumerate(actuated_names) if "right_arm" in name],
        dtype=jnp.int32,
    )
    left_joint_indices = jnp.asarray(
        [i for i, name in enumerate(actuated_names) if "left_arm" in name],
        dtype=jnp.int32,
    )
    target_is_right = jnp.equal(target_link_idx, right_link_idx)
    target_is_left = jnp.equal(target_link_idx, left_link_idx)
    joint_indices = jax.lax.cond(
        target_is_left,
        lambda _: left_joint_indices,
        lambda _: right_joint_indices,
        operand=None,
    )
    enable_manip = jax.lax.cond(
        add_manipulation, lambda _: 1.0, lambda _: 0.0, operand=None
    )
    manip_weight = enable_manip * (target_is_right | target_is_left).astype(
        jnp.float32
    )
    costs.append(
        manipulability_cost_subset(
            robot,
            joint_var,
            target_link_indices=target_link_idx,
            joint_indices=joint_indices,
            weight=manip_weight,
        )
    )

    sol = (
        jaxls.LeastSquaresProblem(costs, vars)
        .analyze()
        .solve(
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
            initial_vals=jaxls.VarValues.make(
                [joint_var.with_value(jnp.array(init_q))]
            ),
        )
    )
    return sol[joint_var]


__all__ = ["PlanningRequest", "PyrokiPlanner", "manipulability_cost_subset"]
