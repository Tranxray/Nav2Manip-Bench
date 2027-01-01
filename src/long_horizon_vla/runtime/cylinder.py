"""The VLN prefix as a sliding chassis cylinder.

While a command stream only drives the chassis, the robot's own collision
geometry is off and the robot is a vertical cylinder on the navigation map
the VLN planner used: the scene freemap plus the episode's platforms, at the
planner's clearance radius. A chassis target the cylinder cannot occupy is
replaced by the slide along the obstacle (the displacement component into it
removed), or by holding still. The first command that moves anything else
switches back to the exact robot geometry for the rest of the episode.

One implementation for certificates, replays and the closed-loop evaluator.
It never imports ``long_horizon_vla.benchmark``.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable

import numpy as np

# The VLN planner's clearance radius: max(vln_hard_clearance_m,
# vln_route_footprint_radius_m) + vln_traversability_obstacle_clearance_m
# (MomanipVLNPickV0TaskConfig defaults 0.30, 0.30, 0.0), checked by
# ``_vln_circle_pose_projection_valid`` against ``clearance_at`` and used as
# the Astra A* inflation radius. Platform padding (platform_nav_obstacle_padding)
# is 0.0. The Galbot rectangle envelope (0.36 front, 0.28 back) is not used.
PLANNER_RADIUS_M = 0.30


@dataclass(frozen=True)
class CylinderRules:
    """Chassis motion thresholds used by the evaluation protocol."""

    radius_m: float = PLANNER_RADIUS_M
    # (3) Height: the navigation map's whole collision band, so the cylinder
    # meets whatever the planner's map holds; an N2 low obstacle is a
    # platform on that map and blocks the chassis whatever its height.
    z_min_m: float = 0.05
    z_max_m: float = 1.65
    grid_resolution_m: float = 0.05
    # (1) A command moves a non-chassis part when a joint target leaves the
    # pose held at the prefix start by more than this, or a gripper width
    # target by more than this. The switch to exact geometry is one-way.
    joint_motion_threshold_rad: float = 0.02
    gripper_motion_threshold_m: float = 0.005
    # (2) At the switch the exact robot geometry may not penetrate anything
    # but the floor and the target deeper than this (production fails the
    # episode in the same case: unsafe_pick_materialization_pose).
    switch_overlap_tolerance_m: float = 0.0
    # The cylinder cannot jump: its speed stays under this (1.5 x
    # vln_astra_max_speed) when it catches up with a target it fell behind,
    # and it reaches exact geometry within this of the commanded pose.
    max_speed_m_s: float = 0.75
    control_dt_s: float = 0.025
    # None: not checked (a closed-loop policy, see ``closed_loop_rules``).
    handoff_lag_tolerance_m: float | None = 0.05
    # (4) Movable objects are not on the map and nothing is pushed (robot
    # contacts are off). A cylinder that overlaps one has gone through it:
    # a violation.
    movable_overlap_is_violation: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def closed_loop_rules(rules: CylinderRules, control_dt_s: float) -> CylinderRules:
    """The rules for a policy's commands: one command spans the policy's period, and a lag
    behind the commanded pose is not checked; a policy steps from the measured pose and
    never follows a planned stream, which is what the lag tolerance guards."""
    return replace(rules, control_dt_s=float(control_dt_s), handoff_lag_tolerance_m=None)


def planner_radius(task_config: dict[str, Any] | None = None, defaults: Any = None) -> float:
    """The planner's radius from task config overrides over the config class defaults."""
    config = dict(task_config or {})

    def value(key: str, default: float) -> float:
        if key in config and config[key] is not None:
            return float(config[key])
        return float(getattr(defaults, key, default)) if defaults is not None else default

    return max(value("vln_hard_clearance_m", 0.30), value("vln_route_footprint_radius_m", 0.30)) + max(
        value("vln_traversability_obstacle_clearance_m", 0.0), 0.0)


def _body_names(model) -> list[str]:
    import mujoco

    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]


def body_owners(model) -> list[str]:
    """Each body's nearest named ancestor (the prim path the simulator gave it)."""
    names, parent = _body_names(model), model.body_parentid
    owners = []
    for body in range(model.nbody):
        b = body
        while b > 0 and not names[b]:
            b = int(parent[b])
        owners.append(names[b])
    return owners


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + "/")


def _geom_corners(model, data, geoms: Iterable[int]) -> np.ndarray:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    corners = []
    for g in geoms:
        center, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        local = center + signs * half
        corners.append(local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    return np.concatenate(corners) if corners else np.zeros((0, 3))


def _collision_geoms(model, owners: list[str], prim: str) -> list[int]:
    return [g for g in range(model.ngeom) if _under(owners[int(model.geom_bodyid[g])], prim)
            and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))]


def prim_obb(model, data, owners: list[str], prim: str, rules: CylinderRules):
    """Planar OBB (center, axes, half) of a prim's collision geometry in its body's yaw frame,
    or None when it has no collision geometry inside the map's height band."""
    corners = _geom_corners(model, data, _collision_geoms(model, owners, prim))
    if not len(corners):
        return None
    if corners[:, 2].max() < rules.z_min_m or corners[:, 2].min() > rules.z_max_m:
        return None
    names = _body_names(model)
    body = names.index(prim) if prim in names else int(model.geom_bodyid[_collision_geoms(model, owners, prim)[0]])
    xmat = data.xmat[body].reshape(3, 3)
    yaw = math.atan2(xmat[1, 0], xmat[0, 0])
    axes = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    local = corners[:, :2] @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    return axes @ ((low + high) / 2.0), axes, np.maximum((high - low) / 2.0, 1e-3)


def prim_aabb(model, data, owners: list[str], prim: str):
    corners = _geom_corners(model, data, [g for g in range(model.ngeom) if _under(owners[int(model.geom_bodyid[g])], prim)])
    return (corners.min(axis=0), corners.max(axis=0)) if len(corners) else None


def robot_overlaps(model, data, owners: list[str], robot_prim: str, *, ignore_prims: Iterable[str],
                   tolerance_m: float) -> list[dict[str, Any]]:
    """Exact robot geometry penetrating anything but the floor and ``ignore_prims`` (after forward)."""
    ignore = [p for p in ignore_prims if p]
    found: dict[str, float] = {}
    for k in range(int(data.ncon)):
        contact = data.contact[k]
        o1, o2 = (owners[int(model.geom_bodyid[g])] for g in (contact.geom1, contact.geom2))
        r1, r2 = _under(o1, robot_prim), _under(o2, robot_prim)
        if r1 == r2:
            continue
        robot, other = (o1, o2) if r1 else (o2, o1)
        if other.startswith("/World/ground_plane") or any(_under(other, p) for p in ignore):
            continue
        depth = -float(contact.dist)
        if depth > tolerance_m:
            key = f"{robot}|{other}"
            found[key] = max(found.get(key, 0.0), depth)
    return [{"pair": k, "penetration_m": v} for k, v in sorted(found.items())]


# --- the cylinder on the map ----------------------------------------------

@dataclass
class CylinderMap:
    """``clearance(xy)``: distance from xy to the nearest map obstacle (negative inside)."""

    clearance: Callable[[np.ndarray], float]
    radius_m: float
    step_m: float = 0.05
    movables: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    z_band: tuple[float, float] = (0.05, 1.65)

    def admits(self, xy: np.ndarray, current: np.ndarray) -> bool:
        """Clear of the map, or no deeper in than the current pose (a start already inside may leave)."""
        c = float(self.clearance(xy))
        return c + 1e-5 >= self.radius_m or c >= float(self.clearance(current)) - 1e-6

    def normal(self, xy: np.ndarray) -> np.ndarray | None:
        h = self.step_m
        grad = np.array([self.clearance(xy + [h, 0.0]) - self.clearance(xy - [h, 0.0]),
                         self.clearance(xy + [0.0, h]) - self.clearance(xy - [0.0, h])], dtype=float)
        norm = float(np.linalg.norm(grad))
        return grad / norm if norm > 1e-9 else None

    def move(self, current: np.ndarray, target: np.ndarray,
             max_step_m: float = math.inf) -> tuple[np.ndarray, str]:
        """Where the cylinder goes when commanded from ``current`` to ``target``: free, slid or held."""
        current, target = np.asarray(current, float)[:2], np.asarray(target, float)[:2]
        delta = target - current
        length = float(np.linalg.norm(delta))
        if length > max_step_m:
            delta, target = delta * max_step_m / length, current + delta * max_step_m / length
        if self.admits(target, current):
            return target, "free"
        for probe in (target, current):
            normal = self.normal(probe)
            if normal is None:
                continue
            into = float(np.dot(delta, normal))
            slid = current + (delta - min(into, 0.0) * normal)
            if float(np.linalg.norm(slid - current)) > 1e-9 and self.admits(slid, current):
                return slid, "slid"
        return current, "held"

    def movable_overlaps(self, xy: np.ndarray) -> list[str]:
        hits = []
        for prim, (low, high) in self.movables.items():
            if high[2] < self.z_band[0] or low[2] > self.z_band[1]:
                continue
            nearest = np.clip(np.asarray(xy, float)[:2], low[:2], high[:2])
            if float(np.linalg.norm(nearest - np.asarray(xy, float)[:2])) < self.radius_m:
                hits.append(prim)
        return hits


# --- a command stream -----------------------------------------------------

CHASSIS_JOINTS = ("base_x_joint", "base_y_joint", "base_yaw_joint")


def chassis_xy(model, data) -> np.ndarray:
    import mujoco

    adr = {}
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for key in CHASSIS_JOINTS[:2]:
            if name == key or name.endswith("/" + key):
                adr[key] = int(model.jnt_qposadr[j])
    if len(adr) != 2:
        raise RuntimeError(f"chassis joints not found: {sorted(adr)}")
    return np.array([data.qpos[adr["base_x_joint"]], data.qpos[adr["base_y_joint"]]], dtype=float)


CHASSIS_BODY = "omni_chassis_base_link"  # MujocoGalbotRobot.CHASSIS_BODY_NAME


def _chassis_state(command) -> Any | None:
    for state in (command.command or {}).get("rigid_body_states", []) or []:
        if str(getattr(state, "name", "")) == CHASSIS_BODY:
            return state
    return None


def _targets(command) -> dict[str, float]:
    out: dict[str, float] = {}
    for state in (command.command or {}).get("joint_states", []) or []:
        names, positions = getattr(state, "names", None), getattr(state, "positions", None)
        # positions is a numpy array in recorded commands: no truth value.
        for name, value in zip([] if names is None else names, [] if positions is None else positions):
            if not any(str(name).endswith(j) for j in CHASSIS_JOINTS):
                out[str(name)] = float(value)
    return out


def _widths(command) -> dict[str, float]:
    body = command.command or {}
    widths = dict(body.get("gripper_widths") or {})
    for key in ("right_gripper_width", "left_gripper_width"):
        if body.get(key) is not None:
            widths[key.replace("_width", "")] = body[key]
    return {k: float(v) for k, v in widths.items() if v is not None}


# What makes a command kinematic (momanip_env.MomanipSceneEnv.apply_action).
KINEMATIC_FLAGS = ("kinematic_chassis_pose", "lock_non_chassis_joints", "ghost_substep_joint_lock")


def exact_command(command):
    """A prefix command once exact geometry is back: no kinematic flag may move the robot through things."""
    result = copy.copy(command)
    result.metadata = {k: v for k, v in (command.metadata or {}).items() if k not in KINEMATIC_FLAGS}
    return result


@dataclass
class Prefix:
    """The cylinder phase of one execution; ``stats()`` goes into the certificate."""

    world: CylinderMap
    rules: CylinderRules
    held_targets: dict[str, float] | None = None
    held_widths: dict[str, float] | None = None
    steps: int = 0
    slid: int = 0
    held: int = 0
    max_correction_m: float = 0.0
    max_blocked_depth_m: float = 0.0
    first_slide_step: int | None = None
    movable_overlaps: dict[str, int] = field(default_factory=dict)
    switched_at: int | None = None
    switch_overlaps: list[dict[str, Any]] = field(default_factory=list)
    lag_m: float = 0.0
    max_lag_m: float = 0.0

    def hold(self, targets: dict[str, float], widths: dict[str, float]) -> None:
        """Fix the pose rule (1) measures against, instead of the first command's
        (a policy: the initial state, since its first command is already noisy)."""
        self.held_targets, self.held_widths = dict(targets), dict(widths)

    def hold_other_parts(self, command):
        """A copy whose non-chassis targets are the held pose: motion under the threshold
        does not move the robot while its contacts are off."""
        result = copy.deepcopy(command)
        held = self.held_targets or {}
        states = []
        for state in (result.command or {}).get("joint_states", []) or []:
            names = [] if getattr(state, "names", None) is None else list(state.names)
            positions = np.array(state.positions, dtype=float, copy=True)
            for k, name in enumerate(names):
                if str(name) in held:
                    positions[k] = held[str(name)]
            if hasattr(state, "model_copy"):  # synthnova JointState (pydantic)
                state = state.model_copy(update={"positions": positions})
            else:
                state = copy.copy(state)
                state.positions = positions
            states.append(state)
        if states:
            result.command["joint_states"] = states
        body, widths = result.command or {}, self.held_widths or {}
        if body.get("gripper_widths"):
            body["gripper_widths"] = {k: widths.get(k, v) for k, v in body["gripper_widths"].items()}
        for key in ("right_gripper_width", "left_gripper_width"):
            side = key.replace("_width", "")
            if body.get(key) is not None and side in widths:
                body[key] = widths[side]
        return result

    def moves_other_parts(self, command) -> bool:
        """Rule (1): a non-chassis target leaves the pose held when the prefix began."""
        targets, widths = _targets(command), _widths(command)
        if self.held_targets is None:
            self.held_targets, self.held_widths = targets, widths
            return False
        joint = max((abs(v - self.held_targets[k]) for k, v in targets.items() if k in self.held_targets), default=0.0)
        width = max((abs(v - self.held_widths[k]) for k, v in widths.items() if k in (self.held_widths or {})),
                    default=0.0)
        return joint > self.rules.joint_motion_threshold_rad or width > self.rules.gripper_motion_threshold_m

    def apply(self, command, current_xy: np.ndarray, index: int):
        """The command with its chassis target replaced by where the cylinder can go."""
        self.steps += 1
        state = _chassis_state(command)
        if state is None:
            return command
        target = np.asarray(state.position, dtype=float)
        xy, outcome = self.world.move(current_xy, target[:2], self.rules.max_speed_m_s * self.rules.control_dt_s)
        self.lag_m = float(np.linalg.norm(xy - target[:2]))
        self.max_lag_m = max(self.max_lag_m, self.lag_m)
        if outcome != "free":
            self.slid += outcome == "slid"
            self.held += outcome == "held"
            if self.first_slide_step is None:
                self.first_slide_step = index
            self.max_correction_m = max(self.max_correction_m, float(np.linalg.norm(xy - target[:2])))
            self.max_blocked_depth_m = max(self.max_blocked_depth_m,
                                           self.rules.radius_m - float(self.world.clearance(target[:2])))
        for prim in self.world.movable_overlaps(xy):
            self.movable_overlaps[prim] = self.movable_overlaps.get(prim, 0) + 1
        if self.lag_m == 0.0:
            return command
        result = copy.deepcopy(command)
        moved = _chassis_state(result)
        position = list(np.asarray(moved.position, dtype=float))
        position[0], position[1] = float(xy[0]), float(xy[1])
        position = np.asarray(position, dtype=float)
        if hasattr(moved, "model_copy"):  # synthnova RigidBodyState (pydantic)
            updated = moved.model_copy(update={"position": position})
        else:
            updated = copy.copy(moved)
            updated.position = position
        result.command["rigid_body_states"] = [updated if s is moved else s
                                               for s in result.command["rigid_body_states"]]
        return result

    def violations(self) -> list[str]:
        out = []
        if self.switch_overlaps:
            out.append("cylinder_switch_overlap")
        if self.rules.handoff_lag_tolerance_m is not None and self.lag_m > self.rules.handoff_lag_tolerance_m:
            out.append("cylinder_handoff_lag")
        if self.rules.movable_overlap_is_violation and self.movable_overlaps:
            out.append("cylinder_movable_overlap")
        return out

    def stats(self) -> dict[str, Any]:
        return {"model": "chassis_cylinder_slide_v1", "rules": self.rules.to_json(), "steps": self.steps,
                "slid_steps": self.slid, "held_steps": self.held, "first_slide_step": self.first_slide_step,
                "max_correction_m": self.max_correction_m, "max_blocked_depth_m": self.max_blocked_depth_m,
                "movable_overlaps": dict(self.movable_overlaps), "switched_at": self.switched_at,
                "switch_overlaps": self.switch_overlaps, "final_lag_m": self.lag_m, "max_lag_m": self.max_lag_m,
                "violations": self.violations()}
