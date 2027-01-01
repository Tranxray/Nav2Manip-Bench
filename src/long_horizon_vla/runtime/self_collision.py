"""Self-clearance against compiled MuJoCo collision geometry.

Deliberately independent of contact masks, MJCF exclude lists and the coarse
IK sphere ignore list. Only rigid/adjacent assemblies, documented CAD housings and a gripper's own
mechanism are exempt. All queries use scratch data; the live state is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco
import fcl
import numpy as np

from long_horizon_vla.common.mujoco_kinematics import KinematicsWorkspace


def _query_kinematics(model, data):
    """Refresh independent query data even after static model poses change.

    MuJoCo sleeping can retain stale static transforms in reused query data.
    Disable it only during this scratch-data calculation; live data and its
    sleeping islands remain untouched. Callers must not pass live data.
    """
    sleep_flag = int(getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", 0))
    flags = int(model.opt.enableflags)
    if not flags & sleep_flag:
        mujoco.mj_kinematics(model, data)
        return
    model.opt.enableflags = flags & ~sleep_flag
    try:
        mujoco.mj_kinematics(model, data)
    finally:
        model.opt.enableflags = flags


@dataclass(frozen=True)
class SelfCollisionPolicy:
    hard_margin: float = 0.005
    preferred_margin: float = 0.05
    shoulder_housing_margin: float = 0.002
    joint_step: float = 0.02
    penalty_weight: float = 4.0

    def __post_init__(self):
        if not (0 < self.hard_margin < self.preferred_margin and self.joint_step > 0):
            raise ValueError("Invalid self-collision safety policy")

    def penalty(self, distance, hard_margin=None):
        hard_margin = self.hard_margin if hard_margin is None else hard_margin
        if not np.isfinite(distance) or distance < hard_margin:
            return float("inf")
        return (
            self.penalty_weight
            * (
                max(0.0, self.preferred_margin - distance)
                / (self.preferred_margin - hard_margin)
            )
            ** 2
        )


# Intersecting housings at compound joints in the legacy CAD collision model.
# Explicit body pairs, never a whole-arm or robot-wide exemption. In particular,
# torso/forearm, opposite arms and opposite grippers are always checked.
STRUCTURAL_HOUSING_PAIRS = frozenset(
    frozenset(pair)
    for pair in (
        ("base_link", "leg_link2"),
        ("base_link", "leg_link3"),
        ("leg_link3", "torso_base_link"),
        ("torso_base_link", "head_link2"),
        ("left_arm_link5", "left_arm_link7"),
        ("right_arm_link5", "right_arm_link7"),
    )
)
# Compound shoulder, wrist and neck joints: allow only witnesses inside the
# housing around the joint, never the entire upper-arm/torso link pair.
JOINT_HOUSING_REGIONS = {
    frozenset(("torso_base_link", "head_link2")): ("head_link2", 0.085),
    **{
        frozenset(("torso_base_link", side + "_arm_link2")): (side + "_arm_link2", 0.10)
        for side in ("left", "right")
    },
    **{
        frozenset((side + "_arm_link5", side + "_arm_link7")): (
            side + "_arm_link7",
            0.10,
        )
        for side in ("left", "right")
    },
}


class SelfCollisionError(RuntimeError):
    pass


class SelfCollisionStop(RuntimeError):
    """Abort remaining physics substeps as soon as the margin is violated."""


def convex_geom_shape(model, geom):
    """Build the compiled MuJoCo convex collision geometry for distance queries."""
    kind = int(model.geom_type[geom])
    size = model.geom_size[geom]
    if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return fcl.Sphere(float(size[0]))
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        return fcl.Box(*map(float, 2 * size))
    if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return fcl.Capsule(float(size[0]), float(2 * size[1]))
    if kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return fcl.Cylinder(float(size[0]), float(2 * size[1]))
    if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return fcl.Ellipsoid(*map(float, size))
    if kind != int(mujoco.mjtGeom.mjGEOM_MESH):
        raise SelfCollisionError("self_collision:unsupported_geometry:" + str(kind))
    from scipy.spatial import ConvexHull

    mid = int(model.geom_dataid[geom])
    start = int(model.mesh_vertadr[mid])
    vertices = np.asarray(
        model.mesh_vert[start : start + int(model.mesh_vertnum[mid])],
        dtype=float,
    )
    hull = ConvexHull(vertices)
    triangles = hull.simplices.copy()
    for i, t in enumerate(triangles):
        normal = np.cross(
            vertices[t[1]] - vertices[t[0]], vertices[t[2]] - vertices[t[0]]
        )
        if np.dot(normal, hull.equations[i, :3]) < 0:
            triangles[i] = t[::-1]
    faces = (
        np.column_stack((np.full(len(triangles), 3), triangles))
        .ravel()
        .astype(np.int32)
    )
    return fcl.Convex(vertices, len(triangles), faces)


class SelfCollisionChecker:
    def __init__(
        self,
        model,
        live_data,
        root_body_id,
        *,
        joint_addresses=None,
        gripper_coupling=None,
        policy=None,
        structural_body_aliases=(),
    ):
        self.model, self.live_data = model, live_data
        self.root_body_id = int(root_body_id)
        self.policy = policy or SelfCollisionPolicy()
        self._kinematics = KinematicsWorkspace(model)
        self.scratch = self._kinematics.data
        self.query_data = self._kinematics.new_data()
        self.joint_addresses = dict(joint_addresses or {})
        self.gripper_coupling = dict(gripper_coupling or {})
        self.runtime_checks = 0
        self.exact_runtime_queries = 0
        self.incremental_runtime_pair_queries = 0
        self._runtime_reference = None
        self._runtime_reference_min = 0.0
        self._runtime_reference_slack = 0.0
        self._runtime_pair_bounds = None
        self.runtime_min = self.policy.preferred_margin
        self.runtime_closest = None
        self.runtime_exact_min = self.policy.preferred_margin
        self.runtime_exact_pair = None
        self.failure = None
        parents = np.asarray(model.body_parentid)
        owned = {int(root_body_id)}
        for b in range(int(root_body_id) + 1, model.nbody):
            if int(parents[b]) in owned:
                owned.add(b)
        self.body_ids = owned
        # Capture once while physics masks are enabled; ghost navigation must
        # not change the geometric safety model.
        self.geom_ids = np.array(
            [
                g
                for g in range(model.ngeom)
                if int(model.geom_bodyid[g]) in owned
                and (model.geom_contype[g] or model.geom_conaffinity[g])
            ],
            dtype=int,
        )
        if not len(self.geom_ids):
            raise SelfCollisionError("self_collision:missing_geometry")
        weld = np.asarray(model.body_weldid)

        def body_name(b):
            while b and not mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b):
                b = int(parents[b])
            return (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "world"
            ).split("/")[-1]

        self.body_names = {b: body_name(b) for b in owned}
        # Each (source, equivalent fixed link, counterpart) maps exactly one
        # pair to an existing housing rule, never every geom in a welded body.
        self.structural_body_aliases = tuple(tuple(x) for x in structural_body_aliases)
        aliased_housing_pairs = set()
        for source, target, counterpart in self.structural_body_aliases:
            ids = [[b for b in owned if self.body_names[b] == name]
                   for name in (source, target, counterpart)]
            if (any(len(group) != 1 for group in ids)
                    or source == target
                    or weld[ids[0][0]] != weld[ids[1][0]]
                    or frozenset((target, counterpart)) not in STRUCTURAL_HOUSING_PAIRS):
                raise SelfCollisionError(
                    f"self_collision:invalid_structural_body_alias:{source}:{target}:{counterpart}"
                )
            aliased_housing_pairs.add(frozenset((source, counterpart)))
        self.frame_body = next(
            (b for b in owned if self.body_names[b] == "base_link"), int(root_body_id)
        )

        def gripper(b):
            name = self.body_names[b]
            for side in ("left", "right"):
                if name.startswith(side + "_gripper_"):
                    return side
            return None

        self.exemptions = []
        pairs = []
        for index, a in enumerate(self.geom_ids):
            ba = int(model.geom_bodyid[a])
            wa = int(weld[ba])
            for b in self.geom_ids[index + 1 :]:
                bb = int(model.geom_bodyid[b])
                wb = int(weld[bb])
                reason = None
                if wa == wb:
                    reason = "rigid_assembly"
                elif int(weld[parents[wa]]) == wb or int(weld[parents[wb]]) == wa:
                    reason = "adjacent_joint"
                elif (
                    frozenset((self.body_names[ba], self.body_names[bb]))
                    in (STRUCTURAL_HOUSING_PAIRS | aliased_housing_pairs)
                ):
                    reason = "compound_joint_housing"
                elif gripper(ba) is not None and gripper(ba) == gripper(bb):
                    reason = "same_gripper_mechanism"
                region = JOINT_HOUSING_REGIONS.get(
                    frozenset((self.body_names[ba], self.body_names[bb]))
                )
                if reason is None and region is not None:
                    pivot, radius = region
                    moving_geom = a if self.body_names[ba] == pivot else b
                    # Exempt only a CAD piece wholly contained in the compound
                    # joint housing. A long upper-arm piece touching the torso
                    # is never hidden merely because its nearest point is at
                    # the shoulder. This mask is configuration-independent.
                    extent = (
                        np.linalg.norm(model.geom_pos[moving_geom])
                        + model.geom_rbound[moving_geom]
                    )
                    if extent <= radius:
                        reason = "contained_joint_housing_piece"
                if reason:
                    self.exemptions.append((int(a), int(b), reason))
                else:
                    pairs.append((a, b))
        if not pairs:
            raise SelfCollisionError("self_collision:no_checked_pairs")
        self.pairs = np.asarray(pairs, dtype=int)
        self.radii = np.asarray(model.geom_rbound)[self.pairs].sum(axis=1)
        local_ids = {int(g): i for i, g in enumerate(self.geom_ids)}
        self.pair_local_indices = np.array(
            [[local_ids[int(a)], local_ids[int(b)]] for a, b in self.pairs]
        )
        self.pair_margins = np.array(
            [self._pair_margin(self.pair_names(p)) for p in self.pairs]
        )
        self.checked_pairs = {tuple(map(int, p)) for p in self.pairs}
        self.fcl_objects = {
            int(g): fcl.CollisionObject(self._fcl_shape(int(g))) for g in self.geom_ids
        }
        self.distance_request = fcl.DistanceRequest(
            enable_nearest_points=False,
            enable_signed_distance=False,
            gjk_solver_type=fcl.GJKSolverType.GST_LIBCCD,
        )
        self._measure_poses = None
        self._measure_distances = np.full(len(self.pairs), np.nan)
        self.measure_distance_queries = 0
        self.measure_distance_cache_hits = 0

    def _fcl_shape(self, geom):
        return convex_geom_shape(self.model, geom)

    def pair_names(self, pair):
        return [self.body_names[int(self.model.geom_bodyid[int(g)])] for g in pair]

    def measure(self, data):
        # Bounding spheres only prune provably distant pairs; collision decisions
        # are made by FCL on the same convex collision geometry as MuJoCo.
        # MuJoCo 3.4 mesh-distance queries returned spurious zeros on the legacy
        # CAD; the independent libccd implementation is regression-tested.
        # Express
        # both shapes in the same canonical robot frame before every query.
        # Only scratch Cartesian arrays are changed, never physics state.
        origin = data.xpos[self.frame_body].copy()
        rotation = data.xmat[self.frame_body].reshape(3, 3).copy()
        query = self.query_data
        ids = self.geom_ids
        query.geom_xpos[ids] = (data.geom_xpos[ids] - origin) @ rotation
        query.geom_xmat[ids] = np.einsum(
            "ij,njk->nik", rotation.T, data.geom_xmat[ids].reshape(-1, 3, 3)
        ).reshape(-1, 9)
        bodies = np.array(sorted(self.body_ids))
        query.xpos[bodies] = (data.xpos[bodies] - origin) @ rotation
        data = query
        a, b = self.pairs.T
        lower = (
            np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b], axis=1) - self.radii
        )
        limit = self.policy.preferred_margin
        minimum, closest = limit, None
        candidates = np.flatnonzero(lower < limit)
        # Tight world AABBs give a second conservative broad phase for meshes.
        rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
        centers = data.geom_xpos[ids] + np.einsum(
            "nij,nj->ni", rotations, self.model.geom_aabb[ids, :3]
        )
        halves = np.einsum(
            "nij,nj->ni", np.abs(rotations), self.model.geom_aabb[ids, 3:]
        )
        aa, bb = self.pair_local_indices[candidates].T
        gaps = np.maximum(
            0.0, np.abs(centers[aa] - centers[bb]) - halves[aa] - halves[bb]
        )
        candidates = candidates[np.linalg.norm(gaps, axis=1) < limit]
        # A right-arm trajectory leaves many torso/left-arm pairs stationary.
        # Reuse only exact distances for bit-identical canonical transforms;
        # invalidate every pair touching a changed geom, even if that pair is
        # currently outside the broad phase. Runtime queries may move the FCL
        # objects, so all objects used by a fresh query are still set below.
        positions = data.geom_xpos[ids]
        if self._measure_poses is not None:
            old_positions, old_rotations = self._measure_poses
            unchanged = np.all(positions == old_positions, axis=1) & np.all(
                rotations == old_rotations, axis=(1, 2)
            )
            pa, pb = self.pair_local_indices.T
            self._measure_distances[~(unchanged[pa] & unchanged[pb])] = np.nan
        self._measure_poses = (positions.copy(), rotations.copy())
        uncached = candidates[np.isnan(self._measure_distances[candidates])]
        self.measure_distance_cache_hits += len(candidates) - len(uncached)
        pair_minima = {}
        self._last_pair_bounds = np.full(len(self.pairs), limit)
        minimum_slack = limit - self.policy.hard_margin
        violation = None
        for g in np.unique(self.pairs[uncached]):
            self.fcl_objects[int(g)].setTransform(
                fcl.Transform(data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g])
            )
        for i in candidates:
            ga, gb = map(int, self.pairs[i])
            # Unsigned GJK returns -1 for overlapping shapes. That is already
            # sufficient to reject them; asking EPA/MPR for penetration depth
            # can stall on coincident or degenerate CAD pieces.
            distance = self._measure_distances[i]
            if np.isnan(distance):
                self.measure_distance_queries += 1
                distance = float(
                    fcl.distance(
                        self.fcl_objects[ga],
                        self.fcl_objects[gb],
                        self.distance_request,
                        fcl.DistanceResult(),
                    )
                )
                if distance < 0.0:
                    distance = 0.0
                if not np.isfinite(distance):
                    raise SelfCollisionError("self_collision:nonfinite_distance")
                self._measure_distances[i] = distance
            self._last_pair_bounds[i] = min(distance, limit)
            if distance < minimum:
                minimum, closest = distance, self.pairs[i]
            if distance < limit:
                key = tuple(sorted(self.pair_names((ga, gb))))
                pair_minima[key] = min(distance, pair_minima.get(key, limit))
                margin = self._pair_margin(key)
                minimum_slack = min(minimum_slack, distance - margin)
                if distance < margin:
                    violation = {
                        "pair": list(key),
                        "distance": distance,
                        "required_margin": margin,
                    }
        return {
            "min_distance": minimum,
            "pair": self.pair_names(closest) if closest is not None else None,
            "hard_margin": self.policy.hard_margin,
            "preferred_margin": limit,
            "ok": violation is None,
            "violation": violation,
            "clearance_slack": minimum_slack,
            "penalty": sum(
                self.policy.penalty(d, self._pair_margin(k))
                for k, d in pair_minima.items()
            ),
        }

    def _pair_margin(self, names):
        # The shoulder bearing has tight CAD clearance (about 2.7 mm in
        # compact reset). Keep a positive 2 mm guard; do not exempt the upper arm.
        if "torso_base_link" in names and any(
            n in names for n in ("left_arm_link2", "right_arm_link2")
        ):
            return self.policy.shoulder_housing_margin
        return self.policy.hard_margin

    def _set_joints(self, qpos, targets):
        aliases = {
            "right_gripper_r_knuckle_joint": "right_gripper_joint",
            "left_gripper_r_knuckle_joint": "left_gripper_joint",
        }
        aliases.update({v: k for k, v in list(aliases.items())})
        for name, value in targets.items():
            address = self.joint_addresses.get(
                name, self.joint_addresses.get(aliases.get(name))
            )
            if address is None:
                raise SelfCollisionError("self_collision:unmapped_joint:" + name)
            if not np.isfinite(value):
                raise SelfCollisionError("self_collision:nonfinite_joint")
            qpos[address] = float(value)

    def check_qpos_path(self, qposes):
        best = {
            "min_distance": self.policy.preferred_margin,
            "pair": None,
            "ok": True,
            "penalty": 0.0,
            "checked_frames": 0,
        }
        previous = None
        for idx, target in enumerate(qposes):
            target = np.asarray(target, dtype=float)
            if target.shape != (self.model.nq,) or not np.all(np.isfinite(target)):
                raise SelfCollisionError("self_collision:invalid_qpos")
            steps = (
                1
                if previous is None
                else max(
                    1,
                    int(
                        np.ceil(
                            np.max(np.abs(target - previous)) / self.policy.joint_step
                        )
                    ),
                )
            )
            for k in range(1, steps + 1):
                self.scratch.qpos[:] = (
                    target
                    if previous is None
                    else previous + (target - previous) * k / steps
                )
                self._kinematics.forward(self.scratch, source_data=self.live_data)
                result = self.measure(self.scratch)
                best["checked_frames"] += 1
                worst_penalty = max(best["penalty"], result["penalty"])
                if result["min_distance"] < best["min_distance"]:
                    best.update(result, waypoint_index=idx)
                best["penalty"] = worst_penalty
                if not result["ok"]:
                    return dict(
                        result,
                        waypoint_index=idx,
                        checked_frames=best["checked_frames"],
                        interpolation_fraction=float(k / steps),
                        checked_joint_positions={
                            name: float(self.scratch.qpos[address])
                            for name, address in self.joint_addresses.items()
                        },
                        pose_evidence="exact_interpolated_self_collision_query",
                    )
            previous = target
        return best

    def _joint_frame_qpos(self, names, frame, *, base_pose=None):
        model = self.model
        qpos = self.live_data.qpos.copy()
        self._set_joints(qpos, dict(zip(names, frame, strict=True)))
        if base_pose is not None:
            joint = int(model.body_jntadr[self.root_body_id])
            position, xyzw = (np.asarray(v, dtype=float) for v in base_pose)
            if (position.shape != (3,) or xyzw.shape != (4,)
                    or not np.all(np.isfinite(position))
                    or not np.all(np.isfinite(xyzw))
                    or not np.isclose(np.linalg.norm(xyzw), 1., atol=1e-6)):
                raise SelfCollisionError("recovery_collision:invalid_base_pose")
            if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                address = int(model.jnt_qposadr[joint])
                qpos[address:address + 3] = position
                qpos[address + 3:address + 7] = xyzw[[3, 0, 1, 2]]
            else:
                # Match MujocoGalbotRobot.set_world_pose: its base is three
                # planar joints, not a free joint. Perturbations preserve Z.
                alternatives = (
                    ("base_x_joint", "base_y_joint", "base_yaw_joint"),
                    ("omni_chassis_forward_joint", "omni_chassis_side_joint", "omni_chassis_yaw_joint"),
                )
                chassis = next((names for names in alternatives
                                if all(n in self.joint_addresses for n in names)), None)
                if chassis is None or np.max(np.abs(xyzw[:2])) > 1e-6:
                    raise SelfCollisionError("recovery_collision:unsupported_base_pose")
                self.query_data.qpos[:] = qpos
                self._kinematics.forward(self.query_data, source_data=self.live_data)
                if abs(position[2] - self.query_data.xpos[self.frame_body, 2]) > 1e-6:
                    raise SelfCollisionError("recovery_collision:base_height_changed")
                yaw = 2 * np.arctan2(xyzw[2], xyzw[3])
                self._set_joints(qpos, dict(zip(chassis, [position[0], position[1], yaw], strict=True)))
        return qpos

    def check_recovery_pose(self, names, frame, *, base_pose=None):
        """Validate a teleported endpoint against compiled collision geometry.

        No settled-start exemption: this pose has never been simulated. Robot
        geometry was captured with physics enabled, so ghost masks cannot hide
        overlaps. Only the chassis' normal ground-plane support is exempt.
        Neither the live data nor model collision masks are changed.
        """
        model = self.model
        qpos = self._joint_frame_qpos(names, frame, base_pose=base_pose)
        result = self.check_qpos_path([qpos])
        if not result["ok"]:
            return dict(result, reason="recovery_self_collision")
        # Narrow-phase MuJoCo queries require the original collision model.
        # Allocate only for this endpoint query, never for routine FK/self checks.
        data = mujoco.MjData(model)
        data.mocap_pos[:] = self.live_data.mocap_pos
        data.mocap_quat[:] = self.live_data.mocap_quat
        data.qpos[:] = qpos
        _query_kinematics(model, data)
        world = np.array([
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) not in self.body_ids
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ], dtype=int)
        names_by_geom = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
        checked = 0
        # Ten micrometres allows numerical surface contact, not visible overlap.
        tolerance = 1e-5
        for robot_geom in self.geom_ids:
            bounds = model.geom_rbound[world] + model.geom_rbound[robot_geom]
            nearby = (np.linalg.norm(data.geom_xpos[world] - data.geom_xpos[robot_geom], axis=1) <= bounds + tolerance)
            nearby |= model.geom_type[world] == mujoco.mjtGeom.mjGEOM_PLANE
            for other in world[nearby]:
                body_name = self.body_names[int(model.geom_bodyid[robot_geom])]
                if (names_by_geom(other).startswith("/World/ground_plane")
                        and ("chassis" in body_name or "wheel" in body_name)):
                    continue
                distance = float(mujoco.mj_geomDistance(model, data, int(robot_geom), int(other), tolerance, None))
                checked += 1
                if distance < -tolerance:
                    return {"ok": False, "reason": "recovery_world_collision",
                            "pair": [names_by_geom(robot_geom), names_by_geom(other)],
                            "distance_m": distance, "checked_pairs": checked}
        return {"ok": True, "method": "mujoco_recovery_endpoint",
                "checked_pairs": checked, "penetration_tolerance_m": tolerance,
                "self_clearance": result}

    def check_return_scene_frames(self, names, frames, *, base_pose,
                                  body_prefixes=("right_arm_", "right_gripper"),
                                  clearance_margin=None):
        """Check selected compiled robot meshes against active freemap geometry.

        Collision spheres do not cover the legacy arm CAD. Bounding boxes only
        prune provably distant pairs; use the existing hard-clearance margin.
        """
        return self._check_scene_link_frames(
            names, frames, base_pose=base_pose,
            link_prefixes=tuple(body_prefixes), include_room=False,
            clearance_margin=clearance_margin,
        )

    def check_torso_reset_scene_frames(self, names, frames, *, base_pose):
        """Validate the moving leg/torso geometry against the actual room.

        A raised torso can clear a wall that its knees hit while lowering.
        Chassis clearance and arm-only return checks cannot certify this sweep.
        """
        return self._check_scene_link_frames(
            names, frames, base_pose=base_pose,
            link_prefixes=("leg_", "torso_"), include_room=True,
        )

    def check_return_room_frames(self, names, frames, *, base_pose):
        """Check the arm sweep against both freemap and original room meshes."""
        return self._check_scene_link_frames(
            names, frames, base_pose=base_pose,
            link_prefixes=("right_arm_", "right_gripper"), include_room=True,
        )

    def _check_scene_link_frames(
        self, names, frames, *, base_pose, link_prefixes, include_room, clearance_margin=None,
    ):
        model, data = self.model, self.query_data
        margin = self.policy.hard_margin if clearance_margin is None else float(clearance_margin)
        if clearance_margin is not None and (not np.isfinite(margin) or margin <= 0):
            raise SelfCollisionError("return_scene:invalid_clearance_margin")
        arm = np.array([
            int(g) for g in self.geom_ids
            if self.body_names[int(model.geom_bodyid[g])].startswith(
                link_prefixes
            )
        ], dtype=int)
        if not len(arm):
            raise SelfCollisionError("return_scene:missing_arm_geometry")
        geom_name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
        world = np.array([
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) not in self.body_ids
            and ("freemap_obstacle" in geom_name(g)
                 or (include_room and geom_name(g).startswith("/World/MomanipSceneVLNVerse/")))
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ], dtype=int)
        shapes = getattr(self, "_return_scene_fcl_objects", None)
        if shapes is None:
            shapes = self._return_scene_fcl_objects = {}
        result = {"ok": True, "method": "compiled_arm_freemap_convex_geometry",
                  "body_prefixes": list(link_prefixes),
                  "margin": margin, "checked_frames": 0, "exact_queries": 0,
                  "scene_geom_count": len(world), "arm_geom_count": len(arm),
                  "min_distance_lower_bound_m": margin}
        if include_room:
            result.update(method="compiled_robot_room_convex_geometry",
                          link_prefixes=list(link_prefixes), robot_geom_count=len(arm))
        previous = None
        for index, frame in enumerate(frames):
            target = self._joint_frame_qpos(names, frame, base_pose=base_pose)
            if not np.all(np.isfinite(target)):
                raise SelfCollisionError("return_scene:invalid_qpos")
            steps = 1 if previous is None else max(
                1, int(np.ceil(np.max(np.abs(target - previous)) / self.policy.joint_step))
            )
            for step in range(1, steps + 1):
                data.qpos[:] = target if previous is None else previous + (target - previous) * step / steps
                self._kinematics.forward(data, source_data=self.live_data)
                result["checked_frames"] += 1
                if not len(world):
                    continue
                ids = np.concatenate([arm, world])
                rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
                centers = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotations, model.geom_aabb[ids, :3])
                halves = np.einsum("nij,nj->ni", np.abs(rotations), model.geom_aabb[ids, 3:])
                n = len(arm)
                gaps = np.maximum(0., np.abs(centers[:n, None] - centers[None, n:])
                                  - halves[:n, None] - halves[None, n:])
                near = np.argwhere(np.linalg.norm(gaps, axis=-1) < margin)
                origin = data.xpos[self.frame_body]
                rotation = data.xmat[self.frame_body].reshape(3, 3)
                for ai, wi in near:
                    ga, gb = int(arm[ai]), int(world[wi])
                    objects = []
                    for g in (ga, gb):
                        if g not in shapes:
                            shapes[g] = fcl.CollisionObject(self._fcl_shape(g))
                        shapes[g].setTransform(fcl.Transform(
                            rotation.T @ data.geom_xmat[g].reshape(3, 3),
                            (data.geom_xpos[g] - origin) @ rotation,
                        ))
                        objects.append(shapes[g])
                    distance = float(fcl.distance(*objects, self.distance_request, fcl.DistanceResult()))
                    result["exact_queries"] += 1
                    if not np.isfinite(distance):
                        raise SelfCollisionError("return_scene:nonfinite_distance")
                    distance = max(0., distance)
                    if distance < margin:
                        return dict(result, ok=False, frame_index=index,
                                    pair=[geom_name(ga), geom_name(gb)],
                                    min_distance_lower_bound_m=distance,
                                    reason="return_scene_mesh_clearance")
            previous = target
        return result

    def check_joint_frames(self, names, frames):
        reference = self.live_data.qpos.copy()
        qposes = []
        for frame in frames:
            q = reference.copy()
            self._set_joints(q, dict(zip(names, frame, strict=True)))
            qposes.append(q)
        return self.check_qpos_path(qposes)

    def _refresh_runtime_pairs(self, centers, rotations, bounds, indices):
        """Refresh only pairs whose motion certificate no longer proves safety.

        All coordinates are in the canonical robot frame. Other pairs retain
        their conservative, motion-adjusted bounds at this same reference pose.
        This is a safety query, not the preferred-clearance planning objective.
        """
        ids = self.geom_ids
        a, b = self.pair_local_indices[indices].T
        sphere = np.linalg.norm(centers[a] - centers[b], axis=1) - self.radii[indices]
        box_centers = centers + np.einsum(
            "nij,nj->ni", rotations, self.model.geom_aabb[ids, :3]
        )
        halves = np.einsum(
            "nij,nj->ni", np.abs(rotations), self.model.geom_aabb[ids, 3:]
        )
        gaps = np.maximum(
            0.0, np.abs(box_centers[a] - box_centers[b]) - halves[a] - halves[b]
        )
        broad = np.maximum(sphere, np.linalg.norm(gaps, axis=1)) - 1e-9
        bounds[indices] = broad
        candidates = indices[broad < self.pair_margins[indices]]
        for local in np.unique(self.pair_local_indices[candidates]):
            self.fcl_objects[int(ids[local])].setTransform(
                fcl.Transform(rotations[local], centers[local])
            )
        violation = None
        closest = None
        for i in candidates:
            ga, gb = map(int, self.pairs[i])
            distance = float(fcl.distance(
                self.fcl_objects[ga], self.fcl_objects[gb],
                self.distance_request, fcl.DistanceResult(),
            ))
            self.incremental_runtime_pair_queries += 1
            if not np.isfinite(distance):
                raise SelfCollisionError("self_collision:nonfinite_distance")
            distance = max(0.0, distance)
            bounds[i] = distance
            if distance < self.runtime_exact_min:
                self.runtime_exact_min = distance
                self.runtime_exact_pair = self.pair_names((ga, gb))
            if distance < self.pair_margins[i]:
                closest = self.pair_names((ga, gb))
                violation = dict(pair=closest, distance=distance,
                                 required_margin=float(self.pair_margins[i]))
        if not np.all(np.isfinite(bounds)):
            raise SelfCollisionError("self_collision:nonfinite_distance_bound")
        return dict(ok=violation is None, min_distance=float(np.min(bounds)),
                    pair=closest, violation=violation,
                    clearance_slack=float(np.min(bounds - self.pair_margins)),
                    certified_by_pair_bounds=True)

    def check_runtime(self):
        # Refresh scratch FK from the integrated qpos; mj_step's Cartesian
        # arrays may still describe the pre-integration state.
        if not np.all(np.isfinite(self.live_data.qpos)):
            raise SelfCollisionError("self_collision:nonfinite_runtime_state")
        self.scratch.qpos[:] = self.live_data.qpos
        self._kinematics.forward(self.scratch, source_data=self.live_data)
        data = self.scratch
        origin = data.xpos[self.frame_body]
        rotation = data.xmat[self.frame_body].reshape(3, 3)
        centers = (data.geom_xpos[self.geom_ids] - origin) @ rotation
        rotations = np.einsum(
            "ij,njk->nik", rotation.T, data.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        )
        result = None
        if self._runtime_reference is not None:
            old_centers, old_rotations = self._runtime_reference
            # Hausdorff displacement bounds the change of every pair distance.
            # Frobenius norm upper-bounds the rotation operator norm.
            movement = np.linalg.norm(
                centers - old_centers, axis=1
            ) + self.model.geom_rbound[self.geom_ids] * np.linalg.norm(
                rotations - old_rotations, axis=(1, 2)
            )
            pair_a, pair_b = self.pair_local_indices.T
            displacement_bounds = movement[pair_a] + movement[pair_b] + 1e-9
            pair_lower_bounds = self._runtime_pair_bounds - displacement_bounds
            if np.all(pair_lower_bounds >= self.pair_margins):
                result = {
                    "ok": True,
                    "min_distance": float(np.min(pair_lower_bounds)),
                    "pair": None,
                    "certified_by_motion_bound": True,
                }
            else:
                indices = np.flatnonzero(pair_lower_bounds < self.pair_margins)
                result = self._refresh_runtime_pairs(
                    centers, rotations, pair_lower_bounds, indices
                )
                self.exact_runtime_queries += 1
                self._runtime_reference = (centers.copy(), rotations.copy())
                self._runtime_pair_bounds = pair_lower_bounds
        if result is None:
            result = self.measure(data)
            self.exact_runtime_queries += 1
            if result["min_distance"] < self.runtime_exact_min:
                self.runtime_exact_min = result["min_distance"]
                self.runtime_exact_pair = result["pair"]
            self._runtime_reference = (centers.copy(), rotations.copy())
            self._runtime_reference_min = result["min_distance"]
            self._runtime_reference_slack = result["clearance_slack"]
            self._runtime_pair_bounds = self._last_pair_bounds.copy()
        self.runtime_checks += 1
        if result["min_distance"] < self.runtime_min:
            self.runtime_min = result["min_distance"]
            self.runtime_closest = result["pair"]
        if not result["ok"] and self.failure is None:
            self.failure = dict(result, simulation_time=float(self.live_data.time))
        return result

    def summary(self):
        return {
            "runtime_checks": self.runtime_checks,
            "runtime_min_distance": self.runtime_min,
            "distance_kind": "conservative_lower_bound",
            "exact_runtime_queries": self.exact_runtime_queries,
            "incremental_runtime_pair_queries": self.incremental_runtime_pair_queries,
            "exact_query_min_distance": self.runtime_exact_min,
            "exact_query_closest_pair": self.runtime_exact_pair,
            "runtime_closest_pair": self.runtime_closest,
            "failure": self.failure,
            "checked_geom_pairs": len(self.pairs),
            "structural_body_aliases": self.structural_body_aliases,
            "hard_margin": self.policy.hard_margin,
            "preferred_margin": self.policy.preferred_margin,
            "shoulder_housing_margin": self.policy.shoulder_housing_margin,
        }


# The G1 v2.3 A25 collision geometry belongs to these welded links.
# Keep this profile local so loading an MJB does not require asset discovery.
_G1_V230_A25_ALIASES = (
    ("omni_chassis_base_link", "base_link", "leg_link2"),
    ("omni_chassis_base_link", "base_link", "leg_link3"),
    ("leg_link5", "torso_base_link", "leg_link3"),
)


def native_checker(model, data, root_body_name: str) -> SelfCollisionChecker:
    """Build the G1 A25 runtime monitor before ghost mode masks robot contacts.

    The replay loop must check the restored pose, then each integrated pose after
    any ghost projection. Runtime queries read qpos directly from the live data.
    """
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    if root <= 0:
        raise SelfCollisionError(f"self_collision:invalid_robot_root:{root_body_name}")
    return SelfCollisionChecker(
        model,
        data,
        root,
        joint_addresses={},
        gripper_coupling={},
        structural_body_aliases=_G1_V230_A25_ALIASES,
    )
