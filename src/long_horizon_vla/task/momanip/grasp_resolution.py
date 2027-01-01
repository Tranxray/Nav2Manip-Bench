"""Resolve one object-local grasp region before base reachability and final IK.

The unified path replaces legacy axial insets/refinement. It retains the binary
jaw commands and existing angle/collision/trajectory gates. Unsupported geometry
or an infeasible region is a candidate rejection, never an implicit legacy retry.
"""

from __future__ import annotations

import hashlib
import time
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace

import fcl
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .grasp_depth import (
    make_inner_pads,
    _body_id,
    _descendant,
    ensure_region,
    make_region,
    measure_reference,
    section_x_bounds,
)
from .grasp_insertion import _mesh_points
from .self_collision import convex_geom_shape

KEY = "grasp_resolution"
VERSION = "region_axial_resolution_v1"


@dataclass(frozen=True)
class DepthPolicy:
    # Fractions of usable pad length, capped by the region's axial span. These
    # are candidate geometry targets, not calibrated runtime contact thresholds.
    target_pad_fraction: float = 0.30
    minimum_pad_fraction: float = 0.15
    object_span_fraction: float = 0.35
    region_half_length_m: float = 0.04
    rear_margin_m: float = 0.003
    scene_margin_m: float = 0.002
    axial_step_m: float = 0.002
    closing_angle_step_rad: float = 0.025
    # A 4 mm planning margin leaves 2 mm past the center after the existing
    # 2 mm FK/runtime depth tolerance. Larger margins may hit the rear knuckle.
    centerline_margin_m: float = 0.004
    # Optional deeper first proposal. Never changes the minimum/QC depth;
    # the original candidates remain available if its full sweep is blocked.
    preferred_depth_reserve_m: float = 0.0
    preferred_depth_intermediate_search: bool = False
    adaptive_entry_sweep: bool = False

    def __post_init__(self):
        fields = asdict(self)
        reserve = fields.pop('preferred_depth_reserve_m')
        intermediate = fields.pop('preferred_depth_intermediate_search')
        if not isinstance(intermediate, bool):
            raise ValueError('invalid_preferred_depth_intermediate_search')
        adaptive = fields.pop('adaptive_entry_sweep')
        if not isinstance(adaptive, bool):
            raise ValueError('invalid_adaptive_entry_sweep')
        values = np.asarray(list(fields.values()), dtype=float)
        if (
            not np.all(np.isfinite(values))
            or np.any(values <= 0)
            or not self.minimum_pad_fraction <= self.target_pad_fraction <= 0.5
            or self.object_span_fraction > 0.5
            or not np.isfinite(reserve) or reserve < 0
        ):
            raise ValueError("invalid_depth_resolution_policy")


def enabled(planner=None, *, task=None):
    if task is None:
        task = getattr(getattr(planner, "env", None), "task", None)
    mode = getattr(getattr(task, "config", None), "grasp_depth_strategy", "legacy")
    if mode not in {"legacy", "unified"}:
        raise ValueError("invalid_grasp_depth_strategy:" + str(mode))
    return mode == "unified"


def _name(model, geom):
    body = int(model.geom_bodyid[geom])
    while body and not model.body(body).name:
        body = int(model.body_parentid[body])
    return model.body(body).name or ""


def clipped_section(triangles, height, xmin, xmax):
    """Surface intersections in the chosen local region, not the object's center."""
    segments = []
    # Most surface triangles never meet this plane. Preserve the original
    # vertex tolerance (including nearly coplanar faces), order and clipping
    # arithmetic for the triangles that can contribute.
    triangles = np.asarray(triangles)
    z = triangles[:, :, 2]
    intersects = ((z.min(axis=1) <= height) & (z.max(axis=1) >= height)) | (
        np.abs(z - height) < 1e-8
    ).any(axis=1)
    for triangle in triangles[intersects]:
        points = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
            if abs(a[2] - height) < 1e-8:
                points.append(a[:2])
            if abs(b[2] - a[2]) > 1e-10:
                t = (height - a[2]) / (b[2] - a[2])
                if 0 <= t <= 1:
                    points.append((a + t * (b - a))[:2])
        if len(points) < 2:
            continue
        # Coplanar triangles may contribute three points; clip every edge.
        for a, b in zip(points, points[1:] + points[:1], strict=True):
            low, high = 0.0, 1.0
            if abs(b[0] - a[0]) < 1e-10:
                if not xmin <= a[0] <= xmax:
                    continue
            else:
                t0, t1 = sorted(
                    ((xmin - a[0]) / (b[0] - a[0]), (xmax - a[0]) / (b[0] - a[0]))
                )
                low, high = max(low, t0), min(high, t1)
            if low <= high:
                segments.extend((a + low * (b - a), a + high * (b - a)))
    if len(segments) < 3:
        raise ValueError("missing_selected_region_section")
    return np.asarray(segments)


def curved_side_sections(triangles):
    """Find a compact curved body's centerline at the selected grasp height.

    This uses the collision surface in the grasp frame, not semantic labels or
    the whole asset's bounding box. It does not authorize arbitrary grasp yaw.
    Straight-sided boxes and long/thin sections retain their local end grasps.
    """
    sections, centers, diagnostics = [], [], []
    for height in (-0.005, 0.0, 0.005):
        try:
            points = clipped_section(triangles, height, -np.inf, np.inf)
            hull = ConvexHull(points)
        except (ValueError, QhullError):
            return None
        polygon = points[hull.vertices]
        following = np.roll(polygon, -1, axis=0)
        edges = np.linalg.norm(following - polygon, axis=1)
        cross = polygon[:, 0] * following[:, 1] - following[:, 0] * polygon[:, 1]
        area = float(cross.sum() / 2)
        perimeter = float(edges.sum())
        extent = np.ptp(polygon, axis=0)
        if area <= 1e-12 or min(extent) <= 1e-6:
            return None
        center = ((polygon + following) * cross[:, None]).sum(axis=0) / (6 * area)
        circularity = float(4 * np.pi * area / perimeter**2)
        # Normalize radius for mildly oval cups; an oval still needs the pads
        # beyond its center, although its yaw is not rotationally symmetric.
        radii = np.linalg.norm((polygon - center) / (extent / 2), axis=1)
        radial_cv = float(np.std(radii) / np.mean(radii))
        if (len(polygon) < 8 or max(extent) / min(extent) > 1.5
                or circularity < 0.90 or radial_cv > 0.08
                or max(edges) / perimeter > 0.16):
            return None
        sections.append(points)
        centers.append(center.tolist())
        diagnostics.append(dict(circularity=circularity, radial_cv=radial_cv,
                                vertices=len(polygon)))
    return dict(sections=sections, centers=centers, diagnostics=diagnostics)


def tapered_side_sections(triangles):
    """Locate opposing near-flat surfaces behind a thin packaging edge.

    Long straight boxes can be held near an end. A tapered edge instead pushes
    against the tips until opposing broad surfaces are inside the pads.
    Only certify long sections with a substantially narrower anchor section.
    """
    sections, support_x = [], []
    for height in (-0.005, 0.0, 0.005):
        try:
            points = clipped_section(triangles, height, -np.inf, np.inf)
            polygon = points[ConvexHull(points).vertices]
            at_anchor = clipped_section(triangles, height, -0.001, 0.001)
        except (ValueError, QhullError):
            return None
        low, high = polygon.min(axis=0), polygon.max(axis=0)
        width = high[1] - low[1]
        anchor_width = np.ptp(at_anchor[:, 1])
        if (len(polygon) < 8 or high[0] - low[0] < 2 * width
                or width - anchor_width < 0.006 or anchor_width > 0.75 * width):
            return None
        # Locate both broad surfaces within 1 mm of their width extrema.
        # This is tighter than execution's 1.5 mm near-pad surface slab.
        # Runtime still measures actual contacts and original mesh coverage;
        # a convex-hull envelope alone never certifies a successful grasp.
        starts = []
        for sign, limit in ((1, low[1] + 0.001), (-1, -high[1] + 0.001)):
            distances = sign * polygon[:, 1] - limit
            xs = polygon[distances <= 0, 0].tolist()
            for i, a in enumerate(polygon):
                j = (i + 1) % len(polygon)
                if distances[i] * distances[j] < 0:
                    t = distances[i] / (distances[i] - distances[j])
                    xs.append(float(a[0] + t * (polygon[j, 0] - a[0])))
            starts.append(min(xs))
        left, right = starts
        support_x.append(float(max(left, right)))
        sections.append(points)
    if min(support_x) <= 0 or np.ptp(support_x) > 0.02:
        return None
    return dict(sections=sections, support_x_m=support_x)


def region_geometry(triangles, policy, *, upright_side=False):
    sections = [
        clipped_section(
            triangles, h, -policy.region_half_length_m, policy.region_half_length_m
        )
        for h in (-0.005, 0.0, 0.005)
    ]
    curved = curved_side_sections(triangles) if upright_side else None
    tapered = tapered_side_sections(triangles) if upright_side and curved is None else None
    if curved is not None:
        # The old +/-40 mm window can stop just before a wide cup's center and
        # underestimate the width. Use the complete section for this contract.
        sections = curved["sections"]
    elif tapered is not None:
        sections = tapered["sections"]
    lo = np.stack([p.min(axis=0) for p in sections])
    hi = np.stack([p.max(axis=0) for p in sections])
    # Require material on both sides of the intended jaw center. A point well
    # outside the object cannot become a certified region just by moving TCP.
    if np.any(lo[:, 1] >= 0) or np.any(hi[:, 1] <= 0):
        raise ValueError("region_not_between_opposing_surfaces")
    if np.any(lo[:, 0] > 0.005) or np.any(hi[:, 0] < -0.005):
        raise ValueError("anchor_outside_selected_material")
    width = float(2 * np.max(np.abs(np.concatenate((lo[:, 1], hi[:, 1])))))
    span = float(np.min(hi[:, 0] - lo[:, 0]))
    if not 0.006 <= width <= 0.115 or span < 0.006:
        raise ValueError("unsupported_region_width_or_span")
    # Strongly off-centre/tapered regions cannot use one predicted contact gap.
    if (
        np.max(np.abs((hi[:, 1] + lo[:, 1]) / 2)) > 0.004
        or np.ptp(hi[:, 1] - lo[:, 1]) > 0.008
    ):
        raise ValueError("asymmetric_or_nonuniform_contact_region")
    result = dict(
        contact_width_m=width,
        axial_span_m=span,
        section_bounds_xy_m=np.stack((lo, hi), axis=1).tolist(),
        # Axes follow TCP, but the origin is the fixed region anchor.
        allowed_contact_extent_region_frame_m=[
            [-policy.region_half_length_m, -width / 2, -0.005],
            [policy.region_half_length_m, width / 2, 0.005],
        ],
    )
    if curved is not None:
        result["curved_side_centerline"] = dict(
            source="collision_cross_sections_at_selected_height",
            centers_region_xy_m=curved["centers"],
            shape_checks=curved["diagnostics"],
            required_reference_depth_m=(
                max(center[0] for center in curved["centers"])
                + policy.centerline_margin_m
            ),
            margin_m=policy.centerline_margin_m,
        )
    if tapered is not None:
        result["tapered_side_support"] = dict(
            source="opposing_surfaces_within_1mm_of_width_extrema",
            support_x_m=tapered["support_x_m"],
            required_reference_depth_m=max(tapered["support_x_m"]) + policy.centerline_margin_m,
            margin_m=policy.centerline_margin_m,
        )
    return result


class GraspGeometry:
    """All prediction and collision queries operate on private state/objects."""

    # Continuous jaw angles (including adaptive sweep subdivisions) have no
    # finite key set. Bound this memoization by payload and Python entry count,
    # independently of how long the current world model remains in use.
    POSE_CACHE_MAX_BYTES = 1024 * 1024
    POSE_CACHE_MAX_ENTRIES = 1024

    def __init__(self, model, robot_prim):
        self.model = model
        from long_horizon_vla.common.mujoco_kinematics import KinematicsWorkspace
        self._kinematics = KinematicsWorkspace(model)
        self.data = self._kinematics.data
        self.pads = make_inner_pads(model, robot_prim)
        # The theoretical width conversion returns a negative angle at full
        # opening. Runtime joint actuators clamp it; prediction must do so too.
        limits = []
        for address, scale in self.pads.joints.values():
            joint = int(np.flatnonzero(model.jnt_qposadr == address)[0])
            if model.jnt_limited[joint]:
                limits.append(sorted(model.jnt_range[joint] / scale))
            for actuator in range(model.nu):
                if (
                    model.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT
                    and model.actuator_trnid[actuator, 0] == joint
                    and model.actuator_ctrllimited[actuator]
                ):
                    gear = model.actuator_gear[actuator, 0]
                    limits.append(
                        sorted(model.actuator_ctrlrange[actuator] / (scale * gear))
                    )
        self.command_angle_range = (
            max(lo for lo, _ in limits),
            min(hi for _, hi in limits),
        )
        if not self.command_angle_range[0] < self.command_angle_range[1]:
            raise ValueError("unsupported_gripper_command_range")
        self.robot_prim = robot_prim
        active = [
            g
            for g in range(model.ngeom)
            if model.geom_contype[g] or model.geom_conaffinity[g]
        ]
        self.gripper = np.array(
            [
                g
                for g in active
                if _name(model, g).startswith(self.pads.prefix + "right_gripper_")
            ],
            dtype=int,
        )
        self.rear = np.array(
            [
                g
                for g in self.gripper
                if not _name(model, g).endswith(("_l_finger_link", "_r_finger_link"))
            ],
            dtype=int,
        )
        # G1 fingers contain frictionless rails in addition to the two pads.
        # They may stop closure before the first pad contact; the historical
        # whole-finger exemption must not hide those separate collision pieces.
        pad_ids = {g for group in self.pads.geom_groups.values() for g in group}
        self.finger_hardware = np.array(
            [g for g in self.gripper if g not in pad_ids and g not in self.rear]
            if self.pads.geometry_name == "g1_ge101_authored_stepped_friction_faces"
            else [], dtype=int,
        )
        robot_root = self.pads.tcp
        while model.body_parentid[robot_root]:
            robot_root = int(model.body_parentid[robot_root])
        # Asset pools enable/disable collision masks between episodes without
        # replacing mjModel. Cache body membership, not the first active set.
        self.nonrobot_candidates = np.array(
            [
                g
                for g in range(model.ngeom)
                if (
                    not _name(model, g).startswith(robot_prim + "/")
                    if robot_prim
                    else not _descendant(model, int(model.geom_bodyid[g]), robot_root)
                )
            ],
            dtype=int,
        )
        self.objects = {}
        self.mesh_triangles = {}
        self.solutions = {}
        self.request = fcl.DistanceRequest(
            enable_signed_distance=False, gjk_solver_type=fcl.GJKSolverType.GST_LIBCCD
        )
        self.poses = {}
        self.pose_cache_nbytes = 0
        self.speed_bound = self._closing_speed_bound()

    def sync(self, source, target_prim):
        candidates = self.nonrobot_candidates
        active = (self.model.geom_contype[candidates] != 0) | (
            self.model.geom_conaffinity[candidates] != 0
        )
        self.nonrobot = candidates[active]
        self.data.qpos[:] = source.qpos
        self.data.mocap_pos[:] = source.mocap_pos
        self.data.mocap_quat[:] = source.mocap_quat
        self._kinematics.forward()
        self.target = _body_id(self.model, target_prim)
        self.target_geoms = np.array(
            [
                g
                for g in self.nonrobot
                if _descendant(self.model, int(self.model.geom_bodyid[g]), self.target)
            ],
            dtype=int,
        )
        self.scene = np.setdiff1d(self.nonrobot, self.target_geoms)
        # External poses stay fixed during candidate sweeps. Refresh on every
        # sync, including episode resets and collision-mask changes.
        self._clearance_bounds = {
            id(ids): (ids, self._world_bounds(ids))
            for ids in (self.scene, self.target_geoms)
        }
        if not len(self.target_geoms):
            raise ValueError("missing_target_collision_geometry")
        # Changing any external body pose invalidates prior geometry decisions.
        self.scene_signature = hashlib.sha256(
            self.nonrobot.tobytes()
            + self.data.geom_xpos[self.nonrobot].tobytes()
            + self.data.geom_xmat[self.nonrobot].tobytes()
        ).hexdigest()
        for g in self.nonrobot:
            if int(g) in self.objects:
                self.objects[int(g)].setTransform(
                    fcl.Transform(
                        self.data.geom_xmat[g].reshape(3, 3), self.data.geom_xpos[g]
                    )
                )

    def command_angle(self, width):
        from long_horizon_vla.runtime.gripper import (
            desc_gripper_width_to_angle_depth,
        )

        angle = float(desc_gripper_width_to_angle_depth(width)[0])
        if not np.isfinite(angle):
            raise ValueError("invalid_gripper_width_command")
        return float(np.clip(angle, *self.command_angle_range))

    def _at_angle(self, angle):
        for address, scale in self.pads.joints.values():
            self.data.qpos[address] = angle * scale
        self._kinematics.forward()
        tcp, rotation = (
            self.data.xpos[self.pads.tcp],
            self.data.xmat[self.pads.tcp].reshape(3, 3),
        )
        return (
            (self.data.geom_xpos[self.gripper] - tcp) @ rotation,
            np.einsum(
                "ij,njk->nik",
                rotation.T,
                self.data.geom_xmat[self.gripper].reshape(-1, 3, 3),
            ),
        )

    def _closing_speed_bound(self):
        # Under the supported DESC parallelogram coupling, every gripper point
        # is c+a*cos(angle)+b*sin(angle). Bound its derivative using CAD AABBs.
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        bounds = self.model.geom_aabb[self.gripper]
        local = bounds[:, None, :3] + signs[None] * bounds[:, None, 3:]

        def points(angle):
            p, r = self._at_angle(angle)
            return np.einsum("nij,nkj->nki", r, local) + p[:, None]

        p0, p90, p180 = (points(a) for a in (0.0, np.pi / 2, np.pi))
        c = (p0 + p180) / 2
        a = p0 - c
        b = p90 - c
        if not np.allclose(points(np.pi / 4), c + (a + b) / np.sqrt(2), atol=1e-6):
            raise ValueError("unsupported_closing_sweep_kinematics")
        return float(np.max(np.sqrt(np.sum(a * a + b * b, axis=2))))

    def triangles(self, anchor, rotation):
        from scipy.spatial import ConvexHull

        triangles = []
        for geom in self.target_geoms:
            g = int(geom)
            if g not in self.mesh_triangles:
                pts = (
                    _mesh_points(self.model, self.data, g) - self.data.geom_xpos[g]
                ) @ self.data.geom_xmat[g].reshape(3, 3)
                kind = int(self.model.geom_type[g])
                if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(self.model.geom_dataid[g])
                    start = int(self.model.mesh_faceadr[mid])
                    faces = np.asarray(
                        self.model.mesh_face[
                            start : start + int(self.model.mesh_facenum[mid])
                        ]
                    )
                elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
                    faces = ConvexHull(pts).simplices
                else:
                    raise ValueError("unsupported_region_surface_geometry")
                self.mesh_triangles[g] = pts[faces]
            world = (
                self.mesh_triangles[g] @ self.data.geom_xmat[g].reshape(3, 3).T
                + self.data.geom_xpos[g]
            )
            triangles.append((world - anchor) @ rotation)
        return np.concatenate(triangles)

    def _relative_pose(self, angle):
        # Exact keys and the existing FK calculation preserve collision
        # semantics. Eviction only causes recomputation; never round an angle.
        cached = self.poses.pop(angle, None)
        if cached is not None:
            self.poses[angle] = cached
            return cached
        cached = self._at_angle(angle)
        size = sum(array.nbytes for array in cached)
        if size <= self.POSE_CACHE_MAX_BYTES and self.POSE_CACHE_MAX_ENTRIES > 0:
            while self.poses and (self.pose_cache_nbytes + size > self.POSE_CACHE_MAX_BYTES
                                 or len(self.poses) >= self.POSE_CACHE_MAX_ENTRIES):
                evicted = self.poses.pop(next(iter(self.poses)))
                self.pose_cache_nbytes -= sum(array.nbytes for array in evicted)
            self.poses[angle] = cached
            self.pose_cache_nbytes += size
        return cached

    def pose(self, position, rotation, angle):
        # Relative gripper kinematics are independent of the candidate base/arm.
        p, r = self._relative_pose(angle)
        self.data.geom_xpos[self.gripper] = p @ rotation.T + position
        self.data.geom_xmat[self.gripper] = np.einsum(
            "ij,njk->nik", rotation, r
        ).reshape(-1, 9)
        for g in self.gripper:
            if int(g) in self.objects:
                self.objects[int(g)].setTransform(
                    fcl.Transform(
                        self.data.geom_xmat[g].reshape(3, 3), self.data.geom_xpos[g]
                    )
                )

    def _object(self, g):
        g = int(g)
        if g not in self.objects:
            if int(self.model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                shape = fcl.Halfspace(np.array([0.0, 0.0, 1.0]), 0.0)
            else:
                shape = convex_geom_shape(self.model, g)
            self.objects[g] = fcl.CollisionObject(
                shape,
                fcl.Transform(
                    self.data.geom_xmat[g].reshape(3, 3), self.data.geom_xpos[g]
                ),
            )
        return self.objects[g]

    def _world_bounds(self, ids):
        r = self.data.geom_xmat[ids].reshape(-1, 3, 3)
        local = self.model.geom_aabb[ids]
        centers = self.data.geom_xpos[ids] + np.einsum(
            "nij,nj->ni", r, local[:, :3]
        )
        half = np.einsum("nij,nj->ni", np.abs(r), local[:, 3:])
        return centers, half

    def clearance(self, first, second, margin):
        if not len(second):
            return dict(ok=True, minimum_m=None, pair=None)
        ca, ha = self._world_bounds(first)
        cached = getattr(self, "_clearance_bounds", {}).get(id(second))
        cb, hb = cached[1] if cached is not None and cached[0] is second else self._world_bounds(second)
        if len(first):
            # A union box enlarged by the exact broad-phase threshold cannot
            # discard a pair whose Euclidean AABB distance is below it. Keep
            # planes unconditionally, just as the original test did.
            # Outward roundoff allowance only broadens the candidate set.
            threshold = margin + .001 + 1e-9
            lower = np.min(ca - ha, axis=0) - threshold
            upper = np.max(ca + ha, axis=0) + threshold
            keep = (np.all(cb + hb >= lower, axis=1)
                    & np.all(cb - hb <= upper, axis=1))
            keep |= self.model.geom_type[second] == int(mujoco.mjtGeom.mjGEOM_PLANE)
            second, cb, hb = second[keep], cb[keep], hb[keep]
        aa = np.repeat(first, len(second))
        bb = np.tile(second, len(first))
        gap = np.maximum(
            0.0, np.abs(ca[:, None] - cb[None]) - ha[:, None] - hb[None]
        ).reshape(-1, 3)
        near = (np.linalg.norm(gap, axis=1) < margin + 0.001) | (
            self.model.geom_type[bb] == int(mujoco.mjtGeom.mjGEOM_PLANE)
        )
        minimum = margin + 0.001
        pair = None
        for a, b in zip(aa[near], bb[near], strict=True):
            distance = float(
                fcl.distance(
                    self._object(a),
                    self._object(b),
                    self.request,
                    fcl.DistanceResult(),
                )
            )
            if not np.isfinite(distance):
                raise ValueError("nonfinite_gripper_clearance")
            distance = max(0.0, distance)
            if distance < minimum:
                minimum = distance
                pair = [_name(self.model, a), _name(self.model, b)]
            if distance < margin:
                return dict(ok=False, minimum_m=distance, pair=pair)
        return dict(ok=True, minimum_m=minimum, pair=pair)

    def _compound_contact_width(self, anchor, rotation, lateral):
        """Certify opposing solid patches without filling gaps between parts.

        Each patch must fit inside one convex collision component at all four
        corners of a 2 x 10 mm rectangle. Convexity then guarantees material
        throughout that rectangle. Both patches must support the same jaw gap,
        with 1 mm penetration per side, before we shorten the target sweep.
        """
        bodies = self.model.geom_bodyid[self.target_geoms]
        if len(np.unique(self.model.body_weldid[bodies])) != 1:
            return None
        intervals = []
        for geom in self.target_geoms:
            if self.model.geom_type[geom] not in (
                mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH,
            ):
                return None
            points = (_mesh_points(self.model, self.data, int(geom)) - anchor) @ rotation
            try:
                equations = ConvexHull(points).equations
            except QhullError:
                return None
            positive = equations[:, 1] > 1e-10
            negative = equations[:, 1] < -1e-10
            parallel = ~(positive | negative)
            if not np.any(positive) or not np.any(negative):
                continue
            low, high = -np.inf, np.inf
            for x in (-.001, .001):
                for z in (-.005, .005):
                    bound = -(equations[:, 0] * x + equations[:, 2] * z + equations[:, 3])
                    if np.any(bound[parallel] < -1e-9):
                        low, high = np.inf, -np.inf
                        break
                    low = max(low, float(np.max(bound[negative] / equations[negative, 1])))
                    high = min(high, float(np.min(bound[positive] / equations[positive, 1])))
            if low < high:
                intervals.append((low + lateral, high + lateral))
        widths = []
        for left_low, left_high in intervals:
            for right_low, right_high in intervals:
                low = max(.003, left_low + .001, -right_high + .001)
                high = min(.0575, left_high - .001, -right_low - .001)
                if high >= low:
                    widths.append(2 * high)
        return max(widths) if widths else None

    def target_arrest_angle(self, region, position, rotation, close_angle):
        """Conservative convex-solid jaw stop, including 2 mm of compression.

        A closed command is a force command against the object, not permission
        for the fingers to pass through it. Compounds require independently
        certified opposing material patches; their combined hull is not solid.
        Use material at the selected anchor, not the object's widest section.
        """
        if not len(self.target_geoms) or self.model.geom_type[self.target_geoms[0]] not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH):
            return close_angle
        anchor = self.data.xpos[self.target] + self.data.xmat[self.target].reshape(3, 3) @ np.asarray(region["anchor_local_m"])
        lateral = float((anchor - position) @ rotation[:, 1])
        try:
            if len(self.target_geoms) == 1:
                triangles = self.triangles(anchor, rotation)
                if self.model.geom_type[self.target_geoms[0]] == mujoco.mjtGeom.mjGEOM_MESH:
                    # Match MuJoCo/FCL's convex collision for this single geom.
                    vertices = np.unique(triangles.reshape(-1, 3), axis=0)
                    triangles = vertices[ConvexHull(vertices).simplices]
                # Bound the common interior, including tilted faces.
                intervals = []
                for h in (-.005, 0., .005):
                    for x in (-.001, .001):
                        points = clipped_section(triangles, h, x, x)
                        intervals.append((float(points[:, 1].min()), float(points[:, 1].max())))
                half = min(min(-lo - lateral, hi + lateral) for lo, hi in intervals)
                width = 2 * half - .002
            else:
                width = self._compound_contact_width(anchor, rotation, lateral)
            if width is None:
                return close_angle
            if not .006 <= width <= .115:
                return close_angle
            faces, _, _ = self.pads.predicted_faces(self.data, width)
            measured = measure_reference(anchor, position, rotation, faces)
            if not self.pads.supports_arrest_patch(faces, measured["anchor_tcp_m"]):
                return close_angle
        except (ValueError, KeyError):
            return close_angle
        return min(close_angle, self.command_angle(width))

    def _adaptive_entry(self, position, rotation, open_angle, offset, policy):
        """Certify rigid-translation intervals using distance's Lipschitz bound.

        A midpoint clearance >= hard margin + half interval length certifies
        the whole interval. Only inconclusive intervals subdivide. A measured
        hard-margin violation remains a rejection; the limits also fail closed.
        """
        pending = [(float(offset), 0.)]
        checks = cells = 0
        minimum_width = float(offset)
        while pending:
            left, right = pending.pop()
            width = left - right
            midpoint = (left + right) / 2
            self.pose(position - midpoint * rotation[:, 0], rotation, open_angle)
            cells += 1
            uncertain = None
            for label, second in (("entry_target", self.target_geoms),
                                  ("entry_scene", self.scene)):
                result = self.clearance(self.gripper, second,
                                        policy.scene_margin_m + width / 2)
                checks += 1
                if result["ok"]:
                    continue
                if result.get("minimum_m", -1) < policy.scene_margin_m:
                    return dict(result, stage=label, checks=checks,
                                adaptive_entry=dict(cells=cells, reason="measured_below_margin"))
                uncertain = (label, result)
                break
            minimum_width = min(minimum_width, width)
            if uncertain is None:
                continue
            if width <= .00003125 or cells >= 4096:
                label, result = uncertain
                return dict(result, stage=label, checks=checks,
                            adaptive_entry=dict(cells=cells, reason="sampling_bound_unresolved",
                                                interval_width_m=width))
            # Stack order follows the physical entry direction.
            pending.extend(((midpoint, right), (left, midpoint)))
        return dict(ok=True, checks=checks,
                    adaptive_entry=dict(cells=cells, minimum_interval_width_m=minimum_width,
                                        reason="intervals_certified"))

    def sweep(self, position, rotation, open_angle, close_angle, offset, policy, *, target_stop_angle=None):
        checks = 0
        entry_report = None
        if policy.adaptive_entry_sweep:
            entry = self._adaptive_entry(position, rotation, open_angle, offset, policy)
            if not entry['ok']:
                return entry
            checks += entry['checks']
            entry_report = entry['adaptive_entry']
        else:
            # Linear entry: half a sample interval bounds unsampled translation.
            intervals = max(1, int(np.ceil(offset / policy.axial_step_m)))
            slack = offset / intervals / 2
            for distance in np.linspace(offset, 0.0, intervals + 1):
                self.pose(position - distance * rotation[:, 0], rotation, open_angle)
                for label, first, second, margin in [
                    (
                        "entry_target",
                        self.gripper,
                        self.target_geoms,
                        policy.scene_margin_m,
                    ),
                    ("entry_scene", self.gripper, self.scene, policy.scene_margin_m),
                ]:
                    result = self.clearance(first, second, margin + slack)
                    checks += 1
                    if not result["ok"]:
                        # Translation sampling adds a half-step safety bound. A
                        # clearance inside that bound but outside the actual hard
                        # margin is inconclusive, just like an angular sweep.
                        # Refine the path instead of rejecting a potentially safe
                        # entry; never reduce the required physical clearance.
                        if (result.get("minimum_m", -1) >= margin
                                and policy.axial_step_m > .00025):
                            refined = self.sweep(
                                position, rotation, open_angle, close_angle, offset,
                                replace(policy, axial_step_m=policy.axial_step_m / 2),
                                target_stop_angle=target_stop_angle,
                            )
                            refined["linear_refinement"] = True
                            return refined
                        return dict(result, stage=label, checks=checks)
        intervals = max(
            1,
            int(np.ceil(abs(close_angle - open_angle) / policy.closing_angle_step_rad)),
        )
        slack = self.speed_bound * abs(close_angle - open_angle) / intervals / 2
        target_stop = close_angle if target_stop_angle is None else target_stop_angle
        angles = np.unique(np.append(np.linspace(open_angle, close_angle, intervals + 1), target_stop))
        for angle in angles:
            self.pose(position, rotation, float(angle))
            for label, first, second, margin in [
                ("closing_rear", self.rear, self.target_geoms, policy.rear_margin_m),
                ("closing_scene", self.gripper, self.scene, policy.scene_margin_m),
            ]:
                if label == "closing_rear" and angle > target_stop + 1e-12:
                    continue
                result = self.clearance(first, second, margin + slack)
                checks += 1
                if not result["ok"]:
                    # A sample inside the inflated margin is inconclusive
                    # when its actual clearance still exceeds the hard margin.
                    # Refine the continuous-sweep bound before rejecting it.
                    if result.get("minimum_m", -1) >= margin and policy.closing_angle_step_rad > .0032:
                        refined = self.sweep(
                            position, rotation, open_angle, close_angle, offset,
                            replace(policy, closing_angle_step_rad=policy.closing_angle_step_rad / 2),
                            target_stop_angle=target_stop,
                        )
                        refined["angular_refinement"] = True
                        return refined
                    return dict(result, stage=label, checks=checks, adaptive_entry=entry_report,
                                closure_angle_rad=float(angle),
                                target_stop_angle_rad=float(target_stop))
        hardware = self._finger_hardware_sweep(position, rotation, open_angle, close_angle, policy)
        if not hardware["ok"]:
            return hardware
        return dict(
            finger_hardware=hardware,
            ok=True, checks=checks + hardware["checks"], adaptive_entry=entry_report, closing_speed_bound_m_per_rad=self.speed_bound,
            target_stop_angle_rad=float(target_stop), commanded_close_angle_rad=float(close_angle),
        )

    def _finger_hardware_sweep(self, position, rotation, open_angle, stop_angle, policy):
        """Certify hardware clearance before the first pad touches the target.

        A single pad can move the object. Holding its pose fixed beyond that
        first contact predicts fictitious rail penetration even for successful
        grasps. Runtime bilateral-contact QC handles the subsequent closure;
        the existing rear and scene sweeps remain unchanged.
        """
        if not len(self.finger_hardware):
            return dict(ok=True, checks=0)
        intervals = max(1, int(np.ceil(abs(stop_angle-open_angle) / policy.closing_angle_step_rad)))
        angles = np.linspace(open_angle, stop_angle, intervals+1)
        checks = 0

        # Use the same 1um numerical contact tolerance for pads and hardware.
        # Otherwise simultaneous pad/rail contact is falsely ordered as rail first.
        contact_tolerance = 1e-6

        def pad_contact(angle):
            nonlocal checks
            self.pose(position, rotation, float(angle))
            for group in self.pads.geom_groups.values():
                checks += 1
                if not self.clearance(np.asarray(group, dtype=int), self.target_geoms, contact_tolerance)["ok"]:
                    return True
            return False

        cutoff = stop_angle
        cutoff_kind = "commanded_close"
        for index, angle in enumerate(angles):
            if pad_contact(angle):
                lo = angles[max(0, index-1)]
                hi = angle
                # An earlier missed contact only lengthens the conservative
                # static sweep. The upper endpoint has measured pad contact.
                while hi-lo > 1e-7:
                    mid = (lo+hi)/2
                    if pad_contact(mid):
                        hi = mid
                    else:
                        lo = mid
                # Keep the last pose outside the common numerical contact
                # band; the bracket width is below 1e-7rad.
                cutoff = lo
                cutoff_kind = "first_pad_contact"
                break

        # Certify each entire angular interval with the kinematic speed bound.
        # Refine only unresolved intervals; a coarse positive clearance below
        # the motion bound is uncertainty, not evidence of hardware contact.
        intervals = max(1, int(np.ceil(abs(cutoff-open_angle) / policy.closing_angle_step_rad)))
        endpoints = np.linspace(open_angle, cutoff, intervals+1)
        pending = list(reversed(list(zip(endpoints[:-1], endpoints[1:]))))
        while pending:
            lo, hi = pending.pop()
            angle = (lo+hi)/2
            self.pose(position, rotation, float(angle))
            result = self.clearance(self.finger_hardware, self.target_geoms,
                                    contact_tolerance + self.speed_bound * abs(hi-lo)/2)
            checks += 1
            if result["ok"]:
                continue
            if result.get("minimum_m", -1) >= contact_tolerance and abs(hi-lo) > 1e-9 and checks < 16384:
                pending.extend([(angle, hi), (lo, angle)])
                continue
            return dict(result, stage="closing_finger_hardware", checks=checks,
                        closure_angle_rad=float(angle), pad_contact_cutoff_rad=float(cutoff),
                        cutoff_kind=cutoff_kind,
                        clearance_unresolved=bool(result.get("minimum_m", -1) >= contact_tolerance))
        return dict(ok=True, checks=checks, pad_contact_cutoff_rad=float(cutoff),
                    cutoff_kind=cutoff_kind)

    def resolve_region(self, region, rotation, open_width, close_width, offset, policy,
                       *, max_reference_depth_m=None, allow_height_reselection=False):
        """Recenter a rejected jaw opening using its actual opposing surfaces.

        The correction is perpendicular to entry: it cannot reduce insertion
        depth or move to a distant end of the object. Feasible regions and
        explicitly bounded contact regions remain unchanged.
        """
        def recenter(rejection):
            if (region.get("allowed_contact_extent") is not None
                    or region.get("lateral_centering")
                    or max_reference_depth_m is not None):
                raise ValueError(rejection)
            body_rotation = self.data.xmat[self.target].reshape(3, 3)
            anchor_local = np.asarray(region["anchor_local_m"])
            anchor = self.data.xpos[self.target] + body_rotation @ anchor_local
            triangles = self.triangles(anchor, rotation)
            sections = [clipped_section(triangles, z, -policy.region_half_length_m,
                                        policy.region_half_length_m) for z in (-.005, 0., .005)]
            centers = np.array([(p[:, 1].min() + p[:, 1].max()) / 2 for p in sections])
            shift = float(centers.mean())
            if not .0005 <= abs(shift) <= .04 or np.ptp(centers) > .004:
                raise ValueError(rejection)
            selected = make_region(region["target_prim_path"],
                                   {"id": region["candidate_id"]},
                                   anchor_local + body_rotation.T @ rotation[:, 1] * shift)
            selected["source"] = "opposing_surface_center"
            selected["lateral_centering"] = dict(
                source_region_id=region["id"], source_anchor_local_m=anchor_local.tolist(),
                shift_tcp_y_m=shift, rejection=rejection,
            )
            # Re-run every geometry, depth, entry and closure check at this point.
            return self.resolve(selected, rotation, open_width, close_width, offset, policy), selected

        def reselect_height(rejection):
            body_rotation = self.data.xmat[self.target].reshape(3, 3)
            if (not allow_height_reselection
                    or rejection != "asymmetric_or_nonuniform_contact_region"
                    or region.get("allowed_contact_extent") is not None
                    or region.get("height_reselection")
                    or max_reference_depth_m is not None
                    or float(rotation[:, 2] @ body_rotation[:, 2]) < np.cos(np.deg2rad(5.0))):
                raise ValueError(rejection)
            anchor_local = np.asarray(region["anchor_local_m"])
            attempts = []
            # Stay within 10 mm of the selected side-grasp region. Moving
            # along TCP z cannot manufacture additional axial insertion depth.
            for shift in (-.005, .005, -.010, .010):
                selected = make_region(region["target_prim_path"],
                                       {"id": region["candidate_id"]},
                                       anchor_local + body_rotation.T @ rotation[:, 2] * shift)
                try:
                    candidate = self.resolve(selected, rotation, open_width,
                                             close_width, offset, policy)
                except ValueError as exc:
                    attempts.append(dict(shift_tcp_z_m=shift, reason=str(exc)))
                    continue
                attempts.append(dict(shift_tcp_z_m=shift, status=candidate.get("status")))
                if candidate.get("status") != "resolved":
                    continue
                selected["source"] = "nearby_side_contact_region"
                selected["height_reselection"] = dict(
                    source_region_id=region["id"],
                    source_anchor_local_m=anchor_local.tolist(),
                    shift_tcp_z_m=shift, rejection=rejection, attempts=attempts,
                )
                return candidate, selected
            raise ValueError(rejection)

        try:
            result = self.resolve(region, rotation, open_width, close_width, offset,
                                  policy, max_reference_depth_m=max_reference_depth_m)
        except ValueError as exc:
            if str(exc) not in {"region_not_between_opposing_surfaces",
                                "asymmetric_or_nonuniform_contact_region"}:
                raise
            try:
                result, region = recenter(str(exc))
            except ValueError:
                if not allow_height_reselection:
                    raise
                result, region = reselect_height(str(exc))
        else:
            # Hollow compounds can pass the outer-width test while their two
            # walls cannot support the same symmetric jaw gap at this anchor.
            # Try the measured lateral center only when every depth failed the
            # rear/target sweep without a certified contact stop. Never fill a
            # compound's gaps or skip scene/entry checks to manufacture a stop.
            attempts = result.get("attempts", [])
            close_angle = self.command_angle(close_width)
            if (result.get("status") == "infeasible" and len(self.target_geoms) > 1
                    and attempts and all(
                        a["validation"].get("stage") == "closing_rear"
                        and a["validation"].get("target_stop_angle_rad") == close_angle
                        for a in attempts)):
                try:
                    centered, selected = recenter("compound_opposing_contact_not_centered")
                except ValueError:
                    pass
                else:
                    if centered.get("status") == "resolved":
                        result, region = centered, selected
        if region.get("lateral_centering"):
            result["lateral_centering"] = deepcopy(region["lateral_centering"])
        if region.get("height_reselection"):
            result["height_reselection"] = deepcopy(region["height_reselection"])
        return result, region

    def resolve(self, region, rotation, open_width, close_width, offset, policy,
                *, max_reference_depth_m=None):
        anchor = self.data.xpos[self.target] + self.data.xmat[self.target].reshape(
            3, 3
        ) @ np.asarray(region["anchor_local_m"])
        cache = (
            region["id"],
            self.scene_signature,
            tuple(np.asarray(rotation).ravel()),
            open_width,
            close_width,
            offset,
            policy,
            max_reference_depth_m,
        )
        if cache in self.solutions:
            return deepcopy(self.solutions[cache])
        upright_side = float(
            rotation[:, 2] @ self.data.xmat[self.target].reshape(3, 3)[:, 2]
        ) >= np.cos(np.deg2rad(5.0))
        geometry = region_geometry(self.triangles(anchor, rotation), policy,
                                   upright_side=upright_side)
        faces, _, _ = self.pads.predicted_faces(self.data, geometry["contact_width_m"])
        reference = measure_reference(anchor, anchor, rotation, faces)
        front = min(s["front_x_m"] for s in reference["sides"].values())
        length = min(
            s["front_x_m"] - s["rear_x_m"] for s in reference["sides"].values()
        )
        target = min(
            policy.target_pad_fraction * length,
            policy.object_span_fraction * geometry["axial_span_m"],
        )
        minimum = min(policy.minimum_pad_fraction * length, target)
        centerline = geometry.get("curved_side_centerline") or geometry.get("tapered_side_support")
        if centerline is not None:
            minimum = max(minimum, centerline["required_reference_depth_m"])
            target = max(target, minimum)
        baseline_depth = front - 0.043
        choices = [max(target, baseline_depth)]
        if policy.preferred_depth_reserve_m > 0:
            # Stay within half the usable pad and local axial span. Existing
            # centerline floors may exceed this cap, so never displace their
            # original proposal. Every added depth still needs the full sweep.
            cap = min(0.5 * length, 0.5 * geometry['axial_span_m'])
            preferred = min(choices[0] + policy.preferred_depth_reserve_m, cap)
            if preferred > choices[0]:
                if policy.preferred_depth_intermediate_search:
                    # Try the unsearched interval before falling back to the
                    # original depth. Each point uses the same full sweep;
                    # collision feasibility is not assumed monotonic.
                    count = min(8, max(0, int(np.ceil(
                        (preferred - choices[0]) / policy.axial_step_m
                    )) - 1))
                    intermediate = np.linspace(preferred, choices[0], count + 2)[1:-1]
                    choices[:0] = [preferred, *intermediate]
                else:
                    choices.insert(0, preferred)
        choices.extend(
            np.arange(target - policy.axial_step_m, minimum, -policy.axial_step_m)
        )
        choices.append(minimum)
        if max_reference_depth_m is not None:
            choices = [depth for depth in choices
                       if depth <= max_reference_depth_m + 1e-9]
        open_angle = self.command_angle(open_width)
        close_angle = self.command_angle(close_width)
        attempts = []
        result = dict(
            version=VERSION,
            status="infeasible",
            region_id=region["id"],
            anchor_world_m=anchor.tolist(),
            rotation_world=np.asarray(rotation).tolist(),
            open_angle_rad=float(open_angle),
            close_angle_rad=float(close_angle),
            policy=asdict(policy),
            geometry=geometry,
            minimum_depth_m=minimum,
            target_depth_m=target,
            baseline_reference_depth_m=baseline_depth,
            max_reference_depth_m=max_reference_depth_m,
        )
        for desired in dict.fromkeys(float(x) for x in choices):
            position = anchor - (front - desired) * rotation[:, 0]
            # Keep the original pregrasp point or retreat farther; moving the
            # endpoint must not pull the pregrasp inside the selected object.
            retreat = max(offset, offset + desired - baseline_depth)
            validation = self.sweep(
                position, rotation, open_angle, close_angle, retreat, policy,
                target_stop_angle=self.target_arrest_angle(region, position, rotation, close_angle),
            )
            attempts.append(dict(depth_m=desired, position_world_m=position.tolist(),
                                 pregrasp_offset_m=float(retreat), validation=validation))
            if validation["ok"]:
                result.update(
                    status="resolved",
                    position_world_m=position.tolist(),
                    rotation_world=np.asarray(rotation).tolist(),
                    region_rotation_local=(
                        self.data.xmat[self.target].reshape(3, 3).T @ rotation
                    ).tolist(),
                    tcp_local_m=(
                        (position - self.data.xpos[self.target])
                        @ self.data.xmat[self.target].reshape(3, 3)
                    ).tolist(),
                    reference_depth_m=desired,
                    axial_advance_m=desired - baseline_depth,
                    tcp_offset_m=front - desired,
                    pregrasp_offset_m=retreat,
                    approach_width_command_m=open_width,
                    close_width_command_m=close_width,
                    contact_width_m=geometry["contact_width_m"],
                )
                break
        result["attempts"] = attempts
        if len(self.solutions) > 64:
            self.solutions.clear()
        self.solutions[cache] = deepcopy(result)
        return result


def _resolve_entry(planner, info, rotation, *, observation=None, commit=False,
                   max_reference_depth_m=None):
    """One entry point used by reachability and execution; no preview mutations."""
    from long_horizon_vla.solver import matrix_to_quat

    from .overhead_grasp import prepare_entry

    env = planner.env or info.get("env")
    task = env.task
    sim = env._require_simulator()
    model, data = sim.model._model, sim.data._data
    region = ensure_region(info)
    geometry = getattr(planner, "_grasp_resolution_geometry", None)
    if geometry is None or geometry.model is not model:
        geometry = GraspGeometry(model, info["robot_prim_path"])
        planner._grasp_resolution_geometry = geometry
    geometry.sync(data, region["target_prim_path"])
    target = geometry.data.xpos[geometry.target] + geometry.data.xmat[
        geometry.target
    ].reshape(3, 3) @ np.asarray(region["anchor_local_m"])
    # The existing angle guard writes diagnostics; isolate its preview task.
    preview = copy(planner)
    preview.env = copy(env)
    preview.env.task = copy(task)
    preview.env.task.task_info = dict(task.task_info)
    local = dict(info)
    local["env"] = preview.env
    local["target_grasp_tcp_depth"] = 0.043
    preview._active_gripper_approach_width = float(
        planner.config.gripper_approach_width
    )
    preview._active_gripper_close_width = planner._compute_gripper_close_width(info)
    offset, _ = preview._effective_pregrasp_offset(local, tcp_x_world=rotation[:, 0])
    if observation is None:
        observation = {"snapshot": env.get_snapshot()}
    guarded = prepare_entry(
        preview, observation, local, target, rotation, 0.043, offset
    )
    if preview._planning_failed:
        raise ValueError("overhead_angle_resolution_failed")
    original_angle_report = dict(local.get("overhead_grasp_angle", {}))
    for _ in range(3):
        result, region = geometry.resolve_region(
            region,
            guarded,
            preview._active_gripper_approach_width,
            preview._active_gripper_close_width,
            offset,
            DepthPolicy(preferred_depth_reserve_m=getattr(
                planner.config, 'grasp_preferred_depth_reserve_m', 0.0),
                preferred_depth_intermediate_search=bool(getattr(
                    planner.config, 'grasp_preferred_depth_intermediate_search', False)),
                adaptive_entry_sweep=bool(getattr(planner.config, 'grasp_adaptive_entry_sweep', False))),
            max_reference_depth_m=max_reference_depth_m,
            allow_height_reselection=bool(getattr(
                planner.config, "grasp_region_height_reselection_enabled", False)),
        )
        if result["status"] != "resolved":
            break
        target = geometry.data.xpos[geometry.target] + geometry.data.xmat[
            geometry.target
        ].reshape(3, 3) @ np.asarray(region["anchor_local_m"])
        checked = prepare_entry(
            preview,
            observation,
            local,
            target,
            guarded,
            result["tcp_offset_m"],
            result["pregrasp_offset_m"],
        )
        if preview._planning_failed:
            raise ValueError("overhead_angle_resolution_failed")
        if np.allclose(checked, guarded, atol=1e-9):
            break
        guarded = checked
    else:
        raise ValueError("angle_depth_resolution_did_not_converge")
    angle_report = dict(local.get("overhead_grasp_angle", {}))
    angle_report["adjusted"] = bool(
        angle_report.get("adjusted") or original_angle_report.get("adjusted")
    )
    if "original_angle_deg" in original_angle_report:
        angle_report["original_angle_deg"] = original_angle_report["original_angle_deg"]
    updates = {KEY: result, "grasp_region": region}
    if region.get("lateral_centering") or region.get("height_reselection"):
        updates["target_grasp_point_local_offset"] = list(region["anchor_local_m"])
    if result["status"] == "resolved":
        updates.update(
            target_pos=target.tolist(),
            target_grasp_quat_xyzw=list(matrix_to_quat(guarded)),
            target_grasp_tcp_depth=result["tcp_offset_m"],
            target_grasp_nominal_tcp_local_offset=result["tcp_local_m"],
            target_gripper_width=result["contact_width_m"],
            overhead_grasp_angle=angle_report,
        )
    info.update(updates)
    if commit:
        planner._update_runtime_info(info, updates)
    if result["status"] != "resolved":
        # Where the deepest-first attempts stopped (consumers match the prefix):
        # the sweep stage and the geometry it met, e.g. entry_scene against a
        # neighbouring object versus closing_rear against the target.
        last = (result.get("attempts") or [{}])[-1].get("validation") or {}
        pair = last.get("pair") or [None, None]
        raise ValueError(f"grasp_depth:infeasible_selected_region:{last.get('stage')}:{pair[-1]}")
    return (
        np.asarray(result["position_world_m"]),
        np.asarray(result["rotation_world"]),
        float(result["pregrasp_offset_m"]),
    )


def resolve_entry(planner, info, rotation, *, observation=None, commit=False,
                  max_reference_depth_m=None):
    """Invalidate old results, including when a new candidate has unknown geometry."""
    info.pop(KEY, None)
    try:
        return _resolve_entry(
            planner, info, rotation, observation=observation, commit=commit,
            max_reference_depth_m=max_reference_depth_m,
        )
    except (ValueError, RuntimeError, KeyError, TypeError) as exc:
        info.setdefault(
            KEY, dict(version=VERSION, status="unknown_geometry", reason=str(exc))
        )
        if commit:
            planner._update_runtime_info(info, {KEY: info[KEY]})
        raise


def shallower_fk_depth_hint(planner, info, position, quat, *, deadline=None):
    """Screen shallower depths with realized FK before another expensive IK.

    Translation preserves the current IK residual relative to the requested pose.
    This is only a proposal: a new IK trajectory and its full validation must run
    before accepting it. The original minimum depth and closure policy apply.
    """
    from long_horizon_vla.solver import quat_to_matrix

    result = info[KEY]
    region = info["grasp_region"]
    geometry = planner._grasp_resolution_geometry
    sim = (planner.env or info["env"])._require_simulator()
    geometry.sync(sim.data._data, region["target_prim_path"])
    rotation = quat_to_matrix(np.asarray(quat))
    expected = geometry.data.xmat[geometry.target].reshape(3, 3) @ np.asarray(
        result["region_rotation_local"])
    policy = DepthPolicy(**result["policy"])
    current = float(result["reference_depth_m"])
    minimum = float(result["minimum_depth_m"])
    step = float(policy.axial_step_m)
    if not all(np.isfinite(v) for v in (current, minimum, step)) or step <= 0:
        raise ValueError("invalid_grasp_depth_search_interval")
    attempts = []
    debug = dict(attempts=attempts, proposal_only=True)
    info["grasp_depth_fk_search"] = debug
    candidate = current
    while candidate > minimum + 1e-9:
        if deadline is not None and time.monotonic() >= deadline:
            debug["stop_reason"] = "deadline"
            return None
        candidate = max(minimum, candidate - step)
        translated = np.asarray(position) - (current - candidate) * expected[:, 0]
        close_angle = geometry.command_angle(result["close_width_command_m"])
        validation = geometry.sweep(
            translated, rotation,
            geometry.command_angle(result["approach_width_command_m"]),
            close_angle, 0.0, policy,
            target_stop_angle=geometry.target_arrest_angle(
                region, translated, rotation, close_angle),
        )
        attempts.append(dict(depth_m=candidate, validation=validation))
        if validation["ok"]:
            debug.update(stop_reason="proposal_found", proposed_depth_m=candidate)
            return candidate
    debug["stop_reason"] = "no_feasible_translation"
    return None


def validate_resolved_pose(planner, info, position, quat, *, require_depth=True):
    """Reject preview/command FK that loses the minimum geometry depth."""
    from long_horizon_vla.solver import quat_to_matrix

    result = info[KEY]
    region = info["grasp_region"]
    geometry = planner._grasp_resolution_geometry
    sim = (planner.env or info["env"])._require_simulator()
    geometry.sync(sim.data._data, region["target_prim_path"])
    rotation = quat_to_matrix(np.asarray(quat))
    position = np.asarray(position)
    expected_rotation = geometry.data.xmat[geometry.target].reshape(3, 3) @ np.asarray(
        result["region_rotation_local"]
    )
    angle = float(np.degrees(np.arccos(np.clip(
        (np.trace(expected_rotation.T @ rotation) - 1) / 2, -1, 1
    ))))
    result["command_fk_angle_error_deg"] = angle
    if not np.isfinite(angle) or angle > 8.0:
        raise ValueError("FK_orientation_out_of_tolerance")
    anchor = geometry.data.xpos[geometry.target] + geometry.data.xmat[
        geometry.target
    ].reshape(3, 3) @ np.asarray(region["anchor_local_m"])
    faces, _, _ = geometry.pads.predicted_faces(
        geometry.data, result["contact_width_m"]
    )
    measured = None
    try:
        measured = measure_reference(anchor, position, rotation, faces)
    except ValueError:
        if require_depth:
            raise
    if require_depth and measured["reference_depth_m"] < result["minimum_depth_m"] - 0.002:
        raise ValueError("FK_reference_depth_below_minimum")
    # Check the realized terminal pose against the same closure sweep. Existing
    # full arm/path collision checks remain responsible for the approach path.
    open_angle = geometry.command_angle(result["approach_width_command_m"])
    close_angle = geometry.command_angle(result["close_width_command_m"])
    validation = geometry.sweep(
        position,
        rotation,
        open_angle,
        close_angle,
        0.0,
        DepthPolicy(**result["policy"]),
        target_stop_angle=geometry.target_arrest_angle(region, position, rotation, close_angle),
    )
    info[KEY] = dict(
        result,
        command_fk_reference_depth_m=None if measured is None else measured["reference_depth_m"],
        command_fk_depth_required=require_depth,
        command_fk_sweep=validation,
    )
    if not validation["ok"]:
        raise ValueError("FK_" + validation["stage"])


def validate_commands(planner, info, commands, start_q, base_pose):
    # A failed/new closure must never reuse an earlier candidate's attachment.
    info[KEY].pop("validated_closure_fk", None)
    q = np.asarray(start_q).copy()
    last = None
    for command in commands:
        if command.metadata.get("phase") == "gripper_close":
            break
        q = planner._command_joint_vector(q, command, info["robot_prim_path"])
        if command.metadata.get("phase") in {"grasp", "grasp_settle"}:
            last = q.copy()
    if last is None:
        raise ValueError("missing_preclose_commands")
    position, quat = planner._tcp_helper._tcp_world_pose(base_pose, last)
    try:
        validate_resolved_pose(planner, info, position, quat)
        from long_horizon_vla.solver import quat_to_matrix
        info[KEY]["validated_closure_fk"] = dict(
            position_world_m=np.asarray(position, dtype=float).tolist(),
            rotation_world=quat_to_matrix(np.asarray(quat)).tolist(),
            source="validated_preclose_command_joint_vector",
        )
    finally:
        planner._update_runtime_info(info, {KEY: info[KEY]})
