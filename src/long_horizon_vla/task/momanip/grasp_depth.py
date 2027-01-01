"""Shared, observe-only grasp depth in metres, measured from inner pad fronts.

The reference is an object-local anchor frozen before legacy axial refinement.
This module never edits commands, live qpos, acceptance flags or target poses.
A measured reference depth is NOT a certificate of object coverage or stability.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque

import numpy as np

REGION_KEY = "grasp_region"
REPORT_KEY = "grasp_depth_observation"
VERSION = "inner_pad_reference_v1"
# Authored legacy DESC collision pad, excluding its separate zero-friction tip,
# back and bracket boxes. Unknown assets must not inherit this calibration.
PAD_HALF_SIZE = np.array([0.0279721, 0.00148228, 0.0105075])
PAD_POSITION = np.array([0.0333483, 0.00459621, -0.00030523])
EDGE_TRIM_M = 0.001
STABLE_WINDOW_S = 0.15
MAX_SAMPLE_GAP_S = 0.12


def _vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError("invalid_position")
    return result


def _rotation(value):
    result = np.asarray(value, dtype=float)
    if (
        result.shape != (3, 3)
        or not np.all(np.isfinite(result))
        or not np.allclose(result.T @ result, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(result), 1.0, atol=1e-5)
    ):
        raise ValueError("invalid_rotation")
    return result


def make_region(target_prim, candidate, anchor_local):
    """A selected point is supported now; allowed contact extent is still unknown."""
    anchor = _vector(anchor_local).tolist()
    identity = [str(target_prim), str((candidate or {}).get("id")), anchor]
    return dict(
        id=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20],
        target_prim_path=str(target_prim),
        candidate_id=(candidate or {}).get("id"),
        anchor_local_m=anchor,
        source="selected_grasp_point_before_axial_refinement",
        allowed_contact_extent=None,
    )


def ensure_region(info):
    existing = info.get(REGION_KEY)
    candidate = info.get("selected_grasp_candidate") or {}
    if (
        isinstance(existing, dict)
        and existing.get("target_prim_path") == info.get("target_prim_path")
        and existing.get("candidate_id") == candidate.get("id")
    ):
        return existing
    # An old refined snapshot has already moved the legacy local point. Do not
    # relabel it as the original anchor if no frozen region survived the copy.
    if (info.get("grasp_forward_refinement") or {}).get("status") == "applied":
        raise ValueError("missing_pre_refinement_anchor")
    return make_region(
        info["target_prim_path"], candidate, info["target_grasp_point_local_offset"]
    )


def section_x_bounds(corners, z):
    """Intersect the usable pad face with the anchor's TCP-z plane."""
    corners = np.asarray(corners, dtype=float)
    if (
        corners.ndim != 2 or corners.shape[1] != 3 or len(corners) < 3
        or not np.all(np.isfinite(corners))
        or not np.isfinite(z)
    ):
        raise ValueError("invalid_pad_face")
    points = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        if abs(a[2] - z) < 1e-9:
            points.append(a)
        dz = b[2] - a[2]
        if abs(dz) > 1e-10:
            t = (z - a[2]) / dz
            if 0 <= t <= 1:
                points.append(a + t * (b - a))
    if not points:
        raise ValueError("anchor_height_outside_usable_pad")
    x = np.asarray(points)[:, 0]
    if np.ptp(x) < 1e-6:
        raise ValueError("degenerate_pad_section")
    return float(x.min()), float(x.max())


def measure_reference(anchor_world, tcp_position, tcp_rotation, pad_faces_tcp):
    anchor = (_vector(anchor_world) - _vector(tcp_position)) @ _rotation(tcp_rotation)
    sides = {}
    for side in ("left", "right"):
        rear, front = section_x_bounds(pad_faces_tcp[side], anchor[2])
        sides[side] = dict(
            front_x_m=front, rear_x_m=rear, reference_depth_m=float(front - anchor[0])
        )
    return dict(
        status="measured",
        anchor_tcp_m=anchor.tolist(),
        sides=sides,
        reference_depth_m=min(s["reference_depth_m"] for s in sides.values()),
        quality_status="not_evaluated",
    )


def _body_id(model, name):
    import mujoco

    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if result < 0:
        raise ValueError("missing_body:" + name)
    return result


def _descendant(model, body, root):
    while body:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return False


class LegacyDescPads:
    """Identify authored friction pads, including anonymous transform children.

    Reads every passive finger joint through MuJoCo's actual body transforms.
    The opposing inner face is chosen geometrically, not from contact normals.
    """

    geometry_name = "legacy_desc_authored_friction_box_inner_faces"

    def __init__(self, model, robot_prim="/World/robot"):
        import mujoco

        self.model = model
        self.prefix = robot_prim.rstrip("/") + "/" if robot_prim else ""
        self.tcp = _body_id(model, self.prefix + "right_gripper_tcp_link")
        self.geoms = {}
        self.joints = {}
        for side, letter in [("left", "l"), ("right", "r")]:
            root = _body_id(model, self.prefix + f"right_gripper_{letter}_finger_link")
            candidates = [
                g
                for g in range(model.ngeom)
                if _descendant(model, int(model.geom_bodyid[g]), root)
                and int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_BOX)
                and (model.geom_contype[g] or model.geom_conaffinity[g])
                and model.geom_friction[g, 0] > 0.5
                and np.allclose(model.geom_size[g], PAD_HALF_SIZE, atol=1e-7, rtol=0)
                and np.allclose(model.geom_pos[g], PAD_POSITION, atol=1e-7, rtol=0)
            ]
            if len(candidates) != 1:
                raise ValueError("unknown_inner_pad_geometry:" + side)
            self.geoms[side] = candidates[0]
        self.geom_groups = {side: (geom,) for side, geom in self.geoms.items()}
        self._init_joints()

    def _init_joints(self, master_suffix="r_knuckle_joint"):
        import mujoco

        model = self.model
        for suffix, scale in [
            ("r_knuckle", 1),
            ("l_knuckle", 1),
            ("l_inner_knuckle", 1),
            ("r_inner_knuckle", -1),
            ("l_finger", -1),
            ("r_finger", 1),
        ]:
            joint = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                self.prefix + "right_gripper_" + (
                    master_suffix if suffix == "r_knuckle" else suffix + "_joint"
                ),
            )
            if joint < 0:
                raise ValueError("unknown_finger_kinematics")
            self.joints[suffix] = (int(model.jnt_qposadr[joint]), scale)

    def faces(self, data):
        tcp_p = np.array(data.xpos[self.tcp])
        tcp_r = np.array(data.xmat[self.tcp]).reshape(3, 3)
        faces, details = {}, {}
        for side, geom in self.geoms.items():
            opposite = self.geoms["right" if side == "left" else "left"]
            rotation = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
            toward_other = data.geom_xpos[opposite] - data.geom_xpos[geom]
            sign = 1 if rotation[:, 1] @ toward_other > 0 else -1
            normal = sign * rotation[:, 1]
            if abs(normal @ tcp_r[:, 1]) < 0.95:
                raise ValueError("pad_not_aligned_with_opening_axis")
            size = self.model.geom_size[geom]
            # Exclude edges by 1 mm; this margin is not a depth quality threshold.
            x, z = size[0] - EDGE_TRIM_M, size[2] - EDGE_TRIM_M
            local = np.array(
                [
                    [-x, sign * size[1], -z],
                    [x, sign * size[1], -z],
                    [x, sign * size[1], z],
                    [-x, sign * size[1], z],
                ]
            )
            world = local @ rotation.T + data.geom_xpos[geom]
            faces[side] = (world - tcp_p) @ tcp_r
            details[side] = dict(
                geom=geom,
                sign=sign,
                normal=normal,
                center=data.geom_xpos[geom] + sign * size[1] * rotation[:, 1],
            )
        width = abs(
            float(
                (details["left"]["center"] - details["right"]["center"]) @ tcp_r[:, 1]
            )
        )
        return faces, details, width

    def predicted_faces(self, data, width):
        import mujoco
        from scipy.optimize import brentq

        if not np.isfinite(width) or not 0.0 < width <= 0.125:
            raise ValueError("missing_or_unsupported_contact_width")
        from long_horizon_vla.common.mujoco_kinematics import KinematicsWorkspace
        if not hasattr(self, "_prediction_kinematics"):
            self._prediction_kinematics = KinematicsWorkspace(self.model)
        scratch = self._prediction_kinematics.data
        scratch.mocap_pos[:] = data.mocap_pos
        scratch.mocap_quat[:] = data.mocap_quat
        scratch.qpos[:] = data.qpos

        def at_angle(angle):
            for address, scale in self.joints.values():
                scratch.qpos[address] = angle * scale
            self._prediction_kinematics.forward()
            return self.faces(scratch)

        # The historical width conversion uses theoretical tips. Their spacing
        # differs from the authored pad gap by ~4.85 mm; invert the actual gap.
        try:
            angle = brentq(
                lambda angle: at_angle(angle)[2] - width, 0.0, 1.703, xtol=1e-10
            )
        except ValueError as exc:
            raise ValueError("contact_width_outside_calibrated_pad_range") from exc
        return at_angle(angle)

    def supports_arrest_patch(self, faces, anchor_tcp):
        """Preserve the legacy 10 mm high jaw-stop certificate."""
        x, _, z = anchor_tcp
        for face in faces.values():
            for height in (z - .005, z + .005):
                rear, front = section_x_bounds(face, height)
                if min(front - x, x - rear) < .002:
                    return False
        return True

    def contacts(self, data, target_body, faces, details):
        """Actual solver contacts on inner faces, with usable interior tagged.

        Normal alignment is unsigned: we do not depend on the wrapper's normal
        sign convention. Position on the inward face excludes back/tip contacts.
        """
        import mujoco

        result = {side: [] for side in self.geoms}
        rear_contacts = 0
        tcp_p, tcp_r = data.xpos[self.tcp], data.xmat[self.tcp].reshape(3, 3)
        for index, c in enumerate(data.contact[: data.ncon]):
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            t1 = _descendant(self.model, int(self.model.geom_bodyid[g1]), target_body)
            t2 = _descendant(self.model, int(self.model.geom_bodyid[g2]), target_body)
            if t1 == t2:
                continue
            finger_geom = g2 if t1 else g1
            side = next((s for s, gs in self.geom_groups.items() if finger_geom in gs), None)
            if side is None:
                body = int(self.model.geom_bodyid[finger_geom])
                while body and not self.model.body(body).name:
                    body = int(self.model.body_parentid[body])
                name = self.model.body(body).name or ""
                if name.startswith(
                    self.prefix + "right_gripper_"
                ) and not name.endswith(("_l_finger_link", "_r_finger_link")):
                    rear_contacts += 1
                continue
            geom = finger_geom
            p = (c.pos - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
            size = self.model.geom_size[geom]
            if (
                abs(p[0]) > size[0] + 0.001
                or abs(p[2]) > size[2] + 0.001
                or abs(p[1] - details[side]["sign"] * size[1]) > 0.002
                or abs(c.frame[:3] @ details[side]["normal"]) < 0.8
                or c.dist > 0.001
                or c.efc_address < 0
            ):
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, index, force)
            if force[0] <= 1e-6:
                continue
            local = (c.pos - tcp_p) @ tcp_r
            # Box contact manifolds may be represented only by edge vertices.
            # Retain these as boundary evidence, without certifying pad coverage.
            interior = bool(
                abs(p[0]) <= size[0] - EDGE_TRIM_M
                and abs(p[2]) <= size[2] - EDGE_TRIM_M
            )
            try:
                _, front = section_x_bounds(faces[side], local[2])
                contact_depth = float(front - local[0])
            except ValueError:
                contact_depth = None
            result[side].append(
                dict(
                    **({"pad_geom_id": geom} if len(self.geom_groups[side]) > 1 else {}),
                    position_world_m=c.pos.tolist(),
                    depth_m=contact_depth,
                    usable_pad_interior=interior,
                    distance_m=float(c.dist),
                    normal_force_n=float(force[0]),
                )
            )
        return dict(
            inner_pad_contacts=result,
            bilateral_inner_pad_contact=all(result.values()),
            bilateral_usable_pad_interior_contact=all(
                any(p["usable_pad_interior"] for p in points)
                for points in result.values()
            ),
            rear_target_contact_count=rear_contacts,
            contact_region_membership="unknown",
            contact_area="not_measured",
        )


class G1DescPads(LegacyDescPads):
    """The G1 GE101 two-box stepped friction face, using authored geometry.

    Verify both boxes rather than extending the old rectangular pad calibration.
    The face outline preserves the narrow front section and trims only the
    external boundary; the seam between the two authored boxes is not an edge.
    """

    geometry_name = "g1_ge101_authored_stepped_friction_faces"

    def supports_arrest_patch(self, faces, anchor_tcp):
        """Certify support inside the actual, edge-trimmed stepped faces.

        The front pad is only 7.62 mm high before the 1 mm edge trim. A
        legacy 10 mm high pad certificate can never fit there. Require a
        continuous 4 x 4 mm pad patch instead; the resolver still certifies
        opposing solid object material over its original 2 x 10 mm patch.
        Their intersection is at least 2 x 4 mm, larger than execution's
        2 x 2 mm support minimum. No contact or clearance rule is bypassed.
        """
        from shapely.geometry import Polygon, box

        x, _, z = anchor_tcp
        patch = box(x - .002, z - .002, x + .002, z + .002)
        return all(Polygon(np.asarray(face)[:, [0, 2]]).covers(patch)
                   for face in faces.values())

    def __init__(self, model, robot_prim="/World/robot"):
        import mujoco
        from shapely.geometry import box
        from shapely.ops import unary_union

        self.model = model
        self.prefix = robot_prim.rstrip("/") + "/" if robot_prim else ""
        self.tcp = _body_id(model, self.prefix + "right_gripper_tcp_link")
        self.geoms, self.geom_groups, self.joints, self.outlines = {}, {}, {}, {}
        sizes = ([0.0125, 0.0015, 0.01015], [0.0159155, 0.0015, 0.00381185])
        for side, letter, y_sign in [("left", "l", 1), ("right", "r", -1)]:
            root = _body_id(model, self.prefix + f"right_gripper_{letter}_finger_link")
            candidates = [g for g in range(model.ngeom)
                          if _descendant(model, int(model.geom_bodyid[g]), root)
                          and (model.geom_contype[g] or model.geom_conaffinity[g])
                          and model.geom_friction[g, 0] > 0.5]
            if len(candidates) != 2:
                raise ValueError("unknown_g1_inner_pad_geometry:" + side)
            candidates.sort(key=lambda g: model.geom_pos[g, 0])
            rectangles = []
            for index, geom in enumerate(candidates):
                pos = np.array([(.0185, .0469155)[index], y_sign * .0046, 0.0])
                if (int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_BOX)
                        or int(model.geom_bodyid[geom]) != root
                        or not np.allclose(model.geom_size[geom], sizes[index], atol=1e-7, rtol=0)
                        or not np.allclose(model.geom_pos[geom], pos, atol=1e-7, rtol=0)
                        or not np.allclose(np.abs(model.geom_quat[geom]), [1, 0, 0, 0], atol=1e-7, rtol=0)):
                    raise ValueError("unknown_g1_inner_pad_geometry:" + side)
                size = model.geom_size[geom]
                rectangles.append(box(*np.round([
                    pos[0]-size[0], pos[2]-size[2],
                    pos[0]+size[0], pos[2]+size[2]], 12)))
            outline = unary_union(rectangles).buffer(-EDGE_TRIM_M, join_style=2)
            if outline.geom_type != "Polygon" or outline.is_empty or outline.interiors:
                raise ValueError("invalid_g1_inner_pad_outline:" + side)
            self.outlines[side] = np.asarray(outline.exterior.coords)[:-1]
            self.geoms[side] = candidates[0]
            self.geom_groups[side] = tuple(candidates)
        self._init_joints(master_suffix="joint")

    def faces(self, data):
        faces, details, width = super().faces(data)
        tcp_p = np.asarray(data.xpos[self.tcp])
        tcp_r = np.asarray(data.xmat[self.tcp]).reshape(3, 3)
        for side, geom in self.geoms.items():
            outline = self.outlines[side]
            body = int(self.model.geom_bodyid[geom])
            y = self.model.geom_pos[geom, 1] + details[side]["sign"] * self.model.geom_size[geom, 1]
            local = np.column_stack((outline[:, 0], np.full(len(outline), y), outline[:, 1]))
            world = local @ np.asarray(data.xmat[body]).reshape(3, 3).T + data.xpos[body]
            faces[side] = (world - tcp_p) @ tcp_r
        return faces, details, width


def make_inner_pads(model, robot_prim="/World/robot"):
    """Dispatch only to an explicitly verified authored pad layout."""
    import mujoco

    prefix = robot_prim.rstrip("/") + "/" if robot_prim else ""
    master = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + "right_gripper_joint")
    return G1DescPads(model, robot_prim) if master >= 0 else LegacyDescPads(model, robot_prim)


class RearBounds:
    """Current-pose rear/target mesh bounding boxes, conservative gap only.

    A negative bound is inconclusive, not a measured penetration. This is not
    the closing sweep certificate required by the future depth resolver.
    """

    def __init__(self, model, data, pads, target_body):
        from .grasp_insertion import _mesh_points

        self.boxes = {}
        self.rear, self.target = [], []
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        fingers = [
            _body_id(model, pads.prefix + f"right_gripper_{s}_finger_link")
            for s in ("l", "r")
        ]
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if _descendant(model, body, target_body):
                self.target.append(geom)
            elif any(_descendant(model, body, finger) for finger in fingers):
                continue
            else:
                ancestor = body
                while ancestor and not model.body(ancestor).name:
                    ancestor = int(model.body_parentid[ancestor])
                if not (model.body(ancestor).name or "").startswith(
                    pads.prefix + "right_gripper_"
                ):
                    continue
                self.rear.append(geom)
            rotation = data.geom_xmat[geom].reshape(3, 3)
            local = (_mesh_points(model, data, geom) - data.geom_xpos[geom]) @ rotation
            lo, hi = local.min(axis=0), local.max(axis=0)
            self.boxes[geom] = (lo + hi) / 2 + signs * (hi - lo) / 2
        if not self.target or not self.rear:
            raise ValueError("missing_rear_or_target_bounds")

    def measure(self, data, tcp):
        position, rotation = data.xpos[tcp], data.xmat[tcp].reshape(3, 3)

        def points(geom):
            world = (
                self.boxes[geom] @ data.geom_xmat[geom].reshape(3, 3).T
                + data.geom_xpos[geom]
            )
            return (world - position) @ rotation

        target = np.concatenate([points(g) for g in self.target])
        lo, hi = target.min(axis=0), target.max(axis=0)
        gaps = []
        for geom in self.rear:
            rear = points(geom)
            gaps.append(
                float(np.max(np.maximum(lo - rear.max(axis=0), rear.min(axis=0) - hi)))
            )
        return dict(
            status="measured_bound",
            gap_lower_bound_m=min(gaps),
            scope="current_pose_mesh_boxes_not_closing_sweep",
            negative_bound_means="inconclusive",
        )


def _new_report(region):
    return dict(
        version=VERSION,
        mode="observe",
        region_id=region["id"],
        geometry="legacy_desc_authored_friction_box_inner_faces",
        pad_edge_trim_m=EDGE_TRIM_M,
        quality_status="not_evaluated",
        stable_window_s=STABLE_WINDOW_S,
    )


def observation_enabled(task):
    return bool(
        getattr(getattr(task, "config", None), "grasp_depth_observation_enabled", True)
    )


def observe_plan(planner, info):
    """Run after final orientation/refinement; reports an IK goal, not FK proof."""
    task = getattr(getattr(planner, "env", None) or info.get("env"), "task", None)
    if not observation_enabled(task):
        return
    region = info.get(REGION_KEY)
    report = (
        _new_report(region)
        if isinstance(region, dict)
        else dict(version=VERSION, mode="observe")
    )
    try:
        if region is None:
            raise ValueError("missing_grasp_region")
        sim = (getattr(planner, "env", None) or info["env"])._require_simulator()
        model, data = sim.model._model, sim.data._data
        pads = make_inner_pads(model, info["robot_prim_path"])
        report["geometry"] = pads.geometry_name
        target = _body_id(model, region["target_prim_path"])
        anchor = data.xpos[target] + data.xmat[target].reshape(3, 3) @ _vector(
            region["anchor_local_m"]
        )
        width = float(info["target_gripper_width"])
        faces, _, pad_width = pads.predicted_faces(data, width)
        rotation = np.column_stack(
            [info[f"planner_grasp_tcp_{a}_world"] for a in "xyz"]
        )
        position = info["planner_grasp_tcp_pos_world"]
        measured = measure_reference(anchor, position, rotation, faces)
        measured.update(
            pose_source="final_ik_goal",
            tcp_position_world_m=list(position),
            tcp_rotation_world=rotation.tolist(),
            contact_width_input_m=width,
            width_source="candidate_required_width_estimate",
            inner_face_width_m=pad_width,
        )
        report["planned"] = measured
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        report["planned"] = dict(status="unknown_geometry", reason=str(exc))
    # Use the existing shared metadata sink when an actual planner is present.
    if task is not None:
        planner._update_runtime_info(info, {REPORT_KEY: report})
    else:
        info[REPORT_KEY] = report


class DepthObserver:
    def __init__(self, model, robot_prim, region):
        self.pads = make_inner_pads(model, robot_prim)
        self.target = _body_id(model, region["target_prim_path"])
        self.region_id = region["id"]
        self.window = deque()
        self.previous_time = None
        self.rear_bounds = None
        self.rear_bounds_error = None

    def sample(self, data, region, phase, report):
        report["geometry"] = self.pads.geometry_name
        faces, details, width = self.pads.faces(data)
        anchor = data.xpos[self.target] + data.xmat[self.target].reshape(
            3, 3
        ) @ _vector(region["anchor_local_m"])
        tcp = self.pads.tcp
        try:
            measured = measure_reference(
                anchor, data.xpos[tcp], data.xmat[tcp].reshape(3, 3), faces
            )
        except ValueError as exc:
            # Missing anchor coverage must not hide independently observed
            # contacts, or silently turn into a zero/pass reference depth.
            measured = dict(
                status="unknown_geometry",
                reason=str(exc),
                reference_depth_m=None,
                quality_status="not_evaluated",
            )
        measured.update(
            time_s=float(data.time),
            phase=phase,
            inner_face_width_m=width,
            finger_joint_positions_rad={
                k: float(data.qpos[a]) for k, (a, _) in self.pads.joints.items()
            },
            tcp_position_world_m=data.xpos[tcp].tolist(),
            anchor_world_m=anchor.tolist(),
        )
        measured.update(self.pads.contacts(data, self.target, faces, details))
        try:
            if self.rear_bounds_error:
                raise ValueError(self.rear_bounds_error)
            if self.rear_bounds is None:
                self.rear_bounds = RearBounds(
                    self.pads.model, data, self.pads, self.target
                )
            measured["rear_clearance"] = self.rear_bounds.measure(data, tcp)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            self.rear_bounds_error = str(exc)
            measured["rear_clearance"] = dict(
                status="unknown_geometry", reason=str(exc)
            )
        report["latest"] = measured
        if phase in {"grasp", "grasp_settle"}:
            report["pre_close"] = (
                measured  # Last measured open state, never first closed frame.
            )
        now = float(data.time)
        if (
            self.previous_time is None
            or now <= self.previous_time
            or now - self.previous_time > MAX_SAMPLE_GAP_S
            or phase not in {"gripper_close", "lift"}
            or not measured["bilateral_inner_pad_contact"]
        ):
            self.window.clear()
        self.previous_time = now
        if (
            phase in {"gripper_close", "lift"}
            and measured["bilateral_inner_pad_contact"]
        ):
            self.window.append(measured)
            while (
                len(self.window) > 2
                and now - self.window[1]["time_s"] >= STABLE_WINDOW_S
            ):
                self.window.popleft()
            if now - self.window[0]["time_s"] >= STABLE_WINDOW_S:
                # Temporal bilateral contact only; no claim of sufficient depth,
                # force closure, selected-region coverage, or whole-episode success.
                report.setdefault(
                    "first_sustained_bilateral_contact",
                    dict(
                        start_time_s=self.window[0]["time_s"],
                        end_time_s=now,
                        samples=len(self.window),
                        reference_depth_min_m=(
                            min(x["reference_depth_m"] for x in self.window)
                            if all(
                                x["reference_depth_m"] is not None for x in self.window
                            )
                            else None
                        ),
                        reference_depth_max_m=(
                            max(x["reference_depth_m"] for x in self.window)
                            if all(
                                x["reference_depth_m"] is not None for x in self.window
                            )
                            else None
                        ),
                        final_sample=measured,
                    ),
                )


def observe_runtime(task, info, phase):
    if not observation_enabled(task) or phase not in {
        "pregrasp",
        "pregrasp_settle",
        "grasp",
        "grasp_settle",
        "gripper_close",
        "lift",
    }:
        return
    region = task.task_info.get(REGION_KEY)
    if not isinstance(region, dict):
        return
    report = task.task_info.get(REPORT_KEY)
    if not isinstance(report, dict) or report.get("region_id") != region["id"]:
        report = _new_report(region)
        task.task_info[REPORT_KEY] = report
        task._grasp_depth_observer = None
    try:
        sim = info["env"]._require_simulator()
        model, data = sim.model._model, sim.data._data
        observer = getattr(task, "_grasp_depth_observer", None)
        if (
            observer is None
            or observer.region_id != region["id"]
            or observer.pads.model is not model
        ):
            observer = DepthObserver(model, info["robot_prim_path"], region)
            task._grasp_depth_observer = observer
        observer.sample(data, region, phase, report)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        task._grasp_depth_observer = None
        report["latest"] = dict(status="unknown_geometry", phase=phase, reason=str(exc))
