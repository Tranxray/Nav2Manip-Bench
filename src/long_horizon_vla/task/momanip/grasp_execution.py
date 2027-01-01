"""Measured readiness before closing, and sustained region/pad grasp acceptance.

Boundary contact vertices alone do not certify coverage. Force-bearing contacts
are paired with near-pad target-surface square certificates inside the selected
object-local region. This is geometric support, not measured contact area.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from .grasp_depth import EDGE_TRIM_M, measure_reference, section_x_bounds
from .grasp_resolution import DepthPolicy, GraspGeometry, clipped_section
from .grasp_resolution import enabled as unified_enabled

KEY = "grasp_execution"
VERSION = "measured_region_grasp_v5_continuous_support"
# This is a postclose contact-region allowance, independent of readiness.
CONTACT_REGION_PADDING_M = 0.003


@dataclass(frozen=True)
class ExecutionPolicy:
    position_tolerance_m: float = 0.020
    position_gate: str = "distance"
    angle_tolerance_deg: float = 8.0
    depth_tolerance_m: float = 0.002
    open_depth_tolerance_m: float = 0.005
    opening_tolerance_m: float = 0.003
    settled_window_s: float = 0.05
    settled_motion_m: float = 0.002
    readiness_timeout_s: float = 0.10
    terminal_deceleration_frames: int = 36
    closure_timeout_s: float = 1.25
    stable_window_s: float = 0.15
    loss_grace_s: float = 0.075
    maximum_sample_gap_s: float = 0.12
    surface_slab_m: float = 0.0015
    coverage_cell_m: float = 0.001
    minimum_contact_depth_m: float = 0.002

    def __post_init__(self):
        if self.position_gate not in {"distance", "geometry"}:
            raise ValueError("invalid_preclose_position_gate")
        if not np.isfinite(self.position_tolerance_m) or self.position_tolerance_m <= 0:
            raise ValueError("invalid_preclose_position_tolerance")


def enabled(task):
    return unified_enabled(task=task) and bool(
        getattr(task.config, "grasp_depth_execution_enabled", True)
    )


def clip_polygon(polygon, normal, limit):
    """Clip a convex polygon by dot(p, normal) <= limit."""
    if len(polygon) < 3:
        return np.empty((0, 3))
    out = []
    distances = polygon @ normal - limit
    for i, b in enumerate(polygon):
        a, da, db = polygon[i - 1], distances[i - 1], distances[i]
        if (da <= 0) != (db <= 0):
            out.append(a + da / (da - db) * (b - a))
        if db <= 0:
            out.append(b)
    return np.asarray(out).reshape(-1, 3)


def covered_cells(polygons, x_edges, z_edges, support_side_m=0.002):
    """Certify a support square; retain legacy covered-cell diagnostics.

    Adjacent mesh triangles may jointly cover a cell. The union preserves
    holes and disconnected pieces; no convex hull or corner-only test is used.
    Raster failure falls back to continuous square placement on that same union.
    """
    import shapely

    x, z = np.meshgrid(x_edges[:-1], z_edges[:-1], indexing="ij")
    dx, dz = np.diff(x_edges), np.diff(z_edges)
    covered = np.zeros(x.shape, dtype=bool)
    surface = None
    pieces = []
    for polygon in polygons:
        piece = shapely.Polygon(polygon[:, [0, 2]])
        if piece.is_valid and piece.area > 1e-12:
            pieces.append(piece)
    if pieces:
        cells = shapely.box(x, z, x + dx[:, None], z + dz[None, :])
        # Numerical slivers below 1e-14 m² do not change millimetre coverage.
        try:
            surface = shapely.union_all(pieces)
            covered = shapely.area(shapely.difference(cells, surface)) <= 1e-14
        except shapely.errors.GEOSException:
            # Clipping adjacent triangles can leave almost coincident edges
            # that GEOS cannot node at floating precision. Retry on a 1 pm
            # grid, then inset the surface to avoid granting support from
            # outward rounding. Keep the original cells and area tolerance.
            try:
                surface = shapely.union_all(pieces, grid_size=1e-12)
                surface = shapely.buffer(surface, -2e-12)
                covered = shapely.area(shapely.difference(cells, surface)) <= 1e-14
            except shapely.errors.GEOSException:
                # Unknown geometry cannot certify a grasp. The existing
                # sustained-support checks handle this unsupported sample.
                covered.fill(False)
                surface = None
    block = covered[:-1, :-1] & covered[1:, :-1] & covered[:-1, 1:] & covered[1:, 1:]
    # The legacy raster remains diagnostic. A failed raster is not evidence
    # that no translated square fits on the already clipped usable surface.
    witness = None
    if surface is not None and not np.any(block):
        from .surface_support import square_witness
        try:
            witness = square_witness(surface, support_side_m)
        except shapely.errors.GEOSException:
            pass  # Unresolved geometry cannot certify support.
    return dict(
        supported=bool(np.any(block) or witness is not None),
        continuous_square_witness_bounds_m=witness,
        minimum_support_side_m=support_side_m,
        conservative_surface_area_m2=float(np.sum(covered * dx[:, None] * dz[None, :])),
        full_cells=int(np.count_nonzero(covered)),
        contiguous_2x2_cells=bool(np.any(block)),
    )


def open_surface_engagement(triangles_tcp, faces, anchor_height, opening):
    """Measured surface extent inside the open pads, not closed-finger reach."""
    bounds = [section_x_bounds(face, anchor_height) for face in faces.values()]
    rear, front = max(b[0] for b in bounds), min(b[1] for b in bounds)
    if front <= rear:
        return 0.0
    try:
        section = clipped_section(triangles_tcp, anchor_height, rear, front)
    except ValueError:
        return 0.0
    section = section[np.abs(section[:, 1]) < opening / 2]
    return float(np.ptp(section[:, 0])) if len(section) > 1 else 0.0


def section_inside_open_pads(triangles_tcp, faces, anchor_height):
    """Require the selected section between both actual inner pad planes.

    Filtering individual vertices by a nominal centered opening can hide a
    surface outside one jaw. Check the entire common axial section instead.
    """
    bounds = [section_x_bounds(face, anchor_height) for face in faces.values()]
    rear, front = max(b[0] for b in bounds), min(b[1] for b in bounds)
    if front <= rear:
        return False
    try:
        section = clipped_section(triangles_tcp, anchor_height, rear, front)
    except ValueError:
        return False
    points = np.column_stack((section, np.full(len(section), anchor_height)))
    centers = {side: np.mean(face, axis=0) for side, face in faces.items()}
    for side, face in faces.items():
        normal = np.cross(face[1] - face[0], face[-1] - face[0])
        other = "right" if side == "left" else "left"
        if normal @ (centers[other] - centers[side]) < 0:
            normal = -normal
        if np.linalg.norm(normal) < 1e-12 or np.any((points - face[0]) @ normal <= 0):
            return False
    return True


class ExecutionMonitor:
    def __init__(self, model, data, info, policy=None):
        self.policy = policy if policy is not None else ExecutionPolicy()
        self.resolution = deepcopy(info["grasp_resolution"])
        if self.resolution.get("status") != "resolved":
            raise ValueError("missing_resolved_grasp")
        self.region = deepcopy(info["grasp_region"])
        self.geometry = GraspGeometry(model, info["robot_prim_path"])
        self.geometry.sync(data, self.region["target_prim_path"])
        self.pads = self.geometry.pads
        self.target = self.geometry.target
        self.region_rotation_local = np.asarray(
            self.resolution["region_rotation_local"]
        )
        # The region belongs to the object, not to an expected pad pose. A
        # representative corner can move while staying on the same surface.
        half_window = self.resolution["policy"]["region_half_length_m"]
        support = self.resolution.get("geometry", {}).get("tapered_side_support")
        axial_window = max(half_window, max(support["support_x_m"])) if support else half_window
        self.region_half = np.array(
            [
                axial_window + 0.020,
                self.resolution["contact_width_m"] / 2
                + CONTACT_REGION_PADDING_M,
                half_window,
            ]
        )
        anchor, rotation, _, _ = self.frames(data)
        self.region_triangles = self.geometry.triangles(anchor, rotation)
        self.ready_samples = deque()
        self.contact_samples = deque()
        self.ready_started = None
        self.close_started = None
        self.loss_started = None
        self.previous_time = None
        self.preclose_accepted = False
        self.ever_qualified = False
        self.lift_started = False
        self.failed = None
        self.report = dict(
            version=VERSION,
            status="pending",
            region_id=self.region["id"],
            policy=asdict(self.policy),
            current_qualified=False,
            contact_region_half_extent_m=self.region_half.tolist(),
            contact_region_kind="fixed_local_window_with_compatible_opposing_sections",
            contact_region_rotation_local=self.region_rotation_local.tolist(),
            coverage_kind="conservative_near_pad_target_surface_not_actual_contact_area",
            inserted_hold_frames=0,
        )

    def frames(self, data):
        object_r = data.xmat[self.target].reshape(3, 3)
        anchor = data.xpos[self.target] + object_r @ np.asarray(
            self.region["anchor_local_m"]
        )
        rotation = object_r @ self.region_rotation_local
        tcp = data.xpos[self.pads.tcp].copy()
        tcp_r = data.xmat[self.pads.tcp].reshape(3, 3).copy()
        return anchor, rotation, tcp, tcp_r

    def fail(self, reason):
        self.failed = reason
        self.report.update(status="failed", reason=reason, current_qualified=False)

    def check_approach_target(self, data):
        """Reject stale geometry before starting the arm approach."""
        if "approach_target_check" in self.report:
            return
        anchor, rotation, _, _ = self.frames(data)
        planned_r = np.asarray(self.resolution["rotation_world"])
        local_offset = self.region_rotation_local.T @ (
            np.asarray(self.region["anchor_local_m"]) - self.resolution["tcp_local_m"])
        planned_anchor = np.asarray(self.resolution["position_world_m"]) + planned_r @ local_offset
        distance = float(np.linalg.norm(anchor - planned_anchor))
        angle = float(np.degrees(np.arccos(np.clip((np.trace(planned_r.T @ rotation)-1)/2, -1, 1))))
        ok = np.isfinite(distance + angle) and distance <= .005 and angle <= 3.
        self.report["approach_target_check"] = dict(ok=bool(ok), position_error_m=distance,
            angle_error_deg=angle, position_tolerance_m=.005, angle_tolerance_deg=3.)
        if not ok:
            self.fail("target_moved_before_approach")

    def readiness(self, data):
        p = self.policy
        anchor, region_r, tcp, tcp_r = self.frames(data)
        goal = data.xpos[self.target] + data.xmat[self.target].reshape(
            3, 3
        ) @ np.asarray(self.resolution["tcp_local_m"])
        position_error = float(np.linalg.norm(tcp - goal))
        angle_error = float(
            np.rad2deg(
                np.arccos(np.clip((np.trace(region_r.T @ tcp_r) - 1) / 2, -1, 1))
            )
        )
        faces, _, opening = self.pads.faces(data)
        result = dict(
            time_s=float(data.time),
            position_error_m=position_error,
            angle_error_deg=angle_error,
            anchor_tcp_m=((anchor - tcp) @ tcp_r).tolist(),
            inner_pad_width_m=opening,
        )
        try:
            measured = measure_reference(anchor, tcp, tcp_r, faces)
            # Same actual opening at the desired pose. A negative open
            # reference can be legitimate; closed fingers extend forward.
            expected = measure_reference(anchor, goal, region_r, faces)
        except ValueError as exc:
            return dict(result, ok=False, reason=str(exc))
        result.update(
            open_reference_depth_m=measured["reference_depth_m"],
            expected_open_reference_depth_m=expected["reference_depth_m"],
        )
        desired_open = self.resolution["approach_width_command_m"]
        checks = {
            "position": p.position_gate == "geometry" or position_error <= p.position_tolerance_m,
            "angle": angle_error <= p.angle_tolerance_deg,
            "open_depth": measured["reference_depth_m"]
            >= expected["reference_depth_m"] - p.open_depth_tolerance_m,
            "opening": abs(opening - desired_open) <= p.opening_tolerance_m,
        }
        result["readiness_checks"] = {name: bool(ok) for name, ok in checks.items()}
        result["failed_readiness_checks"] = [name for name, ok in checks.items() if not ok]
        result["pose_ready"] = all(checks.values())
        if not result["pose_ready"]:
            result.update(ok=False, reason="pose_or_opening_not_ready")
            return result
        # Fingers extend forward while closing. Check the contact envelope if
        # the fully open pads have not yet reached a thin object's surface.
        polygons = self.selected_surface_polygons()
        selected = np.array(
            [
                np.stack((poly[0], poly[i], poly[i + 1]))
                for poly in polygons
                for i in range(1, len(poly) - 1)
            ]
        )
        actual_triangles = ((selected @ region_r.T + anchor) - tcp) @ tcp_r
        engagement = open_surface_engagement(
            actual_triangles, faces, measured["anchor_tcp_m"][2], opening
        )
        result["open_surface_axial_span_m"] = engagement
        if p.position_gate == "geometry":
            result["section_inside_open_pads"] = section_inside_open_pads(
                actual_triangles, faces, measured["anchor_tcp_m"][2]
            )
            if not result["section_inside_open_pads"]:
                return dict(result, ok=False, reason="selected_section_outside_open_pads")
        self.geometry.sync(data, self.region["target_prim_path"])
        predicted, _, _ = self.pads.predicted_faces(
            data, self.resolution["contact_width_m"]
        )
        contact_engagement = open_surface_engagement(
            actual_triangles, predicted, measured["anchor_tcp_m"][2],
            self.resolution["contact_width_m"] + 2 * CONTACT_REGION_PADDING_M,
        )
        result["contact_surface_axial_span_m"] = contact_engagement
        if max(engagement, contact_engagement) < p.minimum_contact_depth_m:
            return dict(result, ok=False, reason="selected_region_outside_closing_pads")
        at_contact = measure_reference(anchor, tcp, tcp_r, predicted)
        if (
            at_contact["reference_depth_m"]
            < self.resolution["minimum_depth_m"] - p.depth_tolerance_m
        ):
            result.update(ok=False, reason="predicted_contact_depth_too_shallow")
            return result
        open_angle = self.geometry.command_angle(desired_open)
        close_angle = self.geometry.command_angle(
            self.resolution["close_width_command_m"]
        )
        sweep = self.geometry.sweep(
            tcp,
            tcp_r,
            open_angle,
            close_angle,
            0.0,
            DepthPolicy(**self.resolution["policy"]),
            target_stop_angle=self.geometry.target_arrest_angle(
                self.region, tcp, tcp_r, close_angle
            ),
        )
        result.update(
            ok=bool(sweep["ok"]),
            reason=None if sweep["ok"] else sweep["stage"],
            closing_sweep=sweep,
            predicted_contact_depth_m=at_contact["reference_depth_m"],
        )
        return result

    def selected_surface_polygons(self):
        return self._selected_surface_polygons

    @cached_property
    def _selected_surface_polygons(self):
        # This region is fixed in object coordinates for the monitor's lifetime.
        # A new region/model creates a new monitor; object motion only changes
        # the world transform applied in coverage(), never this clipping.
        triangles = self.region_triangles
        # Clip each original triangle to the fixed, object-local contact band.
        polygons = []
        for tri in triangles:
            if np.any(tri.min(axis=0) > self.region_half) or np.any(
                tri.max(axis=0) < -self.region_half
            ):
                continue
            poly = tri
            for axis in range(3):
                unit = np.eye(3)[axis]
                poly = clip_polygon(poly, unit, self.region_half[axis])
                poly = clip_polygon(poly, -unit, self.region_half[axis])
                if len(poly) < 3:
                    break
            if len(poly) >= 3:
                poly.setflags(write=False)
                polygons.append(poly)
        return tuple(polygons)

    def coverage(self, data, anchor, region_r, details):
        polygons = [p @ region_r.T + anchor for p in self.selected_surface_polygons()]
        results = {}
        groups = getattr(self.pads, "geom_groups", {
            side: (geom,) for side, geom in self.pads.geoms.items()
        })
        for side, geom in ((side, geom) for side, geoms in groups.items() for geom in geoms):
            rotation = data.geom_xmat[geom].reshape(3, 3)
            size = self.pads.model.geom_size[geom]
            half_x, half_z = size[[0, 2]] - EDGE_TRIM_M
            surface_y = details[side]["sign"] * size[1]
            forward = float(
                rotation[:, 0] @ data.xmat[self.pads.tcp].reshape(3, 3)[:, 0]
            )
            xlow, xhigh = -half_x, half_x
            if forward > 0:
                xhigh -= self.policy.minimum_contact_depth_m
            else:
                xlow += self.policy.minimum_contact_depth_m
            near = []
            pad_polygons = [
                (world - data.geom_xpos[geom]) @ rotation for world in polygons
            ]
            if pad_polygons:
                normals = np.cross(
                    np.asarray([p[1] - p[0] for p in pad_polygons]),
                    np.asarray([p[-1] - p[0] for p in pad_polygons]),
                )
                lengths = np.linalg.norm(normals, axis=1)
                facing = np.abs(normals[:, 1]) >= 0.8 * lengths
                # Preserve the scalar calculation at the comparison boundary,
                # where reduction rounding could otherwise change acceptance.
                boundary = np.abs(np.abs(normals[:, 1]) - 0.8 * lengths) <= (
                    1e-12 * np.maximum(lengths, 1.0)
                )
                for i in np.flatnonzero(boundary):
                    normal = normals[i]
                    facing[i] = not (abs(normal[1]) < 0.8 * np.linalg.norm(normal))
            else:
                facing = []
            for poly, accepts in zip(pad_polygons, facing, strict=True):
                if not accepts:
                    continue
                for axis, low, high in [
                    (0, xlow, xhigh),
                    (2, -half_z, half_z),
                    (
                        1,
                        surface_y - self.policy.surface_slab_m,
                        surface_y + self.policy.surface_slab_m,
                    ),
                ]:
                    poly = clip_polygon(poly, np.eye(3)[axis], high)
                    poly = clip_polygon(poly, -np.eye(3)[axis], -low)
                    if len(poly) < 3:
                        break
                if len(poly) >= 3:
                    near.append(poly)
            step = self.policy.coverage_cell_m
            # Keep the legacy raster for a fast sufficient certificate and metrics.
            # A raster miss uses a translated 2 mm square, independent of grid phase.
            x = np.linspace(-half_x, half_x, int(2 * half_x / step) + 1)
            z = np.linspace(-half_z, half_z, int(2 * half_z / step) + 1)
            results.setdefault(side, []).append(covered_cells(near, x, z))
        # A stepped face can support the object on either authored friction
        # piece. Require a whole support square on a real piece;
        # do not bridge empty cells or sum disconnected fragments into a pass.
        return {
            side: pieces[0] if len(pieces) == 1 else {
                "supported": any(piece["supported"] for piece in pieces),
                "conservative_surface_area_m2": sum(piece["conservative_surface_area_m2"] for piece in pieces),
                "full_cells": sum(piece["full_cells"] for piece in pieces),
                "contiguous_2x2_cells": any(piece["contiguous_2x2_cells"] for piece in pieces),
                "pieces": pieces,
            }
            for side, pieces in results.items()
        }

    def compatible_contact_section(self, height):
        if self._compatible_contact_plane(height):
            return True
        # Decomposed collision meshes can have tiny seams at a shared vertex
        # height. Require matching body sections on BOTH sides of that plane;
        # a one-sided neck/cap transition must still fail. Actual bilateral
        # contacts and interior surface coverage are checked independently.
        return all(
            abs(height + dz) <= self.region_half[2]
            and self._compatible_contact_plane(height + dz)
            for dz in (-0.0002, -0.0001, 0.0001, 0.0002)
        )

    def _compatible_contact_plane(self, height):
        # Compare the same axial section that certified contact_width_m.
        # region_half includes 20 mm of contact-location padding; using that
        # padding to measure width can pull in a wider neighboring part and
        # falsely reject contacts on the originally selected surface.
        geometry = self.resolution.get("geometry", {})
        if geometry.get("curved_side_centerline") or geometry.get("tapered_side_support"):
            xmin, xmax = -np.inf, np.inf
        else:
            half = self.resolution.get("policy", {}).get(
                "region_half_length_m", self.region_half[0]
            )
            xmin, xmax = -half, half
        try:
            points = clipped_section(self.region_triangles, height, xmin, xmax)
        except ValueError:
            return False
        low, high = points.min(axis=0), points.max(axis=0)
        width = 2 * max(abs(low[1]), abs(high[1]))
        # Match the shared candidate's section validity, rejecting a different
        # width neck/cap instead of automatically counting it as the body.
        return bool(
            low[1] < 0 < high[1]
            and abs((low[1] + high[1]) / 2) <= 0.004
            and abs(width - self.resolution["contact_width_m"]) <= 0.008
            and high[0] - low[0] >= 0.006
        )

    def quality(self, data):
        anchor, region_r, tcp, tcp_r = self.frames(data)
        faces, details, _ = self.pads.faces(data)
        contacts = self.pads.contacts(data, self.target, faces, details)
        result = dict(time_s=float(data.time), **contacts)
        if contacts["rear_target_contact_count"]:
            result.update(ok=False, reason="rear_target_contact")
            return result
        try:
            result["reference_depth_m"] = measure_reference(anchor, tcp, tcp_r, faces)[
                "reference_depth_m"
            ]
        except ValueError as exc:
            result.update(ok=False, reason=str(exc), reference_depth_m=None)
            if not (str(exc) == "anchor_height_outside_usable_pad"
                    and self.ever_qualified and self.lift_started):
                return result
            # A fixed object reference can leave the pad's height interval
            # while the same grasp region still has bilateral interior support.
            # Keep the measurement unavailable; verify contacts and surfaces below.
            result["reference_measurement_unavailable"] = str(exc)
        membership = {}
        for side, points in contacts["inner_pad_contacts"].items():
            rows = []
            for point in points:
                geom = point.get("pad_geom_id", self.pads.geoms[side])
                pad_r = data.geom_xmat[geom].reshape(3, 3)
                axis_sign = float(np.sign(pad_r[:, 0] @ tcp_r[:, 0]))
                depth_front = self.pads.model.geom_size[geom, 0] - EDGE_TRIM_M
                pos = np.asarray(point["position_world_m"])
                local = (pos - anchor) @ region_r
                pad_local = (pos - data.geom_xpos[geom]) @ pad_r
                depth = float(depth_front - axis_sign * pad_local[0])
                rows.append(
                    dict(
                        region_position_m=local.tolist(),
                        in_region=bool(
                            np.all(np.abs(local) <= self.region_half)
                            and self.compatible_contact_section(local[2])
                        ),
                        axial_pad_depth_m=depth,
                        adequate_depth=depth >= self.policy.minimum_contact_depth_m,
                    )
                )
            membership[side] = rows
        result["contact_region_membership"] = membership
        # A flat-face manifold may report the front OR rear corner while the
        # interior overlap is unchanged. Gate axial support on clipped surface
        # cells below, not on the solver's arbitrary representative corner.
        if not all(any(x["in_region"] for x in rows) for rows in membership.values()):
            result.update(ok=False, reason="missing_bilateral_region_contact")
            return result
        if (
            result["reference_depth_m"] is not None
            and result["reference_depth_m"]
            < self.resolution["minimum_depth_m"] - self.policy.depth_tolerance_m
        ):
            result.update(ok=False, reason="actual_reference_depth_too_shallow")
            return result
        coverage = self.coverage(data, anchor, region_r, details)
        result.update(
            surface_coverage=coverage, ok=all(x["supported"] for x in coverage.values())
        )
        result["reason"] = (
            None if result["ok"] else "insufficient_interior_surface_support"
        )
        return result

    def sample_readiness(self, data):
        """Accumulate actual readiness during approach without authorizing close."""
        now = float(data.time)
        try:
            measured = self.readiness(data)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            measured = dict(ok=False, time_s=now, reason=str(exc))
        self.report["pre_close_latest"] = measured
        self.report["status"] = (
            "settling_before_close"
            if self.ready_started is not None
            else "checking_during_approach"
        )
        if not measured["ok"]:
            self.ready_samples.clear()
        else:
            anchor, _, tcp, _ = self.frames(data)
            relative = tcp - anchor
            if self.ready_samples and (
                now <= self.ready_samples[-1][0]
                or now - self.ready_samples[-1][0] > self.policy.maximum_sample_gap_s
            ):
                self.ready_samples.clear()
            self.ready_samples.append((now, relative))
            while (
                len(self.ready_samples) > 2
                and now - self.ready_samples[1][0]
                >= self.policy.settled_window_s - 1e-9
            ):
                self.ready_samples.popleft()
            span = now - self.ready_samples[0][0]
            movement = float(
                np.max(
                    np.linalg.norm(
                        np.stack([p for _, p in self.ready_samples]) - relative, axis=1
                    )
                )
            )
            measured.update(settled_span_s=span, settled_motion_m=movement)
            if (
                span >= self.policy.settled_window_s - 1e-9
                and movement <= self.policy.settled_motion_m
            ):
                return True
        return False

    def before_close(self, data):
        now = float(data.time)
        if self.ready_started is None:
            self.ready_started = now
        elapsed = now - self.ready_started
        self.report["pre_close_wait_s"] = elapsed
        # Even a late good sample cannot authorize closing beyond the budget.
        if elapsed > self.policy.readiness_timeout_s + 1e-9:
            self.fail("preclose_timeout:wait_budget_exceeded")
            return False
        if self.sample_readiness(data):
            self.preclose_accepted = True
            self.close_started = now
            self.report.update(
                status="ready_to_close",
                pre_close_accepted=deepcopy(self.report["pre_close_latest"]),
            )
            return True
        if elapsed >= self.policy.readiness_timeout_s - 1e-9:
            measured = self.report["pre_close_latest"]
            self.fail(
                "preclose_timeout:" + str(measured.get("reason") or "not_settled")
            )
        return False

    def after_step(self, data, phase):
        if self.failed:
            return
        if phase in {"gripper_close", "lift"} and not self.preclose_accepted:
            self.fail("close_without_measured_readiness")
            return
        if not self.preclose_accepted:
            return
        now = float(data.time)
        try:
            sample = self.quality(data)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            sample = dict(time_s=now, ok=False, reason="unknown_geometry:" + str(exc))
        self.report["latest"] = sample
        if self.previous_time is not None and (
            now <= self.previous_time
            or now - self.previous_time > self.policy.maximum_sample_gap_s
        ):
            self.contact_samples.clear()
            self.report["current_qualified"] = False
        self.previous_time = now
        if not sample["ok"]:
            self.contact_samples.clear()
            self.report["current_qualified"] = False
            if self.loss_started is None:
                self.loss_started = now
            if sample.get("reason") == "rear_target_contact" or (
                self.ever_qualified
                and now - self.loss_started >= self.policy.loss_grace_s
            ):
                self.fail("grasp_lost:" + str(sample["reason"]))
        else:
            self.loss_started = None
            self.contact_samples.append(sample)
            while (
                len(self.contact_samples) > 2
                and now - self.contact_samples[1]["time_s"]
                >= self.policy.stable_window_s
            ):
                self.contact_samples.popleft()
            if now - self.contact_samples[0]["time_s"] >= self.policy.stable_window_s:
                self.ever_qualified = True
                self.report.update(status="grasp_qualified", current_qualified=True)
                self.report.setdefault(
                    "first_qualified_window",
                    dict(
                        start_time_s=self.contact_samples[0]["time_s"],
                        end_time_s=now,
                        samples=len(self.contact_samples),
                        minimum_reference_depth_m=min(
                            (s["reference_depth_m"] for s in self.contact_samples
                             if s["reference_depth_m"] is not None), default=None
                        ),
                    ),
                )
        if (
            not self.ever_qualified
            and now - self.close_started >= self.policy.closure_timeout_s
        ):
            self.fail(
                "closure_timeout:"
                + str(sample.get("reason") or "insufficient_stable_window")
            )


def monitor(task, info):
    sim = info["env"]._require_simulator()
    model, data = sim.model._model, sim.data._data
    current = getattr(task, "_grasp_execution_monitor", None)
    if (
        current is None
        or current.region["id"] != info["grasp_region"]["id"]
        or current.pads.model is not model
    ):
        current = ExecutionMonitor(
            model,
            data,
            info,
            ExecutionPolicy(
                position_tolerance_m=getattr(
                    task.config, "grasp_preclose_position_tolerance_m", 0.020
                ),
                position_gate=getattr(
                    task.config, "grasp_preclose_position_gate", "distance"
                ),
            ),
        )
        task._grasp_execution_monitor = current
    return current, data


def publish(task, info, current):
    report = deepcopy(current.report)
    task.task_info[KEY] = report
    info[KEY] = report


def before_command(planner, info, command):
    """Returns (command or None, consumed_original_command)."""
    task = getattr(getattr(planner, "env", None), "task", None)
    if not enabled(task):
        return command, True
    phase = command.metadata.get("phase")
    approach_phase = phase in {"pregrasp", "grasp", "grasp_settle"}
    if not approach_phase and phase not in {"gripper_close", "lift"}:
        return command, True
    try:
        current, data = monitor(task, info)
        if approach_phase:
            current.check_approach_target(data)
            if current.failed:
                publish(task, info, current)
                planner._mark_planning_failed(info, "grasp_execution:" + current.failed)
                return None, False
            if not current.preclose_accepted:
                current.sample_readiness(data)
                publish(task, info, current)
            return command, True
        hold = False
        if phase == "gripper_close" and not current.preclose_accepted:
            if not getattr(task.config, "grasp_preclose_check_enabled", True):
                # Preserve the configured bypass; post-close quality monitoring
                # remains active and certifies the actual grasp independently.
                current.preclose_accepted = True
                current.close_started = float(data.time)
                current.report["status"] = "ready_to_close_diagnostic_bypass"
                current.report["preclose_bypass_pilot"] = True
                current.report["pre_close_accepted"] = dict(
                    current.report.get("pre_close_latest") or {}
                )
            else:
                hold = not current.before_close(data)
        elif (
            phase == "lift"
            and not current.lift_started
            and not current.report["current_qualified"]
        ):
            hold = True
            if not current.preclose_accepted:
                current.fail("lift_without_measured_readiness")
            elif (
                float(data.time) - current.close_started
                >= current.policy.closure_timeout_s
            ):
                current.fail("lift_without_current_stable_grasp")
        publish(task, info, current)
        if current.failed:
            planner._mark_planning_failed(info, "grasp_execution:" + current.failed)
            return None, False
        if hold:
            # Repeat the already validated grasp joint target. No new IK target,
            # no extra insertion, and no closed command before readiness.
            cmd = deepcopy(
                command if phase == "gripper_close" else current.close_command
            )
            cmd.metadata["phase"] = (
                "grasp_settle" if not current.preclose_accepted else "gripper_close"
            )
            cmd.metadata["grasp_execution_hold"] = True
            cmd.command["gripper_widths"] = {
                "right_gripper": float(
                    current.resolution[
                        "approach_width_command_m"
                        if not current.preclose_accepted
                        else "close_width_command_m"
                    ]
                )
            }
            current.report["inserted_hold_frames"] += 1
            publish(task, info, current)
            return cmd, False
        if phase == "gripper_close":
            current.close_command = deepcopy(command)
        elif phase == "lift":
            current.lift_started = True
        return command, True
    except (ValueError, RuntimeError, KeyError, TypeError) as exc:
        planner._mark_planning_failed(
            info, "grasp_execution:unknown_geometry:" + str(exc)
        )
        return None, False


def monitors_post_lift_loss(task):
    """A qualified execution monitor owns loss detection, including its grace time."""
    current = getattr(task, "_grasp_execution_monitor", None)
    return bool(enabled(task) and current is not None and current.ever_qualified)


def after_step(task, info, phase):
    if not enabled(task):
        return None
    current = getattr(task, "_grasp_execution_monitor", None)
    if current is None:
        if phase in {"gripper_close", "lift"}:
            return "missing_measured_readiness"
        return None
    sim = info["env"]._require_simulator()
    current.after_step(sim.data._data, phase)
    publish(task, info, current)
    return current.failed
