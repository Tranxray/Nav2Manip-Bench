"""Robot-relative radial grasps and retained-clean yaw coverage.

A coverage ledger belongs to one collection worker/output namespace. Recovery
rollouts and staged members of incomplete target pairs never advance its quota.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.solver import matrix_to_quat, quat_to_matrix

ROUND_TAG = "robot_relative_round_yaw"
COVERAGE_KEY = "round_grasp_yaw_coverage"


def target_recovery_round_yaw_variants(info: dict[str, Any], limit: int):
    """Finite feasible-angle candidates; never mutate the retained-clean quota.

    The original requested angle remains the first normal reachability probe.
    These alternatives are tested by the same IK/collision/deadline machinery.
    """
    request = info.get(COVERAGE_KEY)
    if (info.get("episode_variant") != "recovery"
            or info.get("intervention_type") != "target_object_switch"
            or not isinstance(request, dict) or limit <= 0):
        return []
    original = float(request["requested_yaw_deg"])
    hint = info.get("recovery_clean_hint") or {}
    known = (hint.get("round_grasp") or {}).get("requested_yaw_deg")
    angles = sorted([0., 15., 30., 45., 60., 75., 90.], key=lambda yaw: abs(yaw-original))
    if known is not None:
        angles.insert(0, float(known))
    seen = [original]
    variants = []
    for angle in angles:
        if not np.isfinite(angle) or not 0 <= angle <= 90 or any(abs(angle-yaw)<1e-5 for yaw in seen):
            continue
        seen.append(angle)
        candidate = dict(info)
        candidate[COVERAGE_KEY] = deepcopy(request)
        candidate[COVERAGE_KEY].update(
            requested_yaw_deg=angle, requested_bin=min(5, int(angle//15)),
            original_requested_yaw_deg=original, selection_policy="recovery_feasibility",
        )
        retarget_round_grasp(candidate)
        label = f"recovery_round_yaw_{angle:.5f}"
        candidate["base_nav_grasp_candidate_sweep_override"] = True
        candidate["base_nav_grasp_candidate_label"] = label
        variants.append((label, candidate))
        if len(variants) >= limit:
            break
    return variants


def relative_approach_yaw(tcp_quat: Any, base_quat: Any) -> float:
    axis = (
        quat_to_matrix(np.asarray(base_quat)).T
        @ quat_to_matrix(np.asarray(tcp_quat))[:, 0]
    )
    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def retarget_round_grasp(info: dict[str, Any]) -> bool:
    """Apply the same requested yaw at each tested/final base; never resample."""
    request = info.get(COVERAGE_KEY)
    if not isinstance(request, dict):
        return False
    selected = info.get("selected_grasp_candidate") or {}
    if ROUND_TAG not in (selected.get("tags") or ()):
        raise ValueError(
            "round_grasp_yaw: candidate fallback would change the requested grasp"
        )
    yaw = float(request["requested_yaw_deg"])
    base_rot = quat_to_matrix(np.asarray(info["robot_world_pose"][1], dtype=float))
    base_yaw = np.arctan2(base_rot[1, 0], base_rot[0, 0])
    angle = base_yaw + np.deg2rad(yaw)
    x = np.array([np.cos(angle), np.sin(angle), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    quat = matrix_to_quat(np.column_stack([x, np.cross(z, x), z]))
    info["target_grasp_quat_xyzw"] = [float(value) for value in quat]
    info["target_grasp_pitch"] = 0.0
    # This offset is used by the physical grasp success check after the object
    # moves. Recompute it with the final approach, not the spawn-base approach.
    if "target_grasp_point_local_offset" in info:
        body_rot = quat_to_matrix(np.asarray(info["target_quat_xyzw"], dtype=float))
        info["target_grasp_nominal_tcp_local_offset"] = (
            np.asarray(info["target_grasp_point_local_offset"], dtype=float)
            - float(info["target_grasp_tcp_depth"]) * (body_rot.T @ x)
        ).tolist()
    access = info.get("grasp_accessible_side_xy")
    if access is not None:
        info["selected_grasp_accessible_side_alignment"] = float(
            -x[:2] @ np.asarray(access)
        )
    # Copy nested metadata: testing another base must not mutate the original.
    info[COVERAGE_KEY] = dict(
        request,
        planned_yaw_deg=relative_approach_yaw(quat, info["robot_world_pose"][1]),
    )
    return True


class RoundGraspYawCoverage:
    bins = 6

    def __init__(self, path: Path | None = None):
        self.path = path
        self.counts: dict[str, list[int]] = {}
        self.attempts: dict[str, list[int]] = {}
        self.committed: set[str] = set()
        if path is not None and path.exists():
            data = json.loads(path.read_text())
            if data.get("schema_version") != 1 or data.get("bins") != self.bins:
                raise ValueError(f"Incompatible round grasp coverage ledger: {path}")
            self.counts = data["retained_counts"]
            self.attempts = data["request_counts"]
            self.committed = set(data["committed_episode_ids"])

    def request(self, object_id: str, rng: np.random.Generator) -> dict[str, Any]:
        counts = self.counts.setdefault(object_id, [0] * self.bins)
        attempts = self.attempts.setdefault(object_id, [0] * self.bins)
        # Balance the worker's entire round-object population first. Otherwise
        # many objects seen only once would give uniform proposals but biased
        # successes. Within tied global deficits, improve per-object coverage.
        total_counts = [
            sum(row[i] for row in self.counts.values()) for i in range(self.bins)
        ]
        eligible = [
            i for i, count in enumerate(total_counts) if count == min(total_counts)
        ]
        object_minimum = min(counts[i] for i in eligible)
        eligible = [i for i in eligible if counts[i] == object_minimum]
        least_attempted = min(attempts[i] for i in eligible)
        index = int(rng.choice([i for i in eligible if attempts[i] == least_attempted]))
        attempts[index] += 1
        return {
            "object_id": object_id,
            "requested_bin": index,
            "requested_yaw_deg": float(rng.uniform(index * 15.0, (index + 1) * 15.0)),
            "retained_counts_before": list(counts),
            "global_retained_counts_before": total_counts,
            "request_counts": list(attempts),
            "frame": "tcp_positive_x_in_robot_base_xy",
            "bin_edges_deg": list(range(0, 91, 15)),
        }

    def commit(self, records: list[tuple[str, dict[str, Any]]]) -> None:
        for episode_id, request in records:
            if episode_id in self.committed:
                continue
            yaw = float(request["measured_yaw_deg"])
            if not 0.0 <= yaw <= 90.0:
                raise ValueError("Round grasp measured yaw outside coverage range")
            index = min(int(yaw / 15.0), self.bins - 1)
            counts = self.counts.setdefault(str(request["object_id"]), [0] * self.bins)
            counts[index] += 1
            self.committed.add(episode_id)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(self.path.suffix + ".tmp")
            payload = {
                "schema_version": 1,
                "bins": self.bins,
                "retained_counts": self.counts,
                "request_counts": self.attempts,
                "committed_episode_ids": sorted(self.committed),
            }
            temp.write_text(json.dumps(payload, indent=2) + "\n")
            temp.replace(self.path)


def round_grasp_quality_failure(info: dict[str, Any]) -> str | None:
    request = info.get(COVERAGE_KEY)
    if not isinstance(request, dict):
        return None
    measured = request.get("measured_yaw_deg")
    if measured is None:
        return "round_grasp_yaw:missing_close_measurement"
    yaw = float(measured)
    if not 0.0 <= yaw <= 90.0:
        return "round_grasp_yaw:outside_robot_quadrant"
    # Balance future proposals using measured coverage, without rejecting a
    # valid grasp merely because tracking crossed into a better-covered bin.
    return None
