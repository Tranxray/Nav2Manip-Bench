from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def wrap_angle(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def polyline_length(points: Sequence[Sequence[float] | np.ndarray]) -> float:
    if len(points) < 2:
        return 0.0
    values = [np.asarray(point, dtype=float)[:2] for point in points]
    return float(
        sum(
            np.linalg.norm(values[index + 1] - values[index])
            for index in range(len(values) - 1)
        )
    )


def concatenate_paths(
    *paths: Sequence[Sequence[float] | np.ndarray],
    tolerance: float = 1e-6,
) -> list[np.ndarray]:
    """Join paths without duplicating a shared endpoint."""
    output: list[np.ndarray] = []
    for path in paths:
        for raw_point in path:
            point = np.asarray(raw_point, dtype=float)[:2]
            if output and float(np.linalg.norm(point - output[-1])) <= tolerance:
                continue
            output.append(point.copy())
    return output


@dataclass(frozen=True, slots=True)
class VLNRouteSegment:
    event: str
    action: str
    start_waypoint: int
    end_waypoint: int
    distance_m: float
    signed_turn_deg: float = 0.0

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "event": self.event,
            "action": self.action,
            "waypoint_interval": [self.start_waypoint, self.end_waypoint],
            "distance_m": round(float(self.distance_m), 3),
        }
        if self.action.startswith("turn_"):
            payload["signed_turn_deg"] = round(float(self.signed_turn_deg), 1)
        return payload


def route_motion_segments(
    points: Sequence[Sequence[float] | np.ndarray],
    *,
    min_forward_m: float = 0.6,
    turn_threshold_deg: float = 25.0,
    initial_yaw: float | None = None,
) -> list[VLNRouteSegment]:
    """Build a VLNVerse-style motion skeleton from planned route waypoints.

    VLNVerse derives the same skeleton from its continuous camera rollout.  The
    mobile-manipulation planner executes piecewise base waypoints, so using those
    waypoints is the authoritative equivalent here.
    """
    xy = [np.asarray(point, dtype=float)[:2] for point in points]
    if len(xy) < 2:
        return []

    edge_lengths = [
        float(np.linalg.norm(xy[index + 1] - xy[index]))
        for index in range(len(xy) - 1)
    ]
    headings = [
        float(
            np.arctan2(
                xy[index + 1][1] - xy[index][1],
                xy[index + 1][0] - xy[index][0],
            )
        )
        for index in range(len(xy) - 1)
    ]
    cumulative = np.concatenate(
        [np.zeros(1, dtype=float), np.cumsum(edge_lengths, dtype=float)]
    )
    turn_threshold = float(np.deg2rad(max(turn_threshold_deg, 0.0)))
    # Compare against the last heading reported to the instruction, not only
    # the immediately preceding edge. Otherwise a smooth 60-degree bend made
    # of four 15-degree route edges is incorrectly narrated as one straight
    # move even though strict execution turns at every edge.
    turns: list[tuple[int, float]] = []
    if initial_yaw is not None:
        initial_turn = wrap_angle(headings[0] - float(initial_yaw))
        if abs(initial_turn) >= turn_threshold:
            turns.append((0, initial_turn))
    reported_heading = headings[0]
    for waypoint_index in range(1, len(xy) - 1):
        signed_turn = wrap_angle(
            headings[waypoint_index] - reported_heading
        )
        if abs(signed_turn) >= turn_threshold:
            turns.append((waypoint_index, signed_turn))
            reported_heading = headings[waypoint_index]

    raw: list[tuple[str, int, int, float, float]] = []
    cursor = 0
    for waypoint_index, signed_turn in turns:
        forward_distance = float(cumulative[waypoint_index] - cumulative[cursor])
        if forward_distance >= float(min_forward_m):
            raw.append(("move_forward", cursor, waypoint_index, forward_distance, 0.0))
        raw.append(
            (
                "turn_left" if signed_turn > 0.0 else "turn_right",
                waypoint_index,
                waypoint_index,
                0.0,
                float(np.rad2deg(signed_turn)),
            )
        )
        cursor = waypoint_index

    remaining = float(cumulative[-1] - cumulative[cursor])
    if remaining >= float(min_forward_m) or not raw:
        raw.append(("move_forward", cursor, len(xy) - 1, remaining, 0.0))
    raw.append(("stop", len(xy) - 1, len(xy) - 1, 0.0, 0.0))
    return [
        VLNRouteSegment(
            event=f"E{index}",
            action=action,
            start_waypoint=start,
            end_waypoint=end,
            distance_m=distance,
            signed_turn_deg=signed_turn_deg,
        )
        for index, (action, start, end, distance, signed_turn_deg) in enumerate(
            raw,
            start=1,
        )
    ]


def template_step_instructions(
    segments: Sequence[VLNRouteSegment],
    *,
    target_description: str,
    platform_description: str,
) -> list[str]:
    """Create deterministic step-by-step navigation text for an expert route."""
    steps: list[str] = []
    pending_turn: str | None = None
    for segment in segments:
        if segment.action == "turn_left":
            pending_turn = "Turn left"
            continue
        if segment.action == "turn_right":
            pending_turn = "Turn right"
            continue
        if segment.action == "move_forward":
            distance = max(float(segment.distance_m), 0.0)
            if pending_turn is None:
                text = f"Move forward for about {distance:.1f} meters."
            else:
                text = f"{pending_turn} and continue for about {distance:.1f} meters."
                pending_turn = None
            steps.append(text)
            continue
        if segment.action == "stop":
            if pending_turn is not None:
                steps.append(f"{pending_turn}.")
                pending_turn = None
            steps.append(
                "Stop when you can directly see the "
                f"{target_description} on the {platform_description}."
            )
    return steps


def combined_vln_pick_instruction(
    navigation_steps: Sequence[str],
    *,
    pick_instruction: str,
) -> str:
    parts = [str(step).strip() for step in navigation_steps if str(step).strip()]
    pick = str(pick_instruction).strip()
    if pick:
        parts.append(pick[:1].upper() + pick[1:].rstrip(".") + ".")
    return " ".join(parts)


__all__ = [
    "VLNRouteSegment",
    "combined_vln_pick_instruction",
    "concatenate_paths",
    "polyline_length",
    "route_motion_segments",
    "template_step_instructions",
    "wrap_angle",
]
