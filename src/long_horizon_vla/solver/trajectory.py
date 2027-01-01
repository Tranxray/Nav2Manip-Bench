from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def task_space_path_metrics(
    actual_positions: Iterable[np.ndarray],
    reference_positions: Iterable[np.ndarray],
) -> dict[str, float]:
    """Measure whether an executed task-space path follows a reference polyline.

    In addition to length and lateral deviation, report the largest drawdown of
    projected reference progress.  That drawdown directly detects the observed
    failure mode where the EEF advances, moves backward/sideways, then resumes.
    """
    actual = np.asarray(list(actual_positions), dtype=float)
    reference = np.asarray(list(reference_positions), dtype=float)
    if actual.ndim != 2 or actual.shape[1:] != (3,) or len(actual) < 2:
        raise ValueError("actual_positions must contain at least two 3D points")
    if reference.ndim != 2 or reference.shape[1:] != (3,) or len(reference) < 2:
        raise ValueError("reference_positions must contain at least two 3D points")

    reference_steps = np.linalg.norm(np.diff(reference, axis=0), axis=1)
    nonzero = reference_steps > 1e-10
    if not np.any(nonzero):
        raise ValueError("reference_positions must describe a non-zero path")
    segment_start = reference[:-1][nonzero]
    segment_delta = np.diff(reference, axis=0)[nonzero]
    segment_length = reference_steps[nonzero]
    segment_length_sq = np.square(segment_length)
    segment_arc_start = np.concatenate(
        [np.zeros((1,), dtype=float), np.cumsum(segment_length[:-1], dtype=float)]
    )

    projected_progress: list[float] = []
    reference_deviation: list[float] = []
    for point in actual:
        relative = point[None, :] - segment_start
        alpha = np.clip(
            np.sum(relative * segment_delta, axis=1) / segment_length_sq,
            0.0,
            1.0,
        )
        projections = segment_start + alpha[:, None] * segment_delta
        distances = np.linalg.norm(point[None, :] - projections, axis=1)
        best = int(np.argmin(distances))
        reference_deviation.append(float(distances[best]))
        projected_progress.append(
            float(segment_arc_start[best] + alpha[best] * segment_length[best])
        )

    progress = np.asarray(projected_progress, dtype=float)
    prior_max = np.maximum.accumulate(progress)
    actual_path_length = float(
        np.sum(np.linalg.norm(np.diff(actual, axis=0), axis=1))
    )
    reference_path_length = float(np.sum(segment_length))
    return {
        "actual_path_length_m": actual_path_length,
        "reference_path_length_m": reference_path_length,
        "path_length_ratio": float(actual_path_length / reference_path_length),
        "max_reference_deviation_m": float(max(reference_deviation)),
        "max_backward_progress_m": float(np.max(prior_max - progress)),
        "start_error_m": float(np.linalg.norm(actual[0] - reference[0])),
        "end_error_m": float(np.linalg.norm(actual[-1] - reference[-1])),
    }


def normalize_joint_trajectory(
    trajectory: Iterable[np.ndarray],
    *,
    max_joint_step: float,
) -> np.ndarray:
    """Interpolate trajectory so neighboring frames respect max_joint_step."""
    frames = [np.asarray(frame, dtype=float) for frame in trajectory]
    if not frames:
        return np.empty((0, 0))
    normalized: list[np.ndarray] = [frames[0]]
    for frame in frames[1:]:
        prev = normalized[-1]
        delta = frame - prev
        step = np.max(np.abs(delta))
        if step <= max_joint_step or step == 0:
            normalized.append(frame)
            continue
        segments = int(np.ceil(step / max_joint_step))
        for i in range(1, segments + 1):
            normalized.append(prev + delta * (i / segments))
    return np.stack(normalized, axis=0)


def smooth_joint_trajectory(
    trajectory: Iterable[np.ndarray],
    *,
    max_joint_step: float,
    min_steps_per_segment: int = 2,
    endpoint_min_steps: int = 4,
) -> np.ndarray:
    """Densify a joint path with a shape-preserving C1 interpolation.

    ``normalize_joint_trajectory`` follows the input polyline exactly, which
    makes the commanded velocity change abruptly at every IK waypoint.  This
    variant fits a per-joint monotone cubic Hermite curve through the same
    waypoints.  It keeps every waypoint and avoids overshoot on monotone joint
    segments while giving adjacent segments a continuous commanded velocity.

    The first and last tangents are zero.  Extra endpoint samples make that
    continuous-time easing visible in the discrete command stream.  A final
    normalization pass guarantees the requested position-step bound even when
    a cubic segment has a relatively large interior derivative.
    """
    if max_joint_step <= 0.0:
        raise ValueError("max_joint_step must be positive")
    if min_steps_per_segment <= 0:
        raise ValueError("min_steps_per_segment must be positive")
    if endpoint_min_steps <= 0:
        raise ValueError("endpoint_min_steps must be positive")

    frames = [np.asarray(frame, dtype=float) for frame in trajectory]
    if not frames:
        return np.empty((0, 0))
    if len(frames) == 1:
        return np.stack(frames, axis=0)
    shape = frames[0].shape
    if any(frame.shape != shape for frame in frames[1:]):
        raise ValueError("all joint trajectory frames must have the same shape")

    # Repeated waypoints have no geometric effect and make the Hermite slope
    # calculation singular. Hold commands are generated separately by planners.
    knots = [frames[0]]
    for frame in frames[1:]:
        if not np.array_equal(frame, knots[-1]):
            knots.append(frame)
    if len(knots) == 1:
        return np.stack(knots, axis=0)

    values = np.stack(knots, axis=0)
    segment_lengths = np.max(np.abs(np.diff(values, axis=0)), axis=1)
    slopes = np.diff(values, axis=0) / segment_lengths[:, None]
    derivatives = np.zeros_like(values)

    # Weighted harmonic-mean slopes are the PCHIP interior derivative.  They
    # preserve monotonicity independently for each joint and set the derivative
    # to zero where a joint reverses direction, avoiding cubic overshoot.
    for index in range(1, len(values) - 1):
        previous = slopes[index - 1]
        following = slopes[index]
        same_direction = previous * following > 0.0
        previous_length = segment_lengths[index - 1]
        following_length = segment_lengths[index]
        weight_previous = 2.0 * following_length + previous_length
        weight_following = following_length + 2.0 * previous_length
        denominator = np.zeros_like(previous)
        np.divide(
            weight_previous,
            previous,
            out=denominator,
            where=same_direction,
        )
        following_term = np.zeros_like(following)
        np.divide(
            weight_following,
            following,
            out=following_term,
            where=same_direction,
        )
        denominator += following_term
        np.divide(
            weight_previous + weight_following,
            denominator,
            out=derivatives[index],
            where=same_direction,
        )

    smoothed: list[np.ndarray] = [values[0]]
    last_segment_index = len(segment_lengths) - 1
    for index, segment_length in enumerate(segment_lengths):
        steps = max(
            min_steps_per_segment,
            int(np.ceil(segment_length / max_joint_step)),
        )
        if index == 0 or index == last_segment_index:
            steps = max(steps, endpoint_min_steps)

        start = values[index]
        end = values[index + 1]
        length = segment_lengths[index]
        start_tangent = derivatives[index] * length
        end_tangent = derivatives[index + 1] * length
        for step_index in range(1, steps + 1):
            t = step_index / steps
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            smoothed.append(
                h00 * start
                + h10 * start_tangent
                + h01 * end
                + h11 * end_tangent
            )

    return normalize_joint_trajectory(
        smoothed,
        max_joint_step=max_joint_step,
    )


def resample_joint_trajectory_by_task_space_arc_length(
    joint_frames: Iterable[np.ndarray],
    task_positions: Iterable[np.ndarray],
    *,
    max_task_step: float,
    max_joint_step: float,
    endpoint_ramp_frames: int = 6,
    terminal_ramp_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a joint path to near-uniform task-space translational speed.

    ``joint_frames`` describes the geometric path and ``task_positions`` is the
    corresponding FK position of the controlled link.  The returned path uses
    a short acceleration/deceleration ramp only at the complete path endpoints;
    its interior increments are uniform in task-space arc length.  A relaxed
    joint-step limiter may add frames only where the requested Cartesian speed
    would otherwise violate ``max_joint_step``.

    Optional ``terminal_ramp_frames`` uses a longer squared-sine deceleration
    only at the final endpoint, so tracking can settle while still approaching.
    It preserves the geometric path and both step limits.

    The second return value is the monotonically increasing source-path arc
    coordinate for each returned joint frame.  It can be used to attach phase
    labels without splitting and re-easing the trajectory at an intermediate
    waypoint.
    """
    if max_task_step <= 0.0:
        raise ValueError("max_task_step must be positive")
    if max_joint_step <= 0.0:
        raise ValueError("max_joint_step must be positive")
    if endpoint_ramp_frames < 0:
        raise ValueError("endpoint_ramp_frames must be non-negative")

    if terminal_ramp_frames is not None and terminal_ramp_frames < 0:
        raise ValueError("terminal_ramp_frames must be non-negative")

    joints = [np.asarray(frame, dtype=float) for frame in joint_frames]
    positions = [np.asarray(position, dtype=float) for position in task_positions]
    if not joints:
        return np.empty((0, 0)), np.empty((0,), dtype=float)
    if len(joints) != len(positions):
        raise ValueError("joint_frames and task_positions must have equal length")
    joint_shape = joints[0].shape
    position_shape = positions[0].shape
    if any(frame.shape != joint_shape for frame in joints[1:]):
        raise ValueError("all joint frames must have the same shape")
    if any(position.shape != position_shape for position in positions[1:]):
        raise ValueError("all task positions must have the same shape")
    if len(joints) == 1:
        return np.stack(joints, axis=0), np.zeros((1,), dtype=float)

    joint_array = np.stack(joints, axis=0)
    position_array = np.stack(positions, axis=0)
    source_arc = np.concatenate(
        [
            np.zeros((1,), dtype=float),
            np.cumsum(
                np.linalg.norm(np.diff(position_array, axis=0), axis=1),
                dtype=float,
            ),
        ]
    )
    total_arc = float(source_arc[-1])
    if total_arc <= 1e-10:
        normalized = normalize_joint_trajectory(
            joint_array,
            max_joint_step=max_joint_step,
        )
        return normalized, np.linspace(0.0, total_arc, len(normalized))

    # Remove zero-length task-space intervals before inverse arc-length lookup.
    keep = np.concatenate(
        [np.ones((1,), dtype=bool), np.diff(source_arc) > 1e-10]
    )
    lookup_arc = source_arc[keep]
    lookup_joints = joint_array[keep]
    if float(total_arc - lookup_arc[-1]) <= 1e-10:
        # A final in-place orientation/null-space change has zero translational
        # arc length. Keep the exact endpoint; the joint limiter below will add
        # zero-arc frames for that unavoidable in-place motion.
        lookup_joints[-1] = joint_array[-1]

    interval_count = max(1, int(np.ceil(total_arc / max_task_step)))
    while True:
        ramp_count = min(int(endpoint_ramp_frames), interval_count // 2)
        weights = np.ones((interval_count,), dtype=float)
        if ramp_count > 0:
            ramp_index = np.arange(1, ramp_count + 1, dtype=float)
            ramp = np.sin(
                0.5 * np.pi * ramp_index / float(ramp_count + 1)
            )
            weights[:ramp_count] = ramp
            weights[-ramp_count:] = ramp[::-1]
        if terminal_ramp_frames is not None:
            # Restore the old terminal weights, then taper only the final end.
            weights[ramp_count:] = 1.0
            terminal_count = min(int(terminal_ramp_frames), interval_count - ramp_count)
            if terminal_count:
                index = np.arange(terminal_count, 0, -1, dtype=float)
                weights[-terminal_count:] = (
                    np.sin(0.5 * np.pi * index / float(terminal_count + 1)) ** 2
                )
        increments = total_arc * weights / float(np.sum(weights))
        if float(np.max(increments)) <= max_task_step * (1.0 + 1e-12):
            break
        interval_count += 1

    target_arc = np.concatenate(
        [np.zeros((1,), dtype=float), np.cumsum(increments, dtype=float)]
    )
    target_arc[-1] = total_arc
    resampled = np.empty((len(target_arc), *joint_shape), dtype=float)
    flat_lookup = lookup_joints.reshape(len(lookup_joints), -1)
    flat_resampled = resampled.reshape(len(target_arc), -1)
    for joint_index in range(flat_lookup.shape[1]):
        flat_resampled[:, joint_index] = np.interp(
            target_arc,
            lookup_arc,
            flat_lookup[:, joint_index],
        )
    resampled[0] = joint_array[0]
    resampled[-1] = joint_array[-1]

    limited_frames: list[np.ndarray] = [resampled[0]]
    limited_arc: list[float] = [0.0]
    for index in range(1, len(resampled)):
        start = limited_frames[-1]
        end = resampled[index]
        delta = end - start
        segments = max(
            1,
            int(np.ceil(float(np.max(np.abs(delta))) / max_joint_step)),
        )
        start_arc = limited_arc[-1]
        end_arc = float(target_arc[index])
        for segment_index in range(1, segments + 1):
            alpha = segment_index / segments
            limited_frames.append(start + alpha * delta)
            limited_arc.append((1.0 - alpha) * start_arc + alpha * end_arc)

    limited_frames[-1] = joint_array[-1].copy()
    limited_arc[-1] = total_arc
    return np.stack(limited_frames, axis=0), np.asarray(limited_arc, dtype=float)


__all__ = [
    "normalize_joint_trajectory",
    "resample_joint_trajectory_by_task_space_arc_length",
    "smooth_joint_trajectory",
    "task_space_path_metrics",
]
