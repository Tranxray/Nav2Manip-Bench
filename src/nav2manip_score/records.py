"""Consistency checks for saved evaluation records. No simulator dependencies."""
import array
from functools import lru_cache
import hashlib
import math
import re
import sys
import zipfile
import zlib

from nav2manip_score import protocol

INPUT_ERRORS = (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, AttributeError)
VIOLATION_KINDS = ("pushed_object", "scene_contact_over_threshold", "self_collision",
                   "cylinder_movable_overlap", "cylinder_switch_overlap")


def check_policy_digest(pid, digest):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"{pid}: missing or invalid policy metadata digest")


def policy_identity(row):
    """A user-declared experiment identity, separate from the server handshake."""
    identity = row.get("policy_identity", {})
    if (not isinstance(identity, dict) or set(identity) - {"policy_name", "checkpoint_id", "normalization_id"}
            or any(not isinstance(v, str) or not v.strip() for v in identity.values())):
        raise ValueError("Invalid policy identity")
    return tuple(sorted(identity.items()))


def check_handoff(pid, row):
    """A zero-based switch index is also the count of preceding cylinder steps."""
    cylinder = row.get("cylinder")
    if not isinstance(cylinder, dict) or "switched_at" not in cylinder:
        raise ValueError(f"{pid}: missing cylinder handoff evidence")
    switch = cylinder["switched_at"]
    prefix = cylinder.get("steps")
    total = row["steps"]
    if (type(prefix) is not int or not 0 <= prefix <= total
            or (switch is None and prefix != total)
            or (switch is not None and (type(switch) is not int or switch != prefix))):
        raise ValueError(f"{pid}: inconsistent cylinder prefix or switch index")
    stuck = row["benchmark_metrics"].get("navigation_stuck")
    if stuck is not None and (not isinstance(stuck, dict) or stuck.get("cylinder_steps") != prefix
                              or stuck.get("switched_at") != switch):
        raise ValueError(f"{pid}: cylinder handoff disagrees with navigation metrics")
    if row.get("failure_reason") == "cylinder_switch_overlap" and switch != total:
        raise ValueError(f"{pid}: rejected cylinder handoff must follow the last executed step")
    if row["task_success"]:
        hold = row["final_info"]["lift_success_steps"]
        if switch is None or total - prefix < max(hold, protocol.HOLD_STEPS):
            raise ValueError(f"{pid}: insufficient physical contact steps after cylinder handoff")


def check_navigation(pid, row):
    entered = row.get("navigation_entered_target_3m")
    step = row.get("navigation_entered_target_3m_step")
    first = row.get("navigation_entered_target_3m_distance_m")
    minimum = row.get("navigation_minimum_target_distance_m")
    if (type(minimum) not in (float, int) or not math.isfinite(minimum) or minimum < 0
            or entered is not (minimum <= 3.0)
            or (entered and (type(step) is not int or not 0 <= step <= row["steps"]
                             or type(first) not in (float, int) or not minimum <= first <= 3.0))
            or (not entered and (step is not None or first is not None))):
        raise ValueError(f"{pid}: inconsistent navigation measurements")


def check_navigation_start(pid, row, target_xy, base_xy):
    """Check S0 independently of the submitted target and trajectory."""
    target = row.get("navigation_target_world_xy")
    if (not isinstance(target, list) or len(target) != 2 or len(target_xy) != 2
            or any(type(x) not in (int, float) for x in target)
            or not math.dist(target, target_xy) <= 1e-12):
        raise ValueError(f"{pid}: incorrect navigation target XY")
    distance = math.dist(base_xy, target_xy)
    first = row["navigation_entered_target_3m_step"]
    if (row["navigation_minimum_target_distance_m"] > distance + 1e-12
            or (first == 0) != (distance <= 3.0)
            or (first == 0 and not math.isclose(row["navigation_entered_target_3m_distance_m"],
                                                distance, rel_tol=0, abs_tol=1e-12))):
        raise ValueError(f"{pid}: navigation measurements disagree with initial state")


def check_final_grasp(pid, row):
    """Validate v5 terminal evidence shared by scoring and resume."""
    if row["steps"] < protocol.HOLD_STEPS or row.get("final_grasped") is not True:
        raise ValueError(f"{pid}: completion requires at least five steps and a final grasp")
    final = row.get("final_info")
    required = ("success", "grasped", "final_grasp_stable", "right_gripper_target_contact",
                "bilateral_gripper_target_contact", "lifted_once", "eef_at_rest")
    if (not isinstance(final, dict) or any(final.get(k) is not True for k in required)
            or final.get("closed_loop_grasp_release_steps") != 0
            or type(final.get("lift_success_steps")) is not int
            or not protocol.HOLD_STEPS <= final["lift_success_steps"] <= row["steps"]):
        raise ValueError(f"{pid}: inconsistent final grasp evidence")
    for key, limit in (("object_tcp_rel_pos_window_spread", protocol.MAX_GRASP_TRANSLATION_M),
                       ("object_tcp_rel_rot_window_spread_rad", protocol.MAX_GRASP_ROTATION_RAD)):
        spread = final.get(key)
        if type(spread) not in (int, float) or not 0 <= spread <= limit + 1e-12:
            raise ValueError(f"{pid}: inconsistent final grasp evidence for {key}")


def check_outcome(pid, row):
    """Compare independent fields recorded by the evaluator, without inferring physics."""
    violations = row["violations"]
    violated = violations["violated"]
    completed = row["task_success"]
    if (type(violated) is not bool or type(completed) is not bool
            or row["pass"] is not (completed and not violated)):
        raise ValueError(f"{pid}: inconsistent verdict")

    collisions = row["benchmark_metrics"]["collisions"]
    kinds = collisions["kinds"]
    if not isinstance(kinds, dict) or not all(type(kinds.get(k)) is bool for k in VIOLATION_KINDS):
        raise ValueError(f"{pid}: invalid collision kinds")
    # A light scene contact counts towards collisions.any, but is not a violation.
    prohibited = any(kinds[k] for k in VIOLATION_KINDS)
    if violated != bool(prohibited or violations.get("unresolved_watched") or violations.get("cylinder_violations")):
        raise ValueError(f"{pid}: violation flag disagrees with collision kinds")
    for field, kind in (("moved", "pushed_object"), ("robot_contact_violations", "scene_contact_over_threshold")):
        if field in violations and (not isinstance(violations[field], list) or bool(violations[field]) != kinds[kind]):
            raise ValueError(f"{pid}: inconsistent violations.{field}")
    if violations.get("self_collision_detected", kinds["self_collision"]) is not kinds["self_collision"]:
        raise ValueError(f"{pid}: inconsistent self_collision_detected")
    if "self_collision_safety" in violations:
        if (violations["self_collision_safety"]["failure"] is not None) != kinds["self_collision"]:
            raise ValueError(f"{pid}: inconsistent self-collision safety record")

    reason = row.get("failure_reason")
    final = row.get("final_info", {})
    if kinds["cylinder_switch_overlap"] != (reason == "cylinder_switch_overlap"):
        raise ValueError(f"{pid}: inconsistent switch overlap")
    if (not isinstance(final, dict) or final.get("success", completed) is not completed
            or final.get("failure_reason") not in (None, reason)
            or (completed and (reason is not None or row.get("truncated", False) is not False
                               or row.get("terminated", True) is not True))
            or (not completed and (not isinstance(reason, str) or not reason.strip()))):
        raise ValueError(f"{pid}: inconsistent final outcome")
    if (row.get("time_limit_reached", reason == "time_limit") is not (reason == "time_limit")
            or (reason == "time_limit" and row.get("truncated", True) is not True)):
        raise ValueError(f"{pid}: inconsistent timeout flag")
    stable = final.get("final_grasp_stable", final.get("grasped"))
    flag = row.get("final_grasped")
    if ((stable is not None and type(stable) is not bool)
            or (flag is not stable and not (stable is None and flag is False))):
        raise ValueError(f"{pid}: final_grasped disagrees with final grasp evidence")
    if completed:
        check_final_grasp(pid, row)
    check_handoff(pid, row)
    check_navigation(pid, row)
    policy_identity(row)
    duration = row.get("duration_s")
    if (type(duration) not in (float, int) or not math.isfinite(duration)
            or not math.isclose(duration, row["steps"] * row["protocol"]["control_dt"], rel_tol=1e-12)):
        raise ValueError(f"{pid}: inconsistent duration_s")


def check_reach_samples(row, xy, target_xy):
    """Verify each reported event, allowing only roundoff in reconstructed XY."""
    pid = row["problem_id"]
    check_navigation_start(pid, row, target_xy, xy[0])
    distances = [math.dist(point, target_xy) for point in xy]
    first = row["navigation_entered_target_3m_step"]
    actual_first = next((i for i, value in enumerate(distances) if value <= 3.0), None)
    if (first != actual_first
            or abs(min(distances) - row["navigation_minimum_target_distance_m"]) > 1e-12
            or (first is not None and
                abs(distances[first] - row["navigation_entered_target_3m_distance_m"]) > 1e-12)):
        raise ValueError(f"{pid}: inconsistent Reach step, first distance or minimum")


@lru_cache(maxsize=1)
def _control_clock():
    # Accumulate the simulation clock tick by tick, exactly as in the reference engine.
    clock = [0.0]
    for _ in range(int(max(protocol.TIME_LIMITS_S.values()) * protocol.CONTROL_HZ)):
        t = clock[-1]
        for _ in range(100):
            t += 0.0005
        clock.append(t)
    return clock


def _check_planar_trace(row, arrays, start):
    pid = row["problem_id"]
    q, nq = arrays["qpos.npy"]
    v, nv = arrays["qvel.npy"]
    times, _ = arrays["time.npy"]
    if nq < nv or nv != 36 + 6 * (nq - nv):
        raise ValueError(f"{pid}: inconsistent G1 state dimensions")
    if list(times) != _control_clock()[:len(times)]:
        raise ValueError(f"{pid}: inconsistent simulation time")
    # S0 is forwarded. Later observations precede the last integration tick.
    xy = [(q[0], q[1])]
    for i in range(1, len(times)):
        xy.append((q[i * nq] - 0.0005 * v[i * nv], q[i * nq + 1] - 0.0005 * v[i * nv + 1]))
    target, base = start
    if math.dist(xy[0], base) > 1e-12:
        raise ValueError(f"{pid}: incorrect initial base position")
    check_reach_samples(row, xy, target)
    length = math.fsum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
    tolerance = (4 * sum(math.ulp(x) + math.ulp(y) for x, y in xy)
                 + 2 * len(xy) * sys.float_info.epsilon * max(length, 1.0))
    if abs(length - row["benchmark_metrics"]["spl"]["path_length_m"]) > tolerance:
        raise ValueError(f"{pid}: path length disagrees with trace")


def verify_trace(path, pid, digest, steps, *, row=None, start=None):
    """Check the evaluator's NPZ envelope and reject non-finite samples without importing NumPy."""
    arrays = {}
    trace = path.with_name("trace.npz")
    if not trace.is_file():
        raise ValueError(f"{pid}: missing {trace}")
    with trace.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"{pid}: trace_sha256 mismatch")
        try:
            with zipfile.ZipFile(stream) as archive:
                if sorted(archive.namelist()) != ["qpos.npy", "qvel.npy", "time.npy"]:
                    raise ValueError(f"{pid}: invalid trace arrays")
                for item in archive.infolist():
                    with archive.open(item) as member:
                        # np.savez_compressed writes little-endian float64 arrays.
                        if member.read(8) != b"\x93NUMPY\x01\x00":
                            raise ValueError(f"{pid}: invalid NPY format in {item.filename}")
                        size = int.from_bytes(member.read(2), "little")
                        header = member.read(min(size, 4096))
                        shape = re.search(rb"'shape': \(([0-9]+), ?([0-9]*)\)", header)
                        if (size != len(header) or not shape or b"'descr': '<f8'" not in header
                                or int(shape[1]) != steps + 1
                                or bool(shape[2]) == (item.filename == "time.npy")):
                            raise ValueError(f"{pid}: inconsistent trace shape in {item.filename}")
                        width = int(shape[2] or 1)
                        if width < 1 or item.file_size != 10 + size + 8 * (steps + 1) * width:
                            raise ValueError(f"{pid}: invalid trace size in {item.filename}")
                        if start is not None:
                            if width > 4096 or b"'fortran_order': False" not in header:
                                raise ValueError(f"{pid}: unexpected trace layout")
                            arrays[item.filename] = (array.array("d"), width)
                        # Read bounded chunks so the ZIP CRC is also checked.
                        while chunk := member.read(65536):
                            values = array.array("d", chunk)
                            if sys.byteorder != "little":
                                values.byteswap()
                            if start is not None:
                                arrays[item.filename][0].extend(values)
                            if not all(map(math.isfinite, values)):
                                raise ValueError(f"{pid}: non-finite samples in {item.filename}")
        except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error) as exc:
            raise ValueError(f"{pid}: invalid trace archive") from exc
    if start is not None:
        _check_planar_trace(row, arrays, start)
