"""Third-person diagnostic video for a certified problem.

A fresh physics process restores the initial state and draws each 40 Hz
certificate state from a camera above and behind the robot. The four
evaluation streams and certificate verdict remain unchanged.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark import config as bconfig
from long_horizon_vla.benchmark import evalworld
from long_horizon_vla.benchmark import state_io

# Size the geometry buffer to the model so large scenes retain all
# platforms. Check occlusion from the robot before moving the eye.
# v6: classic GL uploads every texture but draws only the RGB material role.
# Auxiliary one-channel roughness/metallic maps from Assets Lab therefore
# crashed context creation. Alias only those unused uploads in this disposable
# review world; RGB bindings, texture bytes and physics stay unchanged.
THIRD_PERSON_VERSION = "benchmark_third_person_v6"
# Production third_view_rgb_camera (env/momanip_env.py): offset in the robot
# base_link frame and the USD-axes rotation, read as (x, y, z, w). That reading
# gives a camera without roll looking forward-down (about 44 degrees); the
# other one would be upside down. A USD camera looks along its -Z axis.
CAMERA_TRANSLATION = (-1.0, 0.5, 2.0)
CAMERA_ROTATION_XYZW = (-0.21736, 0.32169, 0.76359, -0.51595)
TRACE_HZ = 40
FRAME_STRIDE = 2  # 20 fps, the dataset video rate (render.RENDER_FPS)
WIDTH, HEIGHT = 640, 480
FOVY_DEG = 75.0
LOOK_DISTANCE_M = 2.5
VIDEO_NAME = "third_person.mp4"
VISIBLE_GROUPS = (0, 1, 2)  # MuJoCo's default rendered geom groups
PLATFORM_HINT = "Platform"
ROBOT_ANCHOR_HEIGHT_M = 1.0  # above base_link: the chest, clear of low platforms
MIN_EYE_DISTANCE_M = 0.8
WALL_MARGIN_M = 0.15
# Azimuth offsets (deg) tried when a wall would pull the eye nearer than
# ORBIT_PULLED_FRACTION of the look distance; the eye turns at most
# ORBIT_STEP_DEG per frame (80 deg/s at 20 fps) so the view does not jump.
ORBIT_OFFSETS_DEG = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0)
ORBIT_PULLED_FRACTION = 0.7
ORBIT_STEP_DEG = 4.0


def quat_xyzw_matrix(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def camera_forward() -> np.ndarray:
    """Viewing direction of the production camera in the base frame."""
    return quat_xyzw_matrix(CAMERA_ROTATION_XYZW) @ np.array([0.0, 0.0, -1.0])


def free_camera(base_pos, base_rot, *, distance: float = LOOK_DISTANCE_M) -> dict[str, Any]:
    """MuJoCo free-camera parameters reproducing the production camera pose.

    A free camera sits at ``lookat - distance * forward`` with
    ``forward = (cos el cos az, cos el sin az, sin el)`` and no roll, which
    matches the production camera (its up vector is world-up projected).
    """
    rot = np.asarray(base_rot, dtype=float).reshape(3, 3)
    eye = np.asarray(base_pos, dtype=float) + rot @ np.asarray(CAMERA_TRANSLATION)
    forward = rot @ camera_forward()
    forward = forward / np.linalg.norm(forward)
    return {"eye": eye, "lookat": eye + distance * forward, "distance": float(distance),
            "azimuth": math.degrees(math.atan2(forward[1], forward[0])),
            "elevation": math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0))))}


def orbit_eye(lookat, distance: float, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Free-camera eye: ``lookat - distance * forward(az, el)``."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return np.asarray(lookat, dtype=float) - float(distance) * forward


def pulled_eye(anchor, eye, fraction: float) -> np.ndarray:
    """The eye moved towards the robot, ``fraction`` of the way out from ``anchor``."""
    anchor = np.asarray(anchor, dtype=float)
    return anchor + float(fraction) * (np.asarray(eye, dtype=float) - anchor)


def orbit_target(clearance, target: float, full: float) -> float:
    """Azimuth offset to steer to; ``clearance(offset)`` is the unobstructed eye distance.

    The production azimuth while its view is open enough, then the offset
    already steered to, else the most open offset (the smallest turn on ties).
    """
    for offset in (0.0, target):
        if clearance(offset) >= ORBIT_PULLED_FRACTION * full:
            return offset
    return max(ORBIT_OFFSETS_DEG, key=lambda o: (round(min(clearance(o), full), 1), -abs(o)))


def orbit_step(current: float, target: float) -> float:
    return current + float(np.clip(target - current, -ORBIT_STEP_DEG, ORBIT_STEP_DEG))


def renderer_max_geom(ngeom: int) -> int:
    """Visual geoms the scene buffer must hold: every model geom plus decor."""
    return max(10000, int(ngeom) + 1000)


def base_link_body(model, base_joint_qpos: int) -> int:
    """The robot base_link body (production camera parent) of the base joints."""
    import mujoco

    joints = [j for j in range(model.njnt) if int(model.jnt_qposadr[j]) == int(base_joint_qpos)]
    if len(joints) != 1:
        raise RuntimeError(f"base joint at qpos {base_joint_qpos} not unique: {joints}")
    root = int(model.jnt_bodyid[joints[0]])
    for body in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if name.split("/")[-1] != "base_link":
            continue
        parent = body
        while parent > 0 and parent != root:
            parent = int(model.body_parentid[parent])
        if parent == root:
            return body
    return root


def robot_bodies(model, root: int) -> set[int]:
    """Bodies of the robot: the subtree of its base joint body."""
    bodies = set()
    for body in range(model.nbody):
        parent = body
        while parent > 0 and parent != root:
            parent = int(model.body_parentid[parent])
        if parent == root:
            bodies.add(body)
    return bodies


def show_platforms(model) -> dict[str, Any]:
    """Draw the benchmark platforms (target, context, C3 obstacle) in review.

    Their geoms are outside the rendered groups or transparent in the physics
    model (the photoreal renderer draws them from USD), so the replay showed
    the objects floating. Display-only edits of this review process's model.
    """
    import mujoco

    stats = {"geoms": 0, "regrouped": 0, "made_opaque": 0, "groups": {}}
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or ""
        if PLATFORM_HINT not in name:
            continue
        stats["geoms"] += 1
        group = int(model.geom_group[geom])
        stats["groups"][str(group)] = stats["groups"].get(str(group), 0) + 1
        if group not in VISIBLE_GROUPS:
            model.geom_group[geom] = 2
            stats["regrouped"] += 1
        if float(model.geom_rgba[geom][3]) < 0.5:
            model.geom_rgba[geom] = (0.72, 0.58, 0.42, 1.0)
            stats["made_opaque"] += 1
    return stats


def unobstructed_distance(model, data, lookat, eye, robot: set[int]) -> float:
    """Distance from ``lookat`` towards ``eye`` before a non-robot geom."""
    import mujoco

    vec = np.asarray(eye, dtype=float) - np.asarray(lookat, dtype=float)
    full = float(np.linalg.norm(vec))
    vec = vec / full
    start, travelled = np.asarray(lookat, dtype=float).copy(), 0.0
    groups = np.array([1 if g in VISIBLE_GROUPS else 0 for g in range(6)], dtype=np.uint8)
    geom = np.zeros(1, dtype=np.int32)
    for _ in range(32):
        hit = mujoco.mj_ray(model, data, start, vec, groups, 1, -1, geom)
        if hit < 0 or travelled + hit >= full:
            return full
        if int(model.geom_bodyid[geom[0]]) not in robot:
            return max(MIN_EYE_DISTANCE_M, travelled + hit - WALL_MARGIN_M)
        step = hit + 1e-3
        start, travelled = start + step * vec, travelled + step
    return full


class Mp4Writer:
    """H.264/yuv420p MP4 (browser playable) through an ffmpeg binary or PyAV."""

    def __init__(self, path: Path, *, width: int, height: int, fps: int):
        self.path, self.frames = Path(path), 0
        self._process = self._container = self._stream = None
        executable = shutil.which("ffmpeg")
        if executable is None:
            try:
                import imageio_ffmpeg
                executable = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                executable = None
        if executable:
            self.encoder = f"ffmpeg:{executable}"
            self._process = subprocess.Popen(
                [executable, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
            return
        import av

        self.encoder = "pyav:libx264"
        self._container = av.open(str(self.path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=fps)
        self._stream.width, self._stream.height, self._stream.pix_fmt = width, height, "yuv420p"

    def write(self, rgb: np.ndarray) -> None:
        frame = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        if self._process is not None:
            self._process.stdin.write(frame.tobytes())
        else:
            import av
            for packet in self._stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                self._container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        if self._process is not None:
            self._process.stdin.close()
            if self._process.wait(timeout=600) != 0:
                raise RuntimeError(f"ffmpeg exited with {self._process.returncode}")
        elif self._container is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()


def classic_texture_compatibility(model) -> dict[str, Any]:
    """Make unused auxiliary maps uploadable by classic GL, entirely in memory.

    MuJoCo classic render_gl3.c::settexture reads only mjTEXROLE_RGB, while
    render_context.c::makeTexture uploads all maps and rejects channels !=3/4.
    No material bindings or pixel bytes are changed, and an unsupported RGB
    map is rejected rather than changing its appearance.
    """
    import mujoco

    result = {"aliased_auxiliary": []}
    if not hasattr(model, 'tex_nchannel'):
        return result
    bad = [i for i in range(model.ntex) if int(model.tex_nchannel[i]) not in (3, 4)]
    if not bad:
        return result
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    used_rgb = set(int(i) for i in model.mat_texid[:, rgb] if i >= 0)
    tex2d = int(mujoco.mjtTexture.mjTEXTURE_2D)
    if used_rgb.intersection(bad) or any(int(model.tex_type[i]) != tex2d for i in bad):
        raise ValueError('Classic GL cannot preserve an unsupported RGB/skybox texture')
    supported = [i for i in range(model.ntex) if i not in bad and int(model.tex_type[i]) == tex2d]
    if not supported:
        raise ValueError('No supported RGB texture buffer for auxiliary GL uploads')
    source = min(supported, key=lambda i: int(model.tex_width[i]) * int(model.tex_height[i]))
    fields = ('tex_adr', 'tex_width', 'tex_height', 'tex_nchannel', 'tex_type', 'tex_colorspace')
    for i in bad:
        result['aliased_auxiliary'].append({
            'texture': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, i),
            'texture_id': i, 'original_channels': int(model.tex_nchannel[i]), 'upload_alias_id': source})
        for field in fields:
            values = getattr(model, field)
            values[i] = values[source]
    return result


def render_video(run_dir: Path, candidate: Path, attempt: Path) -> dict[str, Any]:
    """Body of the ``render-stage --stage third_person`` process."""
    import mujoco

    from long_horizon_vla.benchmark import certify as cert_mod
    from long_horizon_vla.benchmark import runtime as rt

    record = bconfig.read_json(candidate / "candidate.json")
    cert = bconfig.read_json(candidate / "certify.json")
    prepared = bconfig.read_json(run_dir / "prepared.json")
    bench = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json")["benchmark"]
    commands = state_io.load_commands(candidate / "certificate")
    trace = state_io.load_trace(candidate / "certificate" / "trace.npz")
    external_root = bconfig.read_json(run_dir / "tracks" / record["track"] / "collection.json").get("n3_external_assets_root")
    binding = evalworld.bind(candidate / "dataset", bundle=Path(prepared["asset_bundle_root"]),
                             runtime=attempt / "eval_runtime", scene=record["scene"],
                             split=prepared.get("split"),
                             external_n3_assets_root=(Path(external_root) if external_root else None))
    world = evalworld.build(binding, candidate / "dataset", seed=record["seed"],
                            max_steps=cert_mod._steps_limit(bench, len(commands), 0.025))
    result: dict[str, Any] = {"key": record["key"], "passed": False}
    try:
        evalworld.restore(world, seed=record["seed"])
        initial = cert_mod._initial_record(world)
        result["initial_state_sha256_match"] = initial["state_sha256"] == cert["initial_state_sha256"]
        _, model, data = rt._mj(world.env)
        result['texture_compatibility'] = classic_texture_compatibility(model)
        after_textures = cert_mod._initial_record(world)
        result['texture_compatibility_state_unchanged'] = cert_mod._same_initial(initial, after_textures)['identical']
        if not result['texture_compatibility_state_unchanged']:
            raise RuntimeError('Review texture compatibility changed the restored physical state')
        qpos = np.asarray(trace["qpos"])
        tail_trace = candidate / "certificate" / "tail_trace.npz"
        if (cert.get("tail") or {}).get("trace_sha256") and tail_trace.is_file():
            # On to rest after the success step.
            qpos = np.concatenate([qpos, np.asarray(state_io.load_trace(tail_trace)["qpos"])])
            result["tail_rows"] = int(len(qpos) - len(trace["qpos"]))
        if qpos.ndim != 2 or qpos.shape[1] != model.nq:
            raise RuntimeError(f"trace qpos {qpos.shape} does not match model nq {model.nq}")
        base_qpos = rt.base_qpos_addresses(world.env)["base_x_joint"]
        body = base_link_body(model, base_qpos)
        root = int(model.jnt_bodyid[[j for j in range(model.njnt)
                                     if int(model.jnt_qposadr[j]) == int(base_qpos)][0]])
        robot = robot_bodies(model, root)
        result["camera_body"] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        result["platform_geoms"] = show_platforms(model)
        model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
        model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
        pulled = orbited = 0
        target = offset = 0.0
        # Review-only process: the offscreen buffer and field of view of this
        # world's model are display settings and the world is discarded.
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), WIDTH)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), HEIGHT)
        model.vis.global_.fovy = FOVY_DEG
        result["model_ngeom"] = int(model.ngeom)
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH, max_geom=renderer_max_geom(model.ngeom))
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        writer = Mp4Writer(attempt / VIDEO_NAME, width=WIDTH, height=HEIGHT, fps=TRACE_HZ // FRAME_STRIDE)
        try:
            for index, row in enumerate(qpos[::FRAME_STRIDE]):
                data.qpos[:] = row
                data.qvel[:] = 0.0
                mujoco.mj_forward(model, data)
                pose = free_camera(data.xpos[body], data.xmat[body])

                anchor = data.xpos[body] + np.array([0.0, 0.0, ROBOT_ANCHOR_HEIGHT_M])

                def eye_at(o, pose=pose):
                    return orbit_eye(pose["lookat"], pose["distance"], pose["azimuth"] + o, pose["elevation"])

                def clearance(o, pose=pose):
                    # Scaled to the look distance, as orbit_target compares it.
                    eye = eye_at(o)
                    full = float(np.linalg.norm(eye - anchor))
                    return pose["distance"] * unobstructed_distance(model, data, anchor, eye, robot) / full

                target = orbit_target(clearance, target, pose["distance"])
                offset = orbit_step(offset, target)
                distance = clearance(offset)
                pulled += distance < pose["distance"]
                orbited += offset != 0.0
                eye = pulled_eye(anchor, eye_at(offset), distance / pose["distance"])
                # The view direction stays the production one; only the eye moves.
                camera.lookat[:] = eye + pose["lookat"] - eye_at(offset)
                camera.distance, camera.azimuth, camera.elevation = (
                    pose["distance"], pose["azimuth"] + offset, pose["elevation"])
                renderer.update_scene(data, camera)
                image = renderer.render()
                if index == 0:
                    import cv2
                    cv2.imwrite(str(attempt / "third_person_first_frame.png"),
                                cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                writer.write(image)
        finally:
            writer.close()
            renderer.close()
        result.update(eye_pulled_in_frames=int(pulled), eye_orbited_frames=int(orbited), video=VIDEO_NAME, frames=writer.frames, encoder=writer.encoder,
                      fps=TRACE_HZ // FRAME_STRIDE, size=[WIDTH, HEIGHT], trace_rows=int(len(qpos)))
        result["passed"] = bool(writer.frames > 0 and (attempt / VIDEO_NAME).stat().st_size > 0)
    finally:
        world.env.close()
    return result


def current(result: dict[str, Any] | None, binding: dict[str, Any]) -> bool:
    return bool(result and result.get("version") == THIRD_PERSON_VERSION
                and result.get("certificate_trace_sha256") == binding["certificate_trace_sha256"]
                and result.get("certificate_tail_sha256") == binding.get("certificate_tail_sha256")
                and result.get("certificate_version") == binding["certificate_version"])


def video_path(candidate: Path) -> Path | None:
    """The current, passed third-person video of a candidate, if any."""
    from long_horizon_vla.benchmark import render as render_mod

    final = Path(candidate) / "third_person.json"
    if not final.is_file():
        return None
    result = bconfig.read_json(final)
    if not (result.get("passed") and current(result, render_mod.certificate_binding(Path(candidate)))):
        return None
    path = Path(candidate) / result["attempt"] / result["video"]
    return path if path.is_file() else None


def third_person_candidate(project: Path, run_dir: Path, candidate: Path, *, physics_python: str,
                           timeout: float = 3600) -> dict[str, Any]:
    """One fresh process per candidate, once per version and certificate."""
    from long_horizon_vla.benchmark import render as render_mod

    final = candidate / "third_person.json"
    binding = render_mod.certificate_binding(candidate)
    if final.is_file():
        previous = bconfig.read_json(final)
        if current(previous, binding):
            return previous
        tag = f"{previous.get('version')}-{str(previous.get('certificate_trace_sha256') or 'nocert')[:12]}"
        superseded = candidate / 'third_person' / f'superseded-{tag}.json'
        if not superseded.exists():
            bconfig.write_json(superseded, previous)
    attempt = candidate / "third_person" / f"attempt-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    attempt.mkdir(parents=True)
    result: dict[str, Any] = {"key": candidate.name, "version": THIRD_PERSON_VERSION, **binding,
                              "attempt": attempt.relative_to(candidate).as_posix(), "passed": False}
    started = time.monotonic()
    try:
        render_mod._run([physics_python, "-u", project / "tools" / "momanip_benchmark.py", "render-stage",
                         "--stage", "third_person", "--run-dir", run_dir, "--candidate", candidate,
                         "--attempt", attempt], attempt / "third_person.log", timeout)
        stage = bconfig.read_json(attempt / "third_person.json")
        result.update({k: v for k, v in stage.items() if k not in ("key",)})
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"[:800]
        result["traceback"] = traceback.format_exc()
    result["wall_s"] = time.monotonic() - started
    bconfig.write_json(attempt / "result.json", result)
    bconfig.write_json(final, result)
    print(json.dumps({k: result.get(k) for k in ("key", "passed", "reason", "frames", "wall_s")}), flush=True)
    return result
