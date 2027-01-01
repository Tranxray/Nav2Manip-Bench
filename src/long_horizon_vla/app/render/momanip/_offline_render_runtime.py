"""Offline rendering of an evaluator recording, one problem per process."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark.config import read_json, write_json
from long_horizon_vla.common.kit_exit import exit_if_failed
from long_horizon_vla.runtime.events import EventContext, EventManager, EventScope

from .camera_paths import CAMERA_NAMES, camera_sensor_paths
from .camera_projection import remap_sensor_data
from .episode_assets import episode_lazy_asset_selection, validate_episode_asset_activation
from .local_video import rgb8, video_frames
from .render_replay import preload_recorded_state
from .scene_cleanup_replay import apply_scene_cleanup

PACKAGE_ROOT = Path(__file__).resolve().parents[3]


class SensorDataNotReady(RuntimeError):
    """A camera annotator has not yet produced its first image."""


def _as_numpy_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value)
    if array.size == 0:
        return None
    return array


def _ensure_depth_annotator(sensor: Any) -> None:
    camera = getattr(sensor, "camera", None)
    if camera is None:
        raise RuntimeError(f"sensor has no Isaac camera object: {sensor}")
    annotators = getattr(camera, "_custom_annotators", {})
    if "distance_to_image_plane" not in annotators:
        camera.add_distance_to_image_plane_to_frame()


def _ensure_segmentation_annotator(sensor: Any) -> None:
    camera = getattr(sensor, "camera", None)
    if camera is None:
        raise RuntimeError(f"sensor has no Isaac camera object: {sensor}")
    if getattr(sensor, "_lhvla_raw_instance_segmentation", False):
        return
    annotators = getattr(camera, "_custom_annotators", {})
    if "instance_segmentation" in annotators:
        remove_segmentation = getattr(
            camera,
            "remove_instance_segmentation_from_frame",
            None,
        )
        if callable(remove_segmentation):
            remove_segmentation()
        else:
            detach_annotator = getattr(camera, "detach_annotator", None)
            if callable(detach_annotator):
                detach_annotator("instance_segmentation")
    camera.add_instance_segmentation_to_frame()
    setattr(sensor, "_lhvla_raw_instance_segmentation", True)


def _read_depth(sensor: Any) -> np.ndarray:
    get_depth = getattr(sensor, "get_depth", None)
    if callable(get_depth):
        depth = _as_numpy_array(get_depth())
    else:
        _ensure_depth_annotator(sensor)
        camera = getattr(sensor, "camera", None)
        annotator = getattr(camera, "_custom_annotators", {}).get(
            "distance_to_image_plane"
        )
        if annotator is None:
            raise RuntimeError("distance_to_image_plane annotator is unavailable")
        depth = _as_numpy_array(annotator.get_data())
    if depth is None:
        raise SensorDataNotReady("depth sensor data is missing")
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 2:
        depth = depth[..., None]
    if depth.ndim != 3 or depth.shape[-1] != 1:
        raise RuntimeError(f"unexpected depth shape: {depth.shape}")
    return depth


def _read_segmentation(sensor: Any) -> tuple[np.ndarray, dict[str, Any]]:
    get_segmentation = getattr(sensor, "get_segmentation", None)
    if not callable(get_segmentation):
        raise RuntimeError(f"sensor does not support segmentation: {sensor}")
    _ensure_segmentation_annotator(sensor)
    payload = get_segmentation()
    if not isinstance(payload, dict):
        raise SensorDataNotReady("segmentation sensor data is missing")
    data = _as_numpy_array(payload.get("data"))
    if data is None:
        raise SensorDataNotReady("segmentation mask data is missing")
    if data.ndim == 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        raise RuntimeError(
            "segmentation annotator returned colorized RGB(A) data; expected raw "
            f"instance id mask, got shape {data.shape}"
        )
    if data.ndim != 2:
        raise RuntimeError(f"unexpected segmentation shape: {data.shape}")
    if not np.issubdtype(data.dtype, np.integer):
        raise RuntimeError(
            f"segmentation mask must contain integer ids; got dtype {data.dtype}"
        )
    if data.min() < 0 or data.max() > np.iinfo(np.uint32).max:
        raise ValueError("Instance IDs exceed uint32")
    data = data.astype(np.uint32, copy=False)
    info = payload.get("info")
    return data, info if isinstance(info, dict) else {}


def _camera_frame(sensor, *, depth, segmentation):
    data = _as_numpy_array(sensor.get_data())
    if data is None:
        raise SensorDataNotReady("RGB sensor data is missing")
    rgb = rgb8(remap_sensor_data(sensor, data))
    z = ids = None
    info = {}
    if depth:
        z = remap_sensor_data(sensor, _read_depth(sensor)[..., 0], discrete=True)
    if segmentation:
        raw_ids, info = _read_segmentation(sensor)
        ids = remap_sensor_data(sensor, raw_ids, discrete=True)
    return rgb, z, ids, info


def _read_frame(renderer, sensors, *, depth, segmentation):
    for attempt in range(60):
        try:
            return {name: _camera_frame(sensor, depth=depth, segmentation=segmentation)
                    for name, sensor in sensors.items()}
        except SensorDataNotReady:
            if attempt == 59:
                raise
            # Retry all cameras together without advancing physics.
            renderer.step(1, physics=False, render=True)


def _scene(root, episode_init):
    from long_horizon_vla.runtime.scene_config import InteractionType, SceneConfig

    scene = SceneConfig.model_validate(read_json(root / "scene.json"))
    _, paths = episode_lazy_asset_selection(episode_init)
    # Only instantiate the episode's assets. The other candidates are parked
    # outside the stage and may not even be distributed with this problem.
    candidates = ("/World/MomanipPick_", "/World/MomanipPlatform_")
    scene.objects = [o for o in scene.objects
                     if o.prim_path in paths or not o.prim_path.startswith(candidates)]
    validate_episode_asset_activation(episode_init, {"loaded": [o.prim_path for o in scene.objects]})
    apply_scene_cleanup(scene, episode_init)
    for obj in [*scene.objects, *scene.robots]:
        obj.interaction_type = InteractionType.GHOST
    return scene


def _render(renderer, snapshots, events, context, shard, config):
    """Render each pre-command observation, including the complete rest tail."""
    count = len(snapshots)
    depth = config["record_depth"]
    segmentation = config["record_segmentation"]
    sensors = {name: renderer.get_sensor(path)
               for name, path in camera_sensor_paths(renderer).items()}
    for sensor in sensors.values():
        if depth:
            _ensure_depth_annotator(sensor)
        if segmentation:
            _ensure_segmentation_annotator(sensor)
    total_luma = 0.0
    with video_frames(shard, fps=config["record_fps"], count=count,
                      depth=depth, segmentation=segmentation) as append:
        for index in range(count):
            context.step_count = index
            context.snapshot = snapshots.get(index)
            events.before_step(context)
            renderer.set_physics_snapshot(context.snapshot)
            if not index and config["episode_warmup_render_steps"]:
                renderer.step(config["episode_warmup_render_steps"], physics=False, render=True)
            renderer.step(config["record_per_render_step"], physics=False, render=True)
            frame = _read_frame(renderer, sensors, depth=depth, segmentation=segmentation)
            head_rgb = frame[CAMERA_NAMES[0]][0]
            total_luma += float(head_rgb.mean(axis=(0, 1)) @ [0.2126, 0.7152, 0.0722])
            append(frame)
            events.after_step(context)
        if not count or total_luma / count < config["minimum_episode_mean_head_luma"]:
            raise RuntimeError("Head camera failed exposure quality check")
        context.step_count = count
        events.after_episode(context)
    return total_luma / count


def run(args):
    from long_horizon_vla.randomize import load_events_from_config
    from long_horizon_vla.runtime.scene_config import RenderSimulatorConfig
    from long_horizon_vla.utils.momanip_eval_render import seed_pair_render_events
    from long_horizon_vla.utils.physics_snapshot_io import SnapshotReaderHDF5

    from .native_scene_replay import NativeSceneReplay, apply_native_render_scene
    from .scene_placeholders import hide_renderer_placeholders
    from .snapshot_renderer import MomanipSnapshotRenderer

    root = Path(args.sim_run_root).resolve()
    shard = Path(args.shard_path).resolve()
    meta = read_json(root / "metadata.json")
    episode_init = read_json(root / "episode.json")["episode_init"]
    config = read_json(Path(__file__).parent / args.offline_render_config)
    for key in ("record_fps", "record_depth", "record_segmentation", "record_per_render_step",
                "episode_warmup_render_steps", "event_config_path"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config["record_fps"] <= 0 or not math.isclose(config["record_fps"], meta["record_fps"]):
        raise ValueError("Render FPS must match the recorded observation clock")
    if config["record_per_render_step"] < 1 or config["episode_warmup_render_steps"] < 0:
        raise ValueError("Invalid render step count")
    event_path = PACKAGE_ROOT / "config" / config["event_config_path"]
    scene = _scene(root, episode_init)
    render_config = RenderSimulatorConfig(**config["render_simulator_overrides"])
    render_config.scene_config = scene
    kit = render_config.isaac_sim_config
    if kit.experience:
        from long_horizon_vla.common.kit_experience import DEFAULT
        path = PACKAGE_ROOT / kit.experience
        kit.experience = str(DEFAULT if path == DEFAULT else path.resolve(strict=True))

    with SnapshotReaderHDF5(root / "physics.h5") as snapshots:
        if not len(snapshots) or len(snapshots) != len(meta["phases"]):
            raise ValueError("Incomplete physics recording")
        renderer = MomanipSnapshotRenderer(render_config)
        try:
            renderer.initialize()
            scenes = (scene, renderer.config.scene_config)
            apply_native_render_scene(NativeSceneReplay(scene), renderer, episode_init,
                                      scene_configs=scenes)
            hide_renderer_placeholders(renderer, scenes)
            events = EventManager(events=load_events_from_config(event_path, scope=EventScope.RENDER))
            context = EventContext(renderer=renderer, scene_config=scene, render_config=render_config)
            events.startup(context)
            context.episode_id = meta["episode_id"]
            seed_pair_render_events(events.events, episode_init)
            preload_recorded_state(events.events, context.episode_id)
            events.before_episode(context)
            luma = _render(renderer, snapshots, events, context, shard, config)
            write_json(shard / "render.json", {
                "episode_id": context.episode_id, "events": events.dump_state(),
                "mean_head_luma": luma, "render_config": render_config.model_dump(mode="json"),
            })
        finally:
            # Isaac 5.1 may exit with status zero from close(), even during unwinding.
            exit_if_failed(sys.exc_info()[1])
            renderer.close()
