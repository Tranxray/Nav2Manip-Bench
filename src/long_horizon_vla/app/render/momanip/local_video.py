"""Stream one episode to RGB MP4s and lossless per-camera sensor arrays."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path

import h5py
import numpy as np

from long_horizon_vla.benchmark.config import write_json
from long_horizon_vla.utils.momanip_segmentation_metadata import (
    merge_segmentation_info, validate_segmentation_coverage,
)

from .camera_paths import CAMERA_NAMES


def video_path(root: Path, camera: str) -> Path:
    return root / "videos" / "chunk-000" / f"observation.rgbs.{camera}" / "episode_000000.mp4"


def rgb8(pixels):
    data = np.asarray(pixels)
    if data.ndim != 3 or data.shape[2] not in (3, 4) or not data.size:
        raise ValueError(f"Expected RGB or RGBA, got {data.shape}")
    data = data[..., :3]
    if data.dtype != np.uint8:
        if not np.isfinite(data).all():
            raise ValueError("Non-finite RGB values")
        scale = 255 if data.dtype.kind == "f" and data.max() <= 1 else 1
        data = np.clip(data * scale, 0, 255).astype(np.uint8)
    return data


@contextmanager
def video_frames(root: Path, *, fps: int, count: int, depth: bool, segmentation: bool):
    """Produce an append callback. Close every encoder before publishing metadata."""
    import cv2

    root.mkdir(parents=True, exist_ok=False)
    videos = {}
    sizes = {}
    labels = {}
    visible = {}
    index = 0
    with ExitStack() as stack:
        if depth or segmentation:
            sensors = stack.enter_context(h5py.File(root / "sensors.h5", "x"))
            sensors.attrs["fps"] = fps

        def append(frame):
            nonlocal index
            if index >= count:
                raise ValueError("Too many rendered frames")
            for name in CAMERA_NAMES:
                rgb, z, ids, info = frame[name]
                height, width = rgb.shape[:2]
                if index == 0:
                    # OpenCV truncates odd dimensions on many MP4 encoders.
                    if height % 2 or width % 2:
                        raise ValueError(f"Odd RGB dimensions for {name}")
                    path = video_path(root, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             float(fps), (width, height))
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open MP4 encoder for {name}")
                    videos[name] = writer
                    sizes[name] = (height, width)
                elif sizes[name] != (height, width):
                    raise ValueError(f"Resolution changed for {name}")
                videos[name].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                for kind, enabled, data, dtype in (
                    ("depth", depth, z, np.float32), ("segmentation", segmentation, ids, np.uint32),
                ):
                    if not enabled:
                        continue
                    if data.shape != (height, width) or data.dtype != dtype:
                        raise ValueError(f"{name} {kind} does not match RGB dimensions or dtype")
                    key = f"{kind}/{name}"
                    if index == 0:
                        sensors.create_dataset(key, shape=(count, height, width), dtype=dtype,
                                               chunks=(1, min(height, 256), min(width, 256)),
                                               compression="gzip", compression_opts=1, shuffle=True)
                    sensors[key][index] = data
                if segmentation:
                    merge_segmentation_info(labels, {name: info}, context=f"frame {index}")
                    visible.setdefault(name, set()).update(np.unique(ids).tolist())
            index += 1
            # Atomic publication also advances the render watchdog's directory mtime.
            write_json(root / "progress.json", {"frames": index})

        yield append
        if index != count or not index:
            raise ValueError(f"Expected {count} rendered frames, got {index}")
    result = {"frame_count": count, "fps": fps, "camera_sizes": sizes}
    if depth or segmentation:
        result["sensor_arrays"] = {
            "file": "sensors.h5", "depth": depth, "segmentation": segmentation,
            "depth_format": "float32_z_meters" if depth else None,
            "segmentation_format": "uint32_raw_instance_id" if segmentation else None,
        }
    if segmentation:
        result["sensor_arrays"].update(
            segmentation_info=labels,
            segmentation_label_validation=validate_segmentation_coverage(labels, visible),
        )
    write_json(root / "streams.json", result)
