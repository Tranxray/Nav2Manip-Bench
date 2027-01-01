"""Resolve dataset cameras from the renderer's actual sensor registration."""

CAMERA_NAMES = (
    "camera_front_head_left_rgb",
    "camera_front_head_right_rgb",
    "camera_left_wrist",
    "camera_right_wrist",
)


def camera_sensor_paths(renderer):
    result = {}
    for path, entry in renderer.sensors.items():
        name = entry["config"].name
        if name not in CAMERA_NAMES:
            continue
        if name in result:
            raise ValueError(f"Ambiguous dataset camera {name}: {result[name]}, {path}")
        result[name] = path
    missing = set(CAMERA_NAMES) - result.keys()
    if missing:
        raise ValueError(f"Missing dataset cameras: {sorted(missing)}")
    return {name: result[name] for name in CAMERA_NAMES}
