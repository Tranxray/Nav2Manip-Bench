"""Isaac raster sampling on the shared native-camera projection map."""

import numpy as np

from long_horizon_vla.runtime.camera_projection import (
    PROJECTION_KEY as PROJECTION_KEY,
    prepare_camera as prepare_camera,
)


def remap_sensor_data(sensor, data, *, discrete=False):
    mapping = getattr(sensor, '_momanip_native_camera_map', None)
    if mapping is None or data is None:
        return data
    import cv2
    a = np.asarray(data)
    # Nearest preserves segmentation IDs and depth discontinuities; depth remains Z.
    if discrete:
        # OpenCV remap does not support uint32 segmentation IDs.
        mx, my = mapping
        result = a[np.rint(my).astype(np.intp), np.rint(mx).astype(np.intp)]
    else:
        result = cv2.remap(a, *mapping, cv2.INTER_LINEAR)
    if a.ndim == 3 and a.shape[-1] == 1 and result.ndim == 2:
        result = result[..., None]
    return result
