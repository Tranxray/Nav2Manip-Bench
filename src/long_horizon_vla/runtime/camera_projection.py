"""Explicit native camera raster mapping for bundled image-aligned profiles.

The source uses equal focal lengths to avoid Isaac's anisotropic OpenCV issue.
Inverse Brown deprojection follows librealsense rs.cpp (10 iterations).
Legacy profiles without the opt-in info field retain their original renderer.
"""
from copy import deepcopy
import math
import numpy as np

PROJECTION_KEY = 'momanip_native_camera_projection'

def prepare_camera(config):
    if not (config.info or {}).get(PROJECTION_KEY):
        return config, None
    if config.info[PROJECTION_KEY] != 'native_raster_v1':
        raise ValueError('Unknown bundled camera projection contract')
    from types import SimpleNamespace
    target = SimpleNamespace(**config.info["momanip_native_output"])
    u, v = np.meshgrid(np.arange(target.width, dtype=float), np.arange(target.height, dtype=float))
    xo = (u - target.cx) / target.fx
    yo = (v - target.cy) / target.fy
    x, y = xo.copy(), yo.copy()
    d = list(target.distortion_coefficients or [])
    if any(d):
        if target.distortion_model != 'Inverse Brown Conrady' or len(d) != 5:
            raise ValueError('Native raster mapping requires zero D or 5-term Inverse Brown')
        for _ in range(10):
            r = x*x + y*y
            inv = 1 / (1 + ((d[4]*r + d[1])*r + d[0])*r)
            xq, yq = x/inv, y/inv
            dx = 2*d[2]*xq*yq + d[3]*(r + 2*xq*xq)
            dy = 2*d[3]*xq*yq + d[2]*(r + 2*yq*yq)
            x, y = (xo-dx)*inv, (yo-dy)*inv
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid camera ray mapping')
    source = deepcopy(config)
    c = source.sensor_config
    f = max(target.fx, target.fy)
    c.fx = c.fy = f
    c.cx, c.cy = .5 + 8 - f*x.min(), .5 + 8 - f*y.min()
    c.width = math.ceil(f*np.ptp(x)) + 17
    c.height = math.ceil(f*np.ptp(y)) + 17
    c.distortion_model = 'plumb_bob'
    c.distortion_coefficients = [0.0]*5
    c.projection_type = 'pinholeOpenCV'
    c.horizontal_fov = c.vertical_fov = None
    mx = (f*x + c.cx - .5).astype(np.float32)
    my = (f*y + c.cy - .5).astype(np.float32)
    if mx.min()<1 or my.min()<1 or mx.max()>c.width-2 or my.max()>c.height-2:
        raise ValueError('Native camera FOV exceeds overscan coverage')
    return source, (mx, my)
