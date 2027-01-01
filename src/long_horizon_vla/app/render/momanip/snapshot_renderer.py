"""Momanip snapshot renderer with component-exact robot link resolution."""

import numpy as np
from long_horizon_vla.runtime.isaac_renderer import RenderSimulator
from long_horizon_vla.common.quaternion import xyzw_to_wxyz

from .robot_link_paths import resolve_robot_link_path


class MomanipSnapshotRenderer(RenderSimulator):
    def add_sensor(self, sensor_config):
        from .camera_projection import prepare_camera
        source, mapping = prepare_camera(sensor_config)
        path = super().add_sensor(source)
        if mapping is not None:
            self.get_sensor(path)._momanip_native_camera_map = mapping
        return path

    def _resolve_robot_link_prim_path(self, prim_path_in_snapshot):
        import isaacsim.core.utils.prims as prim_utils
        from pxr import Usd

        def descendants(root):
            prim = prim_utils.get_prim_at_path(root)
            return (str(child.GetPath()) for child in Usd.PrimRange(prim))

        return resolve_robot_link_path(
            prim_path_in_snapshot,
            self._robots,
            prim_utils.is_prim_path_valid,
            descendants,
        )

    def _set_rigid_body_state_of_robot(self, state):
        # Legacy snapshots must share the same resolver as indexed snapshots.
        handle = self._resolve_rigid_prim_handle(state.prim_path)
        if handle is not None:
            handle.set_world_pose(
                position=np.asarray(state.position),
                orientation=xyzw_to_wxyz(np.asarray(state.orientation)),
            )
