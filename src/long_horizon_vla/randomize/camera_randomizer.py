from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from long_horizon_vla.runtime.events import EventContext, RenderConfig, RenderEvent, RenderState

if TYPE_CHECKING:
    from long_horizon_vla.runtime.scene_config import RenderSimulatorConfig, RgbCameraConfig, SceneConfig

logger = logging.getLogger(__name__)


def _quat_mul_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_w, left_x, left_y, left_z = left
    right_w, right_x, right_y, right_z = right
    return np.array(
        [
            left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
            left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
            left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
            left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
        ],
        dtype=np.float64,
    )


@dataclass
class CameraRandomizerConfig(RenderConfig):
    enable: bool = True
    camera_name_allowlist: Sequence[str] | None = None
    sensor_config_path: str | None = None
    local_pos_offset_range: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ] = (
        (-0.01, 0.03),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    local_rot_rpy_offset_range: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ] = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )


@dataclass
class CameraRandomizerState(RenderState):
    prim_paths: list[str] = field(default_factory=list)
    local_pos_stack: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    local_quat_xyzw_stack: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), dtype=np.float64)
    )
    local_pos_offset: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    local_rot_rpy_offset: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )


class CameraRandomizer(RenderEvent[CameraRandomizerConfig, CameraRandomizerState]):
    StateModel = CameraRandomizerState

    def startup(self, context: EventContext) -> None:
        if context.renderer is None:
            raise RuntimeError("Renderer is unavailable for camera randomizer.")
        if context.scene_config is None:
            raise RuntimeError("Scene config is unavailable for camera randomizer.")
        if context.render_config is None:
            raise RuntimeError("Render config is unavailable for camera randomizer.")

        if self.config.sensor_config_path is not None:
            self._replace_scene_rgb_cameras_from_file(
                renderer=context.renderer,
                scene_config=context.scene_config,
                render_config=context.render_config,
            )

        prim_paths, local_pos_stack, local_quat_xyzw_stack = self._collect_camera_specs(
            context.scene_config
        )
        self.state.prim_paths = prim_paths
        self.state.local_pos_stack = local_pos_stack
        self.state.local_quat_xyzw_stack = local_quat_xyzw_stack
        self.state.local_pos_offset = np.zeros(local_pos_stack.shape, dtype=np.float64)
        self.state.local_rot_rpy_offset = np.zeros(
            local_pos_stack.shape, dtype=np.float64
        )

    def reset(self, context: EventContext) -> None:
        if not self.state.prim_paths:
            return
        if self.state.episode_id == context.episode_id:
            return

        self.state.episode_id = context.episode_id
        x_range, y_range, z_range = self.config.local_pos_offset_range
        roll_range, pitch_range, yaw_range = self.config.local_rot_rpy_offset_range
        for idx in range(self.state.local_pos_stack.shape[0]):
            self.state.local_pos_offset[idx] = np.array(
                [
                    float(self._rng.uniform(x_range[0], x_range[1])),
                    float(self._rng.uniform(y_range[0], y_range[1])),
                    float(self._rng.uniform(z_range[0], z_range[1])),
                ],
                dtype=np.float64,
            )
            self.state.local_rot_rpy_offset[idx] = np.array(
                [
                    float(self._rng.uniform(roll_range[0], roll_range[1])),
                    float(self._rng.uniform(pitch_range[0], pitch_range[1])),
                    float(self._rng.uniform(yaw_range[0], yaw_range[1])),
                ],
                dtype=np.float64,
            )

    def apply(self, context: EventContext) -> None:
        if context.renderer is None:
            raise RuntimeError("Renderer is unavailable for camera randomizer.")
        from transforms3d.euler import euler2quat

        for idx, prim_path in enumerate(self.state.prim_paths):
            sensor = context.renderer.get_sensor(prim_path)
            local_pos = self.state.local_pos_stack[idx].copy()
            local_pos += self.state.local_pos_offset[idx]
            local_quat_xyzw = self.state.local_quat_xyzw_stack[idx]
            local_quat_wxyz = np.asarray(local_quat_xyzw, dtype=np.float64)[
                [3, 0, 1, 2]
            ]
            delta_quat_wxyz = euler2quat(
                self.state.local_rot_rpy_offset[idx][0],
                self.state.local_rot_rpy_offset[idx][1],
                self.state.local_rot_rpy_offset[idx][2],
                axes="sxyz",
            )
            local_quat_wxyz = _quat_mul_wxyz(delta_quat_wxyz, local_quat_wxyz)
            norm = np.linalg.norm(local_quat_wxyz)
            if norm > 0:
                local_quat_wxyz = local_quat_wxyz / norm
            sensor.camera.set_local_pose(
                translation=local_pos,
                orientation=local_quat_wxyz,
                camera_axes=sensor.camera_axes,
            )

    def _collect_camera_specs(
        self,
        scene_config: SceneConfig,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        from long_horizon_vla.runtime.scene_config import RgbCameraConfig

        prim_paths: list[str] = []
        local_pos_list: list[np.ndarray] = []
        local_quat_xyzw_list: list[np.ndarray] = []
        for sensor in scene_config.sensors:
            if not isinstance(sensor, RgbCameraConfig):
                continue
            if (
                self.config.camera_name_allowlist
                and sensor.name not in self.config.camera_name_allowlist
            ):
                continue
            if sensor.translation is None or sensor.rotation is None:
                raise ValueError(
                    f"Camera {sensor.name} missing local pose for randomization."
                )

            prim_paths.append(sensor.prim_path)
            local_pos_list.append(np.asarray(sensor.translation, dtype=np.float64))
            local_quat_xyzw_list.append(np.asarray(sensor.rotation, dtype=np.float64))

        if not local_pos_list:
            return (
                [],
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 4), dtype=np.float64),
            )
        return (
            prim_paths,
            np.vstack(local_pos_list),
            np.vstack(local_quat_xyzw_list),
        )

    def _replace_scene_rgb_cameras_from_file(
        self,
        *,
        renderer,
        scene_config: SceneConfig,
        render_config: RenderSimulatorConfig,
    ) -> None:
        from long_horizon_vla.runtime.scene_config import RgbCameraConfig

        sensor_config_path_value = self.config.sensor_config_path
        if sensor_config_path_value is None:
            raise ValueError("sensor_config_path is required to replace cameras.")
        if sensor_config_path_value == "momanip_galbot_profile":
            from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile

            sensor_config_path = (
                get_momanip_galbot_asset_profile().require_sensor_config_path()
            )
        else:
            sensor_config_path = Path(sensor_config_path_value)
            if not sensor_config_path.is_absolute():
                from long_horizon_vla.common.path import LHVLA_ROOT

                sensor_config_path = LHVLA_ROOT / sensor_config_path

        camera_configs = self._load_rgb_camera_configs(sensor_config_path)
        replacement_names = {camera.name for camera in camera_configs}
        rgb_camera_prim_paths: list[str] = []
        preserved_sensors = []
        for sensor in scene_config.sensors:
            if isinstance(sensor, RgbCameraConfig) and sensor.name in replacement_names:
                rgb_camera_prim_paths.append(str(sensor.prim_path))
            else:
                preserved_sensors.append(sensor)

        for prim_path in rgb_camera_prim_paths:
            renderer.remove_sensor(prim_path)
        for camera_config in camera_configs:
            renderer.add_sensor(camera_config)

        scene_config.sensors = [*preserved_sensors, *camera_configs]
        render_config.scene_config = scene_config
        logger.info(
            f"Camera randomizer loaded {len(camera_configs)} RGB cameras from "
            f"sensor config: {sensor_config_path.as_posix()}"
        )

    def _load_rgb_camera_configs(
        self, sensor_config_path: Path
    ) -> list[RgbCameraConfig]:
        import json5
        from long_horizon_vla.runtime.scene_config import RgbCameraConfig

        payload = json5.loads(sensor_config_path.read_text(encoding="utf-8"))
        sensor_payload = payload["sensors"]

        camera_configs: list[RgbCameraConfig] = []
        for sensor_data in sensor_payload:
            sensor_type = sensor_data.get("type")
            if sensor_type is not None and sensor_type != "rgb_camera":
                raise NotImplementedError("non-rgb type camera is not supported yet")
            camera_configs.append(RgbCameraConfig.model_validate(sensor_data))
        return camera_configs
