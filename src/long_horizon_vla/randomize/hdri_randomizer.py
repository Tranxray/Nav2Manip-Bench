from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from long_horizon_vla.runtime.events import EventContext, RenderConfig, RenderEvent, RenderState


@dataclass
class HDRIRandomizerConfig(RenderConfig):
    hdri_dir: str | None = None
    dome_light_prim_path: str = "/World/hdri_randomizer_dome_light"
    world_rot_yaw_range: tuple[float, float] = (-np.pi, np.pi)
    intensity_range: tuple[float, float] = (500.0, 5000.0)


@dataclass
class HDRIRandomizerState(RenderState):
    prim_path: str | None = None
    available_hdri_paths: list[str] = field(default_factory=list)
    selected_hdri_path: str | None = None
    selected_intensity: float | None = None
    world_rot_rpy: np.ndarray | None = None


class HDRIRandomizer(RenderEvent[HDRIRandomizerConfig, HDRIRandomizerState]):
    StateModel = HDRIRandomizerState

    def __init__(self, config: HDRIRandomizerConfig):
        super().__init__(config)
        if self.config.hdri_dir is None:
            raise ValueError("HDRI randomizer hdri_dir is required.")

        hdri_dir = Path(self.config.hdri_dir)
        if not hdri_dir.is_absolute():
            # A relative directory belongs to an asset root someone named: the
            # compact package's shared/ or an explicit legacy LHVLA_ASSETS_ROOT,
            # never the code tree's storage/ by default.
            from long_horizon_vla.common.asset_bundle import configured_bundle
            bundle = configured_bundle()
            if bundle is not None:
                hdri_dir = bundle.path(Path("shared") / hdri_dir)
            elif os.environ.get("LHVLA_ASSETS_ROOT"):
                from long_horizon_vla.common.path import ASSETS_ROOT

                hdri_dir = ASSETS_ROOT / hdri_dir
            else:
                raise FileNotFoundError(
                    f"HDRI directory {hdri_dir} is relative and no asset root is set: set "
                    "MOMANIP_ASSET_BUNDLE_ROOT (package shared/) or LHVLA_ASSETS_ROOT, or give an absolute hdri_dir")
        if not hdri_dir.is_dir():
            raise FileNotFoundError(f"HDRI directory not found: {hdri_dir}")

        self.state.available_hdri_paths = sorted(
            path.as_posix()
            for path in hdri_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".hdr", ".exr"}
        )
        if not self.state.available_hdri_paths:
            raise FileNotFoundError(
                f"No .hdr/.exr file found in HDRI directory: {hdri_dir}"
            )

    def startup(self, context: EventContext) -> None:
        if context.renderer is None:
            raise RuntimeError("Renderer is unavailable for HDRI randomizer.")
        if context.scene_config is None:
            raise RuntimeError("Scene config is unavailable for HDRI randomizer.")
        if context.render_config is None:
            raise RuntimeError("Render config is unavailable for HDRI randomizer.")

        import omni.usd
        from long_horizon_vla.runtime.scene_config import DomeLight, LightConfig

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("USD stage is unavailable for HDRI randomizer.")

        renderer = context.renderer
        scene_config = context.scene_config
        render_config = context.render_config

        ground_plane_entries = list(renderer.ground_planes.items())
        for ground_plane_prim_path, ground_plane_data in ground_plane_entries:
            ground_plane_instance = ground_plane_data.get("instance")
            ground_plane_config = ground_plane_data.get("config")
            ground_plane_name = None
            if ground_plane_instance is not None:
                ground_plane_name = getattr(ground_plane_instance, "name", None)
            if ground_plane_name is None and ground_plane_config is not None:
                ground_plane_name = getattr(ground_plane_config, "name", None)

            if ground_plane_name is not None and renderer.world.scene.object_exists(
                name=ground_plane_name
            ):
                renderer.world.scene.remove_object(
                    name=ground_plane_name,
                    registry_only=True,
                )

            ground_plane_prim = stage.GetPrimAtPath(ground_plane_prim_path)
            if ground_plane_prim.IsValid():
                stage.RemovePrim(ground_plane_prim_path)

            del renderer.ground_planes[ground_plane_prim_path]
        scene_config.ground_planes = []

        dome_light_prim_paths = set()
        for prim_path, light_data in renderer.lights.items():
            light_config = light_data.get("config")
            if isinstance(getattr(light_config, "light", None), DomeLight):
                dome_light_prim_paths.add(prim_path)
        for prim in stage.Traverse():
            if prim.GetTypeName() == "DomeLight":
                dome_light_prim_paths.add(str(prim.GetPath()))

        for prim_path in sorted(dome_light_prim_paths):
            if prim_path in renderer.lights:
                renderer.remove_light(prim_path)
            else:
                stage.RemovePrim(prim_path)

        scene_config.lights = [
            light_config
            for light_config in scene_config.lights
            if not isinstance(light_config.light, DomeLight)
        ]

        dome_light_config = LightConfig(
            name="hdri_randomizer_dome_light",
            prim_path=self.config.dome_light_prim_path,
            light=DomeLight(
                translation=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                rotation=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                texture_format="automatic",
                intensity=float(self.config.intensity_range[0]),
            ),
        )
        scene_config.lights.append(dome_light_config)
        render_config.scene_config = scene_config
        self.state.prim_path = renderer.add_light(dome_light_config)

    def reset(self, context: EventContext) -> None:
        if self.state.episode_id == context.episode_id:
            return
        if not self.state.available_hdri_paths:
            raise RuntimeError("HDRI randomizer has no available HDRI files.")

        self.state.episode_id = context.episode_id
        selected_idx = int(self._rng.integers(0, len(self.state.available_hdri_paths)))
        self.state.selected_hdri_path = self.state.available_hdri_paths[selected_idx]
        self.state.selected_intensity = float(
            self._rng.uniform(
                self.config.intensity_range[0],
                self.config.intensity_range[1],
            )
        )
        self.state.world_rot_rpy = np.array(
            [
                0.0,
                0.0,
                float(
                    self._rng.uniform(
                        self.config.world_rot_yaw_range[0],
                        self.config.world_rot_yaw_range[1],
                    )
                ),
            ],
            dtype=np.float64,
        )

    def apply(self, context: EventContext) -> None:
        if context.renderer is None:
            raise RuntimeError("Renderer is unavailable for HDRI randomizer.")
        if self.state.prim_path is None:
            raise RuntimeError("HDRI dome light prim_path is missing.")
        if self.state.selected_hdri_path is None:
            raise RuntimeError("HDRI selected_hdri_path is missing.")
        if self.state.selected_intensity is None:
            raise RuntimeError("HDRI selected_intensity is missing.")
        if self.state.world_rot_rpy is None:
            raise RuntimeError("HDRI world_rot_rpy is missing.")

        import isaacsim.core.utils.prims as prim_utils
        from pxr import Gf
        from transforms3d.euler import euler2quat

        light_prim = prim_utils.get_prim_at_path(self.state.prim_path)
        if not light_prim.IsValid():
            raise RuntimeError(f"HDRI dome light is not valid: {self.state.prim_path}")

        world_quat_wxyz = euler2quat(
            self.state.world_rot_rpy[0],
            self.state.world_rot_rpy[1],
            self.state.world_rot_rpy[2],
            axes="sxyz",
        )
        light_prim.GetAttribute("inputs:texture:file").Set(
            self.state.selected_hdri_path
        )
        light_prim.GetAttribute("inputs:intensity").Set(self.state.selected_intensity)
        light_prim.GetAttribute("xformOp:orient").Set(
            Gf.Quatd(*world_quat_wxyz.tolist())
        )

    # --------------------------------- state -------------------------------- #
    def dump_state(self) -> dict[str, object]:
        payload = super().dump_state()
        payload.pop("available_hdri_paths", None)
        return payload
