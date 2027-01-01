from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from long_horizon_vla.runtime.events import EventContext, RenderConfig, RenderEvent, RenderState


@dataclass
class LightRandomizerConfig(RenderConfig):
    # 仅随机化这些 prim_path 的 rect 灯；为空 = 场景内所有 rect 灯。
    light_prim_paths: list[str] = field(default_factory=list)
    # 强度随机范围。
    intensity_range: tuple[float, float] = (2000.0, 12000.0)
    # Do not make an authored scene darker merely because randomization is
    # enabled.  A value of 1.0 preserves every rect light's authored intensity
    # as the per-light lower bound while still allowing brighter samples.
    minimum_authored_intensity_fraction: float = 0.0
    # 颜色在白色附近随机：每个 RGB 通道在 [color_min, 1.0] 内均匀取值。
    color_min: float = 0.9


@dataclass
class LightRandomizerState(RenderState):
    prim_paths: list[str] = field(default_factory=list)
    authored_intensities: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )
    intensities: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )
    colors: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )


class LightRandomizer(RenderEvent[LightRandomizerConfig, LightRandomizerState]):
    """逐 episode 随机化场景内 rect 灯的颜色（白色附近）与强度。"""

    StateModel = LightRandomizerState

    def startup(self, context: EventContext) -> None:
        if context.scene_config is None:
            raise RuntimeError("Scene config is unavailable for light randomizer.")

        from long_horizon_vla.runtime.scene_config import RectLight

        allowlist = set(self.config.light_prim_paths)
        rect_lights = [
            light_config
            for light_config in context.scene_config.lights
            if isinstance(light_config.light, RectLight)
            and (not allowlist or light_config.prim_path in allowlist)
        ]
        prim_paths = [light_config.prim_path for light_config in rect_lights]
        self.state.prim_paths = prim_paths
        self.state.authored_intensities = np.asarray(
            [float(light_config.light.intensity) for light_config in rect_lights],
            dtype=np.float64,
        )
        self.state.intensities = np.zeros((len(prim_paths),), dtype=np.float64)
        self.state.colors = np.ones((len(prim_paths), 3), dtype=np.float64)

    def reset(self, context: EventContext) -> None:
        if not self.state.prim_paths:
            return
        if self.state.episode_id == context.episode_id:
            return

        self.state.episode_id = context.episode_id
        count = len(self.state.prim_paths)
        lo, hi = self.config.intensity_range
        authored_floor = (
            self.state.authored_intensities
            * max(float(self.config.minimum_authored_intensity_fraction), 0.0)
        )
        sample_lo = np.maximum(float(lo), authored_floor)
        # If an authored light is already above the configured randomization
        # ceiling, preserve it instead of silently dimming it to ``hi``.
        sample_hi = np.maximum(float(hi), sample_lo)
        self.state.intensities = self._rng.uniform(sample_lo, sample_hi).astype(
            np.float64
        )
        self.state.colors = self._rng.uniform(
            self.config.color_min, 1.0, size=(count, 3)
        ).astype(np.float64)

    def apply(self, context: EventContext) -> None:
        if not self.state.prim_paths:
            return

        import isaacsim.core.utils.prims as prim_utils
        from pxr import Gf

        for idx, prim_path in enumerate(self.state.prim_paths):
            light_prim = prim_utils.get_prim_at_path(prim_path)
            if not light_prim.IsValid():
                raise RuntimeError(f"Rect light prim is not valid: {prim_path}")
            light_prim.GetAttribute("inputs:intensity").Set(
                float(self.state.intensities[idx])
            )
            color = self.state.colors[idx]
            light_prim.GetAttribute("inputs:color").Set(
                Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))
            )
