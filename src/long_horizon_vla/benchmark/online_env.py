"""Online benchmark rendering using the same native cameras as collection."""
from long_horizon_vla.env.momanip_env import MomanipSceneEnv


class BenchmarkOnlineEnv(MomanipSceneEnv):
    def _prepare_renderer(self):
        if self.render_dt is None or self.renderer is not None:
            return
        from long_horizon_vla.app.render.momanip.snapshot_renderer import MomanipSnapshotRenderer

        self.renderer = MomanipSnapshotRenderer(self.render_config)
        self.renderer.initialize()
