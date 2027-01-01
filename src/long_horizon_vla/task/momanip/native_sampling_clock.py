"""Keep recording cadence when planning restores an intra-episode world."""


def restore_snapshot_preserving_sampling(env, snapshot):
    # BaseSimEnv.set_snapshot resets all sampling clocks for general replay.
    # Cleanup planning restores the same control-step state inside an episode;
    # resetting here can record an extra half-period frame and shift every
    # subsequent 20 Hz observation relative to the 40 Hz command timeline.
    names = ('_last_record_sim_time', '_last_render_sim_time', '_last_viewer_sync_time')
    clocks = {name: getattr(env, name) for name in names if hasattr(env, name)}
    try:
        env.set_snapshot(snapshot, sync_forward=True)
    finally:
        for name, value in clocks.items():
            setattr(env, name, value)
