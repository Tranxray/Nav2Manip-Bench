"""Opt-in shared visual randomization for the two evaluation assignments."""

import hashlib
from typing import Any

from long_horizon_vla.utils.momanip_pair_retention import COMPLETE_PAIR_EVAL_POLICY


def seed_pair_render_events(events: dict[str, Any], episode_init: dict[str, Any]) -> None:
    from long_horizon_vla.utils.momanip_single_clean_benchmark import is_benchmark_episode, runtime_contract
    benchmark = runtime_contract()
    is_benchmark = is_benchmark_episode(episode_init, benchmark)
    if not is_benchmark and episode_init.get("target_assignment_retention_policy") != COMPLETE_PAIR_EVAL_POLICY:
        return
    group = ('benchmark:' + benchmark['case_id']) if is_benchmark else episode_init.get("target_assignment_group_id")
    if not group:
        raise ValueError("evaluation render requires a target assignment group")
    import numpy as np

    for name, event in events.items():
        if hasattr(event, "_rng"):
            seed = int.from_bytes(hashlib.sha256(f"v06-eval:{group}:{name}".encode()).digest()[:8], "big")
            event._rng = np.random.default_rng(seed)
