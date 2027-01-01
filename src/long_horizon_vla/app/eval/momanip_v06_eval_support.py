"""Closed-loop support for v0.6 shared frame-zero or source non-settle resets."""

from dataclasses import dataclass

from long_horizon_vla.utils.momanip_pair_retention import CLUTTER_TASK_VERSIONS, VLN_CLUTTER_TASK_VERSIONS

from long_horizon_vla.task.momanip.momanip_pick_v0_6_task import MomanipPickV0_6TaskConfig
from long_horizon_vla.task.momanip.momanip_pick_v0_task import (
    CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES,
    MomanipPickV0ClosedLoopEvalTaskConfig,
)


@dataclass
class MomanipPickV06ClosedLoopEvalTaskConfig(MomanipPickV0_6TaskConfig, MomanipPickV0ClosedLoopEvalTaskConfig):
    """Preserve v0.6 physics defaults and satisfy the formal task's config contract."""

    closed_loop_eef_base_pos_target: tuple[float, float, float] = CLOSED_LOOP_EEF_BASE_POS_TARGET_PROFILES["v125"]
    fail_on_distractor_contact: bool = False


def is_v06(episodes):
    if not episodes:
        return False
    flags = [e.episode_init.get("task_version") in CLUTTER_TASK_VERSIONS for e in episodes]
    if any(flags) and not all(flags):
        raise ValueError("Cannot mix v0.6 and other task versions in one evaluator")
    return all(flags)


def validate_capsules(episodes, args):
    if not is_v06(episodes) or all(e.episode_init.get("task_version") in VLN_CLUTTER_TASK_VERSIONS for e in episodes):
        return
    if (args.render_profile != "v125_exact" or args.dataset_start_mode not in ("fixed", "first_non_settle")
            or (args.dataset_start_mode == "fixed" and args.dataset_start_frame != 0) or args.render_event_config is not None
            or args.dataset_vln_ghost_navigation or args.kinematic_chassis_pose):
        raise ValueError("v0.6 requires fixed frame zero or source first_non_settle, v125_exact rendering and physical chassis execution")
    for episode in episodes:
        capsule = episode.metadata.get("evaluation_capsule", {})
        if capsule.get("galbot_asset_profile") != "legacy":
            raise ValueError(f"Unsupported v0.6 capsule: {episode.episode_name}")
        if args.dataset_start_mode == "fixed":
            if capsule.get("format") != "initial_snapshot_only_v1" or capsule.get("source_snapshot_index") != 0:
                raise ValueError(f"Expected shared frame-zero capsule: {episode.episode_name}")
        else:
            if (capsule.get("format") != "full_source_first_non_settle_v1"
                    or episode.evaluation_contract_format != "momanip_v06_source_first_non_settle_v1"
                    or capsule.get("shared_physics_snapshot") is not False):
                raise ValueError(f"first_non_settle requires a staged full source episode: {episode.episode_name}")
            if episode.first_non_settle_frame() != capsule.get("source_snapshot_index"):
                raise ValueError(f"Source first_non_settle snapshot mismatch: {episode.episode_name}")
