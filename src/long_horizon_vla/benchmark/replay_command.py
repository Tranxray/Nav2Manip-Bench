"""Validate certificate commands and prepare them for evaluator playback."""
from __future__ import annotations

import copy
from typing import Any

from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF


# Command flags that change physics (momanip_env.MomanipSceneEnv.step); a
# certificate sets them only on its ghost prefix.
PHYSICS_FLAGS = ("kinematic_chassis_pose", "lock_non_chassis_joints", "ghost_substep_joint_lock")
EVAL_PHASE = "policy_rollout"


def changes_physics(metadata: dict[str, Any]) -> list[str]:
    """Contact-changing flags of a command outside the ghost prefix."""
    return [] if metadata.get(ROBOT_CONTACTS_OFF) else [key for key in PHYSICS_FLAGS if metadata.get(key)]


def cylinder_rules(bench: dict[str, Any]):
    """The VLN prefix cylinder rules of a run (benchmark.chassis_cylinder; defaults otherwise)."""
    from long_horizon_vla.runtime.cylinder import CylinderRules

    return CylinderRules(**(bench.get("chassis_cylinder") or {}))


def eval_command(command: Any) -> Any:
    """Certificate command as the evaluator submits it (phase policy_rollout)."""
    from long_horizon_vla.runtime.commands import AgentCommand

    if command is None:
        return None
    result = copy.deepcopy(command) if isinstance(command, AgentCommand) else command
    metadata = dict(result.metadata or {})
    flagged = changes_physics(metadata)
    if flagged:
        raise ValueError(f"certificate command sets contact-changing flags: {flagged}")
    metadata["certificate_source_phase"] = metadata.get("phase")
    metadata["phase"] = EVAL_PHASE
    result.metadata = metadata
    return result
