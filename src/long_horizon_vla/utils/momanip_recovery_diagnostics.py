"""Final target-selection diagnostics captured after recovery reset finishes."""
from copy import deepcopy
from typing import Any

TARGET_RECOVERY_DIAGNOSTIC_KEYS = (
    "recovery_target_selection_validated",
    "recovery_target_selection_failed",
    "recovery_target_selection_tier",
    "recovery_target_selection_attempts",
    "recovery_target_planned_separation",
    "recovery_target_trigger_attempts",
    "recovery_target_trigger_candidates_available",
    "recovery_target_trigger_selected_index",
)


def target_recovery_diagnostics(info: dict[str, Any]) -> dict[str, Any]:
    """Copy only diagnostics; never overwrite initial-state or lineage fields."""
    return {key: deepcopy(info[key]) for key in TARGET_RECOVERY_DIAGNOSTIC_KEYS if key in info}
