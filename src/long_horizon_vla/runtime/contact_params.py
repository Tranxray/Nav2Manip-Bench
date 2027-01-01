from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

TARGET_CONTACT_SOLREF = np.array([0.001, 1.5], dtype=np.float64)
TARGET_CONTACT_SOLIMP = np.array([0.99, 0.999, 0.001, 0.5, 2.0], dtype=np.float64)
# MuJoCo friction is [sliding, torsional, rolling]. The default torsional/rolling
# components are very small, which lets long box-like objects twist in a pinch.
TARGET_CONTACT_FRICTION = np.array([4.0, 0.8, 0.2], dtype=np.float64)
TARGET_CONTACT_CONTYPE = 0x3
TARGET_CONTACT_CONAFFINITY = 0x3
TARGET_CONTACT_PRIORITY = 1


@dataclass(frozen=True)
class ContactParamSnapshot:
    geom_ids: np.ndarray
    solref: np.ndarray
    solimp: np.ndarray
    friction: np.ndarray
    contype: np.ndarray
    conaffinity: np.ndarray
    priority: np.ndarray


class TargetContactParamManager:
    """Apply hardened contact params lazily to the current target object."""

    def __init__(self, candidate_prim_paths: Sequence[str]) -> None:
        self._candidate_prim_paths = tuple(candidate_prim_paths)
        self._defaults_by_model: dict[int, dict[str, ContactParamSnapshot]] = {}

    def apply_to_target(self, simulator: Any, target_prim_path: str) -> None:
        self.apply_to_targets(simulator, (target_prim_path,))

    def apply_to_targets(
        self,
        simulator: Any,
        target_prim_paths: Sequence[str],
    ) -> None:
        """Atomically harden every object that can be a target in one layout."""

        target_paths = tuple(dict.fromkeys(str(path) for path in target_prim_paths))
        unknown = [
            path for path in target_paths if path not in self._candidate_prim_paths
        ]
        if unknown:
            raise ValueError(
                f"Targets {unknown!r} are not in candidate prim paths: "
                f"{self._candidate_prim_paths!r}"
            )

        defaults = self._defaults(simulator)
        model = simulator.model._model
        for snapshot in defaults.values():
            geom_ids = snapshot.geom_ids
            model.geom_solref[geom_ids] = snapshot.solref
            model.geom_solimp[geom_ids] = snapshot.solimp
            model.geom_friction[geom_ids] = snapshot.friction
            model.geom_contype[geom_ids] = snapshot.contype
            model.geom_conaffinity[geom_ids] = snapshot.conaffinity
            model.geom_priority[geom_ids] = snapshot.priority

        for target_prim_path in target_paths:
            if target_prim_path not in defaults:
                defaults[target_prim_path] = self._snapshot_for_prim_path(
                    model, target_prim_path
                )
            target_geom_ids = defaults[target_prim_path].geom_ids
            model.geom_solref[target_geom_ids] = TARGET_CONTACT_SOLREF
            model.geom_solimp[target_geom_ids] = TARGET_CONTACT_SOLIMP
            model.geom_friction[target_geom_ids] = np.broadcast_to(
                TARGET_CONTACT_FRICTION,
                model.geom_friction[target_geom_ids].shape,
            )
            model.geom_contype[target_geom_ids] = TARGET_CONTACT_CONTYPE
            model.geom_conaffinity[target_geom_ids] = TARGET_CONTACT_CONAFFINITY
            model.geom_priority[target_geom_ids] = TARGET_CONTACT_PRIORITY

    def _defaults(self, simulator: Any) -> dict[str, ContactParamSnapshot]:
        model = simulator.model._model
        model_key = id(model)
        defaults = self._defaults_by_model.get(model_key)
        if defaults is not None:
            return defaults
        defaults = {}
        self._defaults_by_model = {model_key: defaults}
        return defaults

    @staticmethod
    def _snapshot_for_prim_path(
        model: Any,
        prim_path: str,
    ) -> ContactParamSnapshot:
        geom_ids = geom_ids_for_prim_path(model, prim_path)
        return ContactParamSnapshot(
            geom_ids=geom_ids,
            solref=model.geom_solref[geom_ids].copy(),
            solimp=model.geom_solimp[geom_ids].copy(),
            friction=model.geom_friction[geom_ids].copy(),
            contype=model.geom_contype[geom_ids].copy(),
            conaffinity=model.geom_conaffinity[geom_ids].copy(),
            priority=model.geom_priority[geom_ids].copy(),
        )


def geom_ids_for_prim_path(model: Any, prim_path: str) -> np.ndarray:
    geom_ids: list[int] = []
    for geom_id in range(int(model.ngeom)):
        body_name = model.body(int(model.geom_bodyid[geom_id])).name or ""
        geom_name = model.geom(geom_id).name or ""
        if prim_path in body_name or prim_path in geom_name:
            geom_ids.append(geom_id)
    if not geom_ids:
        raise RuntimeError(f"No collision geom found for target object {prim_path!r}")
    return np.asarray(geom_ids, dtype=np.int32)


__all__ = ["TargetContactParamManager", "geom_ids_for_prim_path"]
