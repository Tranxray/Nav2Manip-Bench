"""Monitor benchmark displacement and robot contact limits in a MuJoCo scene."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _on_platform_parking_grid(position) -> bool:
    """Match the G1 task's _offstage_platform_pose grid in metres."""
    if position is None or len(position) < 3:
        return False
    x, y, z = position[:3]
    if not all(math.isfinite(v) for v in (x, y, z)):
        return False
    col = (x - 120.0) / 0.6
    row = (y - 120.0) / 0.6
    return (0 <= round(col) < 16 and round(row) >= 0
            and abs(col - round(col)) < 1e-7 and abs(row - round(row)) < 1e-7
            and abs(z - 0.5) < 1e-7)


class NativeViolationMonitor:
    """Displacement of non-target bodies and robot contacts with them.

    Construct at S0 with the task_info from initial_context.json. Call step
    once per control command using its zero-based index. The cylinder switch
    and robot self-collision checks are separate from this monitor.
    """

    def __init__(
        self, model, data, robot_prim_path: str, task_info: dict[str, Any],
        *, extra_prims: Sequence[str] = (),
    ):
        import mujoco

        self.model, self.data = model, data
        robot = str(robot_prim_path)
        target = str(task_info.get("target_prim_path"))
        objects = [str(o["prim_path"]) for o in task_info.get("objects", [])]
        active = (task_info.get("active_platform") or {}).get("prim_path")
        required = set(objects) | set(extra_prims)
        if active:
            required.add(str(active))
        supports = {o.get("support_platform_prim_path") for o in task_info.get("objects", [])}
        supports.add(task_info.get("target_placement_mode"))
        parked = set()
        for platform in task_info.get("platforms", []):
            path = str(platform["prim_path"])
            if (platform.get("role") == "context" and path not in supports
                    and platform.get("scene_existing") is False
                    and _on_platform_parking_grid(platform.get("pose_7d"))):
                parked.add(path)
            else:
                required.add(path)
        candidates = sorted((required | parked) - {target})
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                 for i in range(self.model.nbody)]
        parent = self.model.body_parentid

        def owner(body: int) -> str:
            while body > 0 and not names[body]:
                body = int(parent[body])
            return names[body]

        self.body_owner = [owner(i) for i in range(self.model.nbody)]

        def under(name: str, root: str) -> bool:
            return name == root or name.startswith(root + "/")

        self.robot_body = np.array([under(n, robot) for n in self.body_owner])
        self.target_body = np.array([under(n, target) for n in self.body_owner])
        self.ground_body = np.array([n.startswith("/World/ground_plane") for n in self.body_owner])
        self.watched_root = {}
        # Classify once at S0. The declared and restored parking slots can
        # differ. A missing body must still fail the unresolved-body check.
        # Robot contacts below are checked independently of displacement.
        self.offstage_platforms = []
        for prim in candidates:
            ids = [i for i, n in enumerate(names) if n == prim]
            if ids:
                if prim not in required and _on_platform_parking_grid(self.data.xpos[ids[0]]):
                    self.offstage_platforms.append(prim)
                else:
                    self.watched_root[prim] = ids[0]
        self.watched = [p for p in candidates if p not in self.offstage_platforms]
        self.reference = {prim: (self.data.xpos[i].copy(), self.data.xquat[i].copy())
                          for prim, i in self.watched_root.items()}
        self.max_translation: dict[str, float] = {p: 0.0 for p in self.watched_root}
        self.max_rotation_deg: dict[str, float] = {p: 0.0 for p in self.watched_root}
        self.contacts: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
        dot = abs(float(np.dot(q1, q2)) / max(np.linalg.norm(q1) * np.linalg.norm(q2), 1e-12))
        return math.degrees(2.0 * math.acos(min(1.0, dot)))

    def step(self, index: int) -> None:
        for prim, body in self.watched_root.items():
            pos0, quat0 = self.reference[prim]
            self.max_translation[prim] = max(self.max_translation[prim],
                                             float(np.linalg.norm(self.data.xpos[body] - pos0)))
            self.max_rotation_deg[prim] = max(self.max_rotation_deg[prim],
                                              self._angle_deg(self.data.xquat[body], quat0))
        ncon = int(self.data.ncon)
        if ncon == 0:
            return
        geom_body = self.model.geom_bodyid
        for k in range(ncon):
            contact = self.data.contact[k]
            b1, b2 = int(geom_body[contact.geom1]), int(geom_body[contact.geom2])
            r1, r2 = bool(self.robot_body[b1]), bool(self.robot_body[b2])
            if r1 == r2:
                continue
            robot, other = (b1, b2) if r1 else (b2, b1)
            if self.target_body[other] or self.ground_body[other]:
                continue
            key = f"{self.body_owner[robot]}|{self.body_owner[other]}"
            entry = self.contacts.setdefault(key, {"steps": 0, "first_step": index,
                                                   "max_penetration_m": 0.0, "_last": -1})
            if entry["_last"] != index:
                entry["steps"] += 1
                entry["_last"] = index
            entry["max_penetration_m"] = max(entry["max_penetration_m"], float(-contact.dist))

    def summary(self, thresholds: dict[str, Any]) -> dict[str, Any]:
        max_t = float(thresholds["max_translation_m"])
        max_r = float(thresholds["max_rotation_deg"])
        max_pen = float(thresholds["robot_contact_max_penetration_m"])
        exempt = tuple(thresholds.get("robot_contact_exempt_bodies", ()))
        moved = sorted(p for p in self.watched_root
                       if self.max_translation[p] > max_t or self.max_rotation_deg[p] > max_r)
        contacts = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in self.contacts.items()}
        hard = sorted(k for k, v in contacts.items()
                      if v["max_penetration_m"] > max_pen
                      and not any(token in k.split("|")[0] for token in exempt))
        return {"offstage_platforms": self.offstage_platforms,
                "watched": self.watched, "unresolved_watched": sorted(set(self.watched) - set(self.watched_root)),
                "max_translation_m": self.max_translation, "max_rotation_deg": self.max_rotation_deg,
                "moved": moved, "robot_contacts": contacts, "robot_contact_violations": hard,
                "thresholds": dict(thresholds), "violated": bool(moved or hard
                                                                  or set(self.watched) - set(self.watched_root))}
