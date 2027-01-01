"""Optional per-episode policy traces. Keep image memory independent of episode length."""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from long_horizon_vla.benchmark.command_io import _json_value
from long_horizon_vla.runtime.cylinder import _targets, _widths


def _best_effort(method):
    """A diagnostic error must never change the policy verdict."""
    @wraps(method)
    def capture(self, *args):
        if self.error is None:
            try:
                method(self, *args)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
    return capture


class PolicyDiagnostics:
    def __init__(self):
        self.requests = []
        self.commands = []
        self.recent = deque(maxlen=3)
        self.keep = {}
        self.switch = None
        self.error = None

    def _pin_switch(self, prefix):
        # The evaluator sets switched_at *after* command(), possibly terminating
        # before the command reaches physics. Check before evicting the last RGBs.
        if prefix is not None and prefix.switched_at is not None and self.switch is None:
            self.switch = int(prefix.switched_at)
            self.keep.update(self.recent)

    @_best_effort
    def request(self, payload, prefix):
        self._pin_switch(prefix)
        step = int(payload["step"])
        images = {k: np.array(v, copy=True) for k, v in payload["observation/images"].items()}
        if not self.requests:
            self.keep[step] = images
        self.recent.append((step, images))
        self.requests.append({
            "step": step, "state": np.array(payload["observation/state"], copy=True),
            "actions": None,
        })

    @_best_effort
    def response(self, actions):
        self.requests[-1]["actions"] = np.array(actions, copy=True)

    @_best_effort
    def command(self, step, command, prefix):
        # Capture before the chassis rule substitutes held targets or clips motion.
        row = {"step": step, "request_step": self.requests[-1]["step"],
               "command": _json_value(asdict(command))}
        if prefix is not None and prefix.switched_at is None:
            row["joint_delta_rad"] = {
                k: v - prefix.held_targets[k] for k, v in _targets(command).items()
                if k in prefix.held_targets
            }
            row["gripper_delta_m"] = {
                k: v - prefix.held_widths[k] for k, v in _widths(command).items()
                if k in prefix.held_widths
            }
        self.commands.append(row)

    def save(self, directory: Path, prefix) -> dict:
        if self.error is not None:
            return {"error": self.error}
        try:
            return self._write(directory, prefix)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _write(self, directory, prefix):
        self._pin_switch(prefix)
        self.keep.update(self.recent)
        arrays = {}
        requests = []
        for record in self.requests:
            step = record["step"]
            row = {"step": step, "images": {}}
            for field in ("state", "actions"):
                value = record[field]
                if value is not None:
                    key = f"{field}_{step}"
                    arrays[key] = value
                    row[field] = key
            for i, (name, pixels) in enumerate(self.keep.get(step, {}).items()):
                key = f"rgb_{step}_{i}"
                arrays[key] = pixels
                row["images"][name] = key
            requests.append(row)
        if any(value.dtype.hasobject for value in arrays.values()):
            raise TypeError("Object arrays are not supported in policy diagnostics")
        manifest = {"format": "policy_diagnostics_v1", "requests": requests,
                    "commands": self.commands, "switched_at": self.switch}
        if prefix is not None:
            manifest.update(rules=asdict(prefix.rules), held_targets=prefix.held_targets,
                            held_widths=prefix.held_widths, switch_overlaps=prefix.switch_overlaps)
        raw = json.dumps(_json_value(manifest), allow_nan=False, separators=(",", ":")).encode()
        arrays["manifest"] = np.frombuffer(raw, dtype=np.uint8)
        file = directory / "policy_diagnostics.npz"
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            try:
                np.savez_compressed(tmp, **arrays)
                tmp.close()
                os.replace(tmp.name, file)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return {"file": file.name, "requests": len(requests), "commands": len(self.commands),
                "image_steps": sorted(self.keep), "switched_at": self.switch}
