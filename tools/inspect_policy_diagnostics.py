"""Show the raw controller command and model action at a recorded step."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def inspect_step(path: Path, step: int | None = None) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest"].tobytes())
        if manifest["format"] != "policy_diagnostics_v1":
            raise ValueError("Unrecognized diagnostics format")
        requests = {r["step"]: r for r in manifest["requests"]}
        commands = manifest["commands"]
        switch = manifest["switched_at"]
        if step is None:
            last_command = commands[-1]["step"] if commands else -1
            last_request = max(requests, default=-1)
            step = switch if switch is not None else max(last_request, last_command)
        command = next((c for c in commands if c["step"] == step), None)
        if command is None and step not in requests:
            raise ValueError(f"No request or command at step {step}")
        start = command["request_step"] if command else step
        request = requests[start]
        selected = None
        if "actions" in request:
            actions = archive[request["actions"]]
            if not 0 <= step - start < len(actions):
                raise ValueError("Command lies outside its policy response")
            selected = actions[step - start].tolist()
        return {
            "step": step,
            "switched_at": switch,
            "request_step": start,
            "image_keys": request["images"],
            "available_image_steps": [k for k, r in requests.items() if r["images"]],
            "state": archive[request["state"]].tolist(),
            "action": selected,
            "controller": command,
            "rules": manifest.get("rules"),
            "switch_overlaps": manifest.get("switch_overlaps"),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--step", type=int, help="Zero-based command index. Defaults to handoff or end.")
    args = parser.parse_args()
    try:
        report = inspect_step(args.file, args.step)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
