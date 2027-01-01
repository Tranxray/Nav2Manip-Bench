#!/usr/bin/env python3
"""Send stored RGB observations to a local single-frame policy and compare action chunks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from websockets.exceptions import WebSocketException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nav2manip_score.protocol import policy_episode_id
from long_horizon_vla.agent.policy import WebsocketPolicyClient
from long_horizon_vla.runtime.policy_client import ACTION_NAMES, validate_reference_metadata


def _stored_requests(folder, metadata):
    record = json.loads((folder / "result.json").read_bytes())
    protocol = record["protocol"]
    interval = protocol["replan_steps"]
    dt = validate_reference_metadata(metadata, interval)
    if record["status"] != "completed" or protocol["control_dt"] != dt:
        raise ValueError("Expected a completed episode with matching control interval")
    if (protocol["history_sampling_owner"] != "none" or metadata.get("max_history_head_images")
            or metadata.get("policy_memory") not in (None, "none")
            or protocol.get("policy_memory") not in (None, "none")
            or protocol.get("self_collision_precheck")):
        raise ValueError("Cannot reconstruct history or action feedback from the recorded requests")
    prompt, pid = record["instruction"], record["problem_id"]
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(pid, str) or not pid:
        raise ValueError("Missing prompt or problem ID")
    if hashlib.sha256(prompt.encode()).hexdigest() != record["instruction_sha256"]:
        raise ValueError("Instruction digest mismatch")

    session = policy_episode_id(record)
    info = record.get("policy_diagnostics") or {}
    if info.get("file") != "policy_diagnostics.npz" or info.get("error"):
        raise ValueError("Missing policy diagnostics. Enable MOMANIP_POLICY_DIAGNOSTICS=1 during evaluation")
    # A rejected handoff can produce a command without advancing the simulator.
    count = record["steps"] + int(record["failure_reason"] == "cylinder_switch_overlap")
    with np.load(folder / "policy_diagnostics.npz", allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Duplicate diagnostic arrays")
        manifest = json.loads(archive["manifest"].tobytes())
        if manifest["format"] != "policy_diagnostics_v1":
            raise ValueError("Unknown diagnostics format")
        rows = manifest["requests"]
        if (count <= 0 or count != info["commands"] or len(rows) != info["requests"]
                or [row["step"] for row in rows] != list(range(0, count, interval))):
            raise ValueError("Inconsistent request sequence")
        saved = [row for row in rows if row["images"]]
        if not saved or [row["step"] for row in saved] != info["image_steps"] or saved[0]["step"] != 0:
            raise ValueError("Missing or inconsistent saved images")

        requests = []
        for row in saved:
            step = row["step"]
            if (row["state"] != f"state_{step}" or row["actions"] != f"actions_{step}"
                    or set(row["images"]) != set(metadata["image_keys"])):
                raise ValueError(f"Incompatible inputs at step {step}")
            state, expected = archive[row["state"]], archive[row["actions"]]
            if state.shape != (22,) or state.dtype != np.float32 or not np.isfinite(state).all():
                raise ValueError(f"Invalid state at step {step}")
            if (expected.shape != (metadata["action_horizon"], len(ACTION_NAMES))
                    or expected.dtype != np.float32 or not np.isfinite(expected).all()):
                raise ValueError(f"Invalid or incompatible recorded actions at step {step}")
            images = {}
            for i, (name, key) in enumerate(row["images"].items()):
                if key != f"rgb_{step}_{i}":
                    raise ValueError(f"Inconsistent image index at step {step}")
                image = archive[key]
                if (image.ndim != 3 or image.shape[2] != 3
                        or image.dtype != np.uint8 or not image.size
                        or (not metadata.get("accepts_native_image_size")
                            and image.shape[:2] != tuple(metadata["image_size"]))):
                    raise ValueError(f"Invalid RGB input at step {step}")
                images[name] = image
            request = {"episode_id": session, "step": step, "prompt": prompt,
                       "observation/state": state, "observation/images": images}
            requests.append((request, expected))
    return requests, interval, len(rows), pid


def _infer(client, request, shape):
    actions = np.asarray(client.infer(request)["actions"], dtype=np.float32)
    if actions.shape != shape or not np.isfinite(actions).all():
        raise ValueError(f"Invalid policy response at step {request['step']}")
    return actions


def compare(folder, client, *, repeat=False):
    """Compare validated float32 actions. Only requests with complete images can be sent."""
    requests, interval, total, pid = _stored_requests(folder, client.metadata)
    rows = []
    for request, expected in requests:
        step = request["step"]
        got = _infer(client, request, expected.shape)
        delta = np.abs(got.astype(np.float64) - expected)
        row = {"step": step, "exact": np.array_equal(got, expected),
               "max_abs": float(delta.max()), "prefix_max_abs": float(delta[:interval].max())}
        if repeat:
            row["repeat_exact"] = np.array_equal(got, _infer(client, request, expected.shape))
        rows.append(row)
    first = requests[0][0]
    return {"problem_id": pid, "instruction_sha256": hashlib.sha256(first["prompt"].encode()).hexdigest(),
            "replan_steps": interval,
            "total_requests": total, "checked": len(rows), "requests": rows,
            "match": all(r["exact"] and r.get("repeat_exact", True) for r in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, action="append", required=True,
                        help="Local episode directory containing result.json and policy_diagnostics.npz. Repeatable.")
    parser.add_argument("--port", type=int, default=19600, help="Policy port on 127.0.0.1")
    parser.add_argument("--repeat", action="store_true", help="Also send each saved request twice to check stability")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Expected a port in 1..65535")
    try:
        with WebsocketPolicyClient(port=args.port, connect_timeout_s=10, inference_timeout_s=180) as client:
            results = [compare(folder, client, repeat=args.repeat) for folder in args.episode]
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, BadZipFile, WebSocketException) as exc:
        parser.error(str(exc))
    match = all(r["match"] for r in results)
    print(json.dumps({"match": match, "checked": sum(r["checked"] for r in results), "episodes": results}, indent=2))
    return 0 if match else 1


if __name__ == "__main__":
    sys.exit(main())
