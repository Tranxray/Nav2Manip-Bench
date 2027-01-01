"""Standalone synchronous Nav2Manip policy server. See docs/policy_interface.md."""

from __future__ import annotations

import argparse
import importlib
import logging
import threading

import msgpack
import numpy as np
from websockets.datastructures import Headers
from websockets.http11 import Response
from websockets.sync.server import serve


STATE_NAMES = [
    "base_vx_body", "base_vy_body", "base_vyaw", "torso_lift",
    *(f"left_arm_joint{i}" for i in range(1, 8)), "left_gripper_width",
    *(f"right_arm_joint{i}" for i in range(1, 8)), "right_gripper_width",
    "head_joint1", "head_joint2",
]
ACTION_NAMES = [
    "base_delta_x_body", "base_delta_y_body", "base_delta_yaw", "torso_lift_target",
    "right_eef_delta_x_torso", "right_eef_delta_y_torso", "right_eef_delta_z_torso",
    "right_eef_delta_rx_torso", "right_eef_delta_ry_torso", "right_eef_delta_rz_torso",
    "right_gripper_closed",
]
IMAGE_KEYS = [
    "observation.rgbs.camera_front_head_left_rgb",
    "observation.rgbs.camera_left_wrist",
    "observation.rgbs.camera_right_wrist",
]

# Keep the standalone server usable without installing the simulator package.
NATIVE_SIZES = {
    "observation.rgbs.camera_front_head_left_rgb": (480, 640),
    "observation.rgbs.camera_front_head_right_rgb": (480, 640),
    "observation.rgbs.camera_left_wrist": (224, 400),
    "observation.rgbs.camera_right_wrist": (224, 400),
}


def metadata(horizon=5, replan_steps=5, image_size=None):
    if not 1 <= replan_steps <= horizon:
        raise ValueError("Expected 1 <= replan_steps <= horizon")
    if image_size is not None and (len(image_size) != 2 or min(image_size) < 1):
        raise ValueError("Expected positive image height and width")
    return {
        "protocol_version": 1,
        "observation_schema": "momanip_openpi_state22_v1",
        "model_state_schema": "joint22",
        "gripper_state_mode": "width",
        "state_dim": len(STATE_NAMES),
        "state_names": list(STATE_NAMES),
        "action_schema": "momanip_delta_eef_v1",
        "output_action_dim": len(ACTION_NAMES),
        "action_names": list(ACTION_NAMES),
        "control_dt": 0.05,
        "sample_hz": 20.0,
        "action_horizon": horizon,
        "recommended_replan_steps": replan_steps,
        "image_keys": list(IMAGE_KEYS),
        "accepts_native_image_size": image_size is None,
        "image_size": list(image_size or (224, 224)),
        "history_sampling_owner": "none",
    }


def hold(request, horizon):
    """Keep the observed torso height and gripper class while commanding zero deltas."""
    state = request["observation/state"]
    actions = np.zeros((horizon, len(ACTION_NAMES)), dtype=np.float32)
    actions[:, 3] = state[3]
    actions[:, 10] = state[19] <= 0.0625
    return actions


def _decode_array(obj):
    if b"__ndarray__" not in obj:
        return obj
    dtype, shape, data = obj.get(b"dtype"), obj.get(b"shape"), obj.get(b"data")
    if (dtype not in ("<f4", "|u1") or not isinstance(data, bytes)
            or not isinstance(shape, list) or not 1 <= len(shape) <= 3
            or any(type(n) is not int or not 0 < n <= len(data) for n in shape)):
        raise ValueError("Expected a float32 or uint8 array")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def _encode_array(array):
    return {b"__ndarray__": True, b"dtype": array.dtype.str,
            b"shape": array.shape, b"data": array.tobytes()}


def decode_request(frame, meta):
    if not isinstance(frame, bytes):
        raise ValueError("Expected a binary MessagePack frame")
    request = msgpack.unpackb(frame, raw=False, object_hook=_decode_array)
    if not isinstance(request, dict):
        raise ValueError("Expected an observation map")
    streaming = meta["history_sampling_owner"] == "policy_server"
    update = streaming and request.get("history_update_only") is True
    if streaming:
        for field in ("episode_id", "history_session_id"):
            if not isinstance(request.get(field), str) or not request[field].strip():
                raise ValueError(f"Missing {field}")
        for flag in ("history_end", "history_update_only", "history_reset"):
            if flag in request and type(request[flag]) is not bool:
                raise ValueError(f"Invalid {flag}")
        if sum(request.get(flag, False) for flag in ("history_end", "history_update_only", "history_reset")) > 1:
            raise ValueError("Conflicting history flags")
        if request.get("history_end"):
            return request
    if (not isinstance(request.get("episode_id"), str) or not request["episode_id"].strip()
            or type(request.get("step")) is not int or request["step"] < 0):
        raise ValueError("Expected episode_id and a nonnegative integer step")
    if not update:
        if not isinstance(request.get("prompt"), str) or not request["prompt"].strip():
            raise ValueError("Expected prompt")
        state = request.get("observation/state")
        if (not isinstance(state, np.ndarray) or state.dtype != np.float32
                or state.shape != (meta["state_dim"],) or not np.isfinite(state).all()):
            raise ValueError("Expected observation/state with 22 finite float32 values")
    images = request.get("observation/images")
    keys = [meta["history_head_image_key"]] if update else meta["image_keys"]
    if not isinstance(images, dict) or set(images) != set(keys):
        raise ValueError(f"Expected exactly these RGB cameras: {keys}")
    for key in keys:
        rgb = images[key]
        size = NATIVE_SIZES.get(key) if meta["accepts_native_image_size"] else meta["image_size"]
        if (size is None or not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.shape != (*size, 3)):
            raise ValueError(f"Missing or invalid RGB image {key}")
    return request


def _health(_connection, request):
    if request.path == "/healthz":
        headers = Headers({"Content-Type": "text/plain", "Content-Length": "3", "Connection": "close"})
        return Response(200, "OK", headers, b"OK\n")


def make_server(host="127.0.0.1", port=19600, *, horizon=5, replan_steps=5,
                image_size=None, policy=None, checkpoint=None):
    meta = metadata(horizon, replan_steps, image_size)
    if policy is None:
        if checkpoint is not None:
            raise ValueError("--checkpoint requires --policy")

        def predict(request):
            return hold(request, horizon)
    else:
        module, name = policy.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
        predict = factory(meta, checkpoint)
        if not callable(predict):
            raise TypeError("Policy factory must return a callable")

    # Each connection has a worker thread. Share one model, including any reusable output buffer.
    inference_lock = threading.Lock()

    def exchange(connection):
        connection.send(msgpack.packb(meta, use_bin_type=True))
        for frame in connection:
            try:
                request = decode_request(frame, meta)
            except (ValueError, TypeError, OverflowError) as exc:
                connection.send(f"Invalid observation: {exc}")
                connection.close(1008)
                return
            try:
                if meta["history_sampling_owner"] == "policy_server" and (
                        request.get("history_update_only") or request.get("history_end")):
                    with inference_lock:
                        reply = predict(request)
                    key = "history_ended" if request.get("history_end") else "history_updated"
                    if reply != {key: True}:
                        raise ValueError("Policy did not acknowledge history message")
                    connection.send(msgpack.packb(reply, use_bin_type=True))
                    continue
                state = request["observation/state"]
                with inference_lock:
                    prediction = predict(request)
                    if isinstance(prediction, dict):
                        audit = prediction["state_audit"]
                        if audit["schema"] != meta["model_state_schema"]:
                            raise ValueError("State audit schema differs from the handshake")
                        actions = np.asarray(prediction["actions"])
                    else:
                        if meta["model_state_schema"] != "joint22" or meta.get("state_audit_enabled"):
                            raise ValueError("Policy must return its model state audit")
                        audit = {"schema": "joint22", "values": state}
                        actions = np.asarray(prediction)
                    expected = (horizon, len(ACTION_NAMES))
                    if actions.shape != expected or actions.dtype.kind not in "iuf":
                        raise ValueError(f"Expected numeric actions {expected}, got {actions.shape}")
                    actions = actions.astype("<f4", copy=True)
                if not np.isfinite(actions).all():
                    raise ValueError("Policy produced non-finite actions")
                reply = {"actions": actions, "state_audit": audit}
                response = msgpack.packb(reply, use_bin_type=True, default=_encode_array)
            except Exception:
                logging.exception("Inference failed")
                connection.send("Inference failed. Check the policy server log.")
                connection.close(1011)
                return
            connection.send(response)

    episode_lock = threading.Lock()

    def handle(connection):
        # websockets 12 invokes the handler even after an HTTP health response.
        if connection.response.status_code != 101:
            return
        if meta["history_sampling_owner"] == "none" and meta.get("policy_memory") in (None, "none"):
            return exchange(connection)
        # A shared memory bank and RNG must have a single connection owner.
        if not episode_lock.acquire(timeout=1):
            connection.close(1013, "Another client is using the policy memory")
            return
        try:
            exchange(connection)
        finally:
            try:
                cleanup = getattr(predict, "on_disconnect", None)
                if cleanup is not None:
                    cleanup()
            finally:
                episode_lock.release()

    return serve(handle, host, port, process_request=_health, compression=None, max_size=16 * 1024**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19600)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--policy", help="Import a model factory as module:callable")
    parser.add_argument("--checkpoint", help="Path passed to the policy factory")
    with make_server(**vars(parser.parse_args())) as server:
        print(f"Policy listening on {server.socket.getsockname()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
