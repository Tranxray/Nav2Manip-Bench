"""Synchronous OpenPI control for one episode, independent of the transport."""

from __future__ import annotations

import math
import time
import uuid
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np


ACTION_NAMES = (
    "base_delta_x_body", "base_delta_y_body", "base_delta_yaw", "torso_lift_target",
    "right_eef_delta_x_torso", "right_eef_delta_y_torso", "right_eef_delta_z_torso",
    "right_eef_delta_rx_torso", "right_eef_delta_ry_torso", "right_eef_delta_rz_torso",
    "right_gripper_closed",
)

OPENPI_STATE_NAMES = (
    "base_vx_body", "base_vy_body", "base_vyaw", "torso_lift",
    *(f"left_arm_joint{i}" for i in range(1, 8)), "left_gripper_width",
    *(f"right_arm_joint{i}" for i in range(1, 8)), "right_gripper_width",
    "head_joint1", "head_joint2",
)


class PolicyError(ValueError):
    """The policy could not fulfill the episode protocol."""


def _integer(value, name, minimum=0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise PolicyError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value, name) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value)):
        raise PolicyError(f"{name} must be a finite number")
    return float(value)


def _array(value, shape, name) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise PolicyError(f"Invalid {name}") from exc
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise PolicyError(f"Expected numeric {name} with shape {shape}, got {array.shape} {array.dtype}")
    with np.errstate(over="ignore"):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise PolicyError(f"Non-finite {name}")
    return array


def _image_size(metadata):
    if not isinstance(metadata.get("accepts_native_image_size", False), bool):
        raise PolicyError("accepts_native_image_size must be a boolean")
    if not metadata["image_keys"] or metadata.get("accepts_native_image_size") is True:
        return None
    size = metadata.get("image_size")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise PolicyError("image_size must contain height and width")
    return tuple(_integer(value, "image_size", 1) for value in size)


def valid_urdf_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdefABCDEF" for c in value))


def _audit_bounds(metadata):
    """Check the server's model-space normalization contract in float32."""
    if metadata.get("state_audit_enabled") is None and not metadata.get("supports_inference_time_rtc"):
        return None
    if metadata.get("state_audit_enabled") is not True:
        raise PolicyError("Expected state_audit_enabled=True")
    schema = metadata.get("model_state_schema")
    if not schema or metadata.get("state_stats_schema") != schema:
        raise PolicyError("state_stats_schema must match model_state_schema")
    names = metadata.get("model_state_names")
    if not isinstance(names, list) or not names:
        raise PolicyError("Missing model_state_names")
    q01 = _array(metadata.get("state_q01"), (len(names),), "state_q01")
    q99 = _array(metadata.get("state_q99"), (len(names),), "state_q99")
    tolerance = _number(metadata.get("state_audit_abs_tolerance"), "state_audit_abs_tolerance")
    if tolerance < 0 or np.any(q99 <= q01):
        raise PolicyError("Invalid state audit tolerance or q01/q99 bounds")
    if abs(_number(metadata.get("inactive_left_gripper_width"), "inactive_left_gripper_width")) > 1e-9:
        raise PolicyError("Expected inactive_left_gripper_width=0")
    # A standalone client may run on another host. Asset binding is checked
    # by the caller, without opening any server-supplied path here.
    return q01 - tolerance, q99 + tolerance


def validate_metadata(metadata: Mapping, replan_steps: int = 5) -> float:
    """Check the OpenPI 22-state synchronous protocol and return seconds per step.

    An explicit empty image_keys list supports local state-only policies.
    """
    dt, _, _ = _validate_protocol(metadata, replan_steps)
    return dt


REFERENCE_CAMERAS = {
    "observation.rgbs.camera_front_head_left_rgb": (480, 640),
    "observation.rgbs.camera_front_head_right_rgb": (480, 640),
    "observation.rgbs.camera_left_wrist": (224, 400),
    "observation.rgbs.camera_right_wrist": (224, 400),
}


def validate_reference_metadata(metadata, replan_steps):
    """Validate the image-based OpenPI handshake before allocating a world."""
    dt = validate_metadata(metadata, replan_steps)
    schema = metadata.get("model_state_schema")
    if not isinstance(schema, str) or not schema.strip():
        raise PolicyError("Missing model_state_schema")
    if not metadata["image_keys"]:
        raise PolicyError("The reference evaluator requires nonempty image_keys")
    unknown = set(metadata["image_keys"]) - REFERENCE_CAMERAS.keys()
    if unknown:
        raise PolicyError(f"Unknown reference RGB cameras: {sorted(unknown)}")
    return dt


def _validate_protocol(metadata, replan_steps):
    if not isinstance(metadata, Mapping):
        raise PolicyError("Expected policy metadata")
    replan_steps = _integer(replan_steps, "replan_steps", 1)
    expected = {
        "protocol_version": 1, "action_schema": "momanip_delta_eef_v1",
        "observation_schema": "momanip_openpi_state22_v1", "gripper_state_mode": "width",
        "output_action_dim": len(ACTION_NAMES), "state_dim": len(OPENPI_STATE_NAMES),
        "action_names": list(ACTION_NAMES), "state_names": list(OPENPI_STATE_NAMES),
    }
    for key, value in expected.items():
        actual = metadata.get(key)
        if type(actual) is not type(value) or actual != value:
            raise PolicyError(f"Expected {key}={value!r}")
    dt = _number(metadata.get("control_dt"), "control_dt")
    ticks = dt / 0.0005
    if not math.isfinite(ticks) or ticks < 1 or abs(ticks - round(ticks)) > 1e-9:
        raise PolicyError("control_dt must be a positive multiple of 0.0005")
    if "sample_hz" in metadata and abs(_number(metadata["sample_hz"], "sample_hz") - 1 / dt) > 1e-6:
        raise PolicyError("sample_hz does not match control_dt")
    for key in ("action_prefix_horizon", "action_history_horizon"):
        if _integer(metadata.get(key, 0), key):
            raise PolicyError(f"{key} is unsupported for synchronous inference")
    horizon = _integer(metadata.get("action_horizon"), "action_horizon", replan_steps)
    if _integer(metadata.get("model_action_horizon", horizon), "model_action_horizon") != horizon:
        raise PolicyError("model_action_horizon must match action_horizon")
    keys = metadata.get("image_keys")
    if (not isinstance(keys, list) or not all(isinstance(k, str) and k for k in keys)
            or len(set(keys)) != len(keys)):
        raise PolicyError("image_keys must be a list of unique camera names")
    if (metadata.get("state_audit_enabled") is True or "runtime_urdf_path" in metadata
            or "runtime_urdf_sha256" in metadata) and not valid_urdf_digest(metadata.get("runtime_urdf_sha256")):
        raise PolicyError("Invalid runtime_urdf_sha256")
    image_size = _image_size(metadata)
    history = _integer(metadata.get("max_history_head_images", 0), "max_history_head_images")
    owner = "policy_server" if history else "none"
    if metadata.get("history_sampling_owner", "none") != owner:
        raise PolicyError(f"Expected history_sampling_owner={owner!r}")
    head = metadata.get("history_head_image_key")
    if (head is not None and head not in keys) or (history and not keys):
        raise PolicyError("history_head_image_key must name a declared camera")
    if history:
        if _integer(metadata.get("history_stream_protocol_version"), "history_stream_protocol_version") != 1:
            raise PolicyError("Expected history_stream_protocol_version=1")
        if metadata.get("history_stream_requires_end") is not True:
            raise PolicyError("Expected history_stream_requires_end=True")
    return dt, image_size, _audit_bounds(metadata)


class PolicySession:
    """Drive one episode with a borrowed client exposing infer(request).

    Use as a context manager so early exits release server history. The caller
    supplies aligned float state and RGB frames already at image_size (H, W),
    or the native camera resolution when image_size is None.
    """

    def __init__(self, client, *, instruction: str, episode_id: str, metadata=None,
                 replan_steps: int = 5, inference_timeout_s: float | None = None,
                 reference_check: bool = False):
        self.client = client
        self.metadata = getattr(client, "metadata", None) if metadata is None else metadata
        self.control_dt, self.image_size, self._bounds = _validate_protocol(self.metadata, replan_steps)
        self._reference_check = reference_check
        if reference_check:
            validate_reference_metadata(self.metadata, replan_steps)
        self.image_keys = tuple(self.metadata["image_keys"])
        self._replan_steps = replan_steps
        self._instruction = instruction
        self._episode_id = episode_id
        self._history = bool(self.metadata.get("max_history_head_images"))
        self._head = (self.metadata.get("history_head_image_key") or self.image_keys[0]) if self._history else None
        self._session_id = uuid.uuid4().hex
        self._started = self._finished = self._transport_failed = False
        self._plan = deque()
        self.stats = {"steps": 0, "inferences": 0, "inference_s": [],
                      "history_updates": 0, "history_cleanup": "not_started"}
        self._timeout = inference_timeout_s
        if self._timeout is not None and _number(self._timeout, "inference_timeout_s") <= 0:
            raise PolicyError("inference_timeout_s must be positive")
        self._executor = ThreadPoolExecutor(max_workers=1) if self._timeout is not None else None

    def _infer(self, request):
        try:
            if self._executor is None:
                reply = self.client.infer(request)
            else:
                reply = self._executor.submit(self.client.infer, request).result(timeout=self._timeout)
        except Exception as exc:
            self._transport_failed = True
            raise PolicyError(f"Policy transport failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(reply, Mapping):
            raise PolicyError("Expected a mapping from policy inference")
        return reply

    def _images(self, images, keys):
        result = {}
        for key in keys:
            if not isinstance(images, Mapping) or key not in images:
                raise PolicyError(f"Missing RGB image {key}")
            pixels = np.asarray(images[key])
            if (pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size or pixels.dtype != np.uint8
                    or self.image_size is not None and pixels.shape[:2] != self.image_size):
                raise PolicyError(f"Invalid RGB image {key}: {pixels.shape} {pixels.dtype}")
            result[key] = np.ascontiguousarray(pixels)
        return result

    def _audit(self, payload):
        if self._bounds is None:
            return
        if not isinstance(payload, Mapping) or payload.get("schema") != self.metadata["model_state_schema"]:
            raise PolicyError("Missing state_audit or wrong model state schema")
        low, high = self._bounds
        values = _array(payload.get("values"), low.shape, "state_audit values")
        mask = np.asarray(payload.get("outside_q01_q99"))
        if not np.array_equal(mask, (values < low) | (values > high)):
            raise PolicyError("state_audit clipping mask differs from q01/q99 bounds")
        if self.stats["steps"] == 0 and np.any(np.abs(values[:3]) > 2e-4):
            raise PolicyError("Initial model base velocity differs from reset")

    def step(self, state, images=None) -> tuple[np.ndarray, bool]:
        """Return one action and whether to reset the controller's EEF reference."""
        if self._finished or self._transport_failed:
            raise PolicyError("Policy session has ended")
        index = self.stats["steps"]
        request = {"episode_id": self._episode_id, "step": index}
        if self._history:
            request["history_session_id"] = self._session_id
        replanned = not self._plan
        if replanned:
            request.update({
                "observation/state": _array(state, (len(OPENPI_STATE_NAMES),), "state"),
                "observation/images": self._images(images, self.image_keys),
                "prompt": self._instruction,
            })
            if self._history:
                request["history_reset"] = index == 0
                self._started = True
            start = time.monotonic()
            reply = self._infer(request)
            self.stats["inference_s"].append(time.monotonic() - start)
            self.stats["inferences"] += 1
            self._audit(reply.get("state_audit"))
            if self._reference_check and index == 0:
                audit = reply.get("state_audit")
                schema = self.metadata["model_state_schema"]
                if not isinstance(audit, Mapping) or audit.get("schema") != schema:
                    raise PolicyError("Missing initial state_audit or wrong schema")
                values = np.asarray(audit.get("values"))
                if values.ndim != 1 or len(values) < 3:
                    raise PolicyError("Invalid initial state_audit values")
                values = _array(values, values.shape, "state_audit values")
                if np.any(np.abs(values[:3]) > 2e-4):
                    raise PolicyError("Initial state_audit velocity differs from reset")
                if schema == "joint22" and (values.shape != (22,) or
                        not np.allclose(values, request["observation/state"], rtol=0, atol=2e-4)):
                    raise PolicyError("Initial joint22 audit differs from observation")
            shape = (self.metadata["action_horizon"], len(ACTION_NAMES))
            actions = _array(reply.get("actions"), shape, "actions")
            self._plan.extend(actions[:self._replan_steps].copy())
        elif self._history:
            request["observation/images"] = self._images(images, [self._head])
            request["history_update_only"] = True
            if self._infer(request).get("history_updated") is not True:
                raise PolicyError(f"History update rejected at step {index}")
            self.stats["history_updates"] += 1
        self.stats["steps"] += 1
        return self._plan.popleft(), replanned

    def finish_history(self):
        """End the episode once, including when stopped between replans."""
        if self._finished:
            return
        self._finished = True
        if not self._started:
            return
        if self._transport_failed:
            # A timed-out socket might still be waiting for its previous reply.
            self.stats["history_cleanup"] = "unconfirmed_transport_error"
            return
        self.stats["history_cleanup"] = "end_unconfirmed"
        reply = self._infer({"episode_id": self._episode_id,
                             "history_session_id": self._session_id, "history_end": True})
        if reply.get("history_ended") is not True:
            raise PolicyError("History end rejected")
        self.stats["history_cleanup"] = "ended"

    def close(self):
        try:
            self.finish_history()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.close()
        except PolicyError as cleanup_error:
            if exc is None:
                raise
            self.stats["history_cleanup"] = f"error: {cleanup_error}"
