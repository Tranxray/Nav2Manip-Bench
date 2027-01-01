"""Serve a user-trained, single-frame OpenPI pi0.5 policy. See docs/pi05.md."""

from pathlib import Path
import hashlib
import json

import numpy as np


HORIZON = 50
CAMERAS = {
    "observation.rgbs.camera_front_head_left_rgb": "base_0_rgb",
    "observation.rgbs.camera_left_wrist": "left_wrist_0_rgb",
    "observation.rgbs.camera_right_wrist": "right_wrist_0_rgb",
}


def _load_policy(root):
    # OpenPI belongs in the policy environment only.
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import SimpleDataConfig, TrainConfig

    cfg = TrainConfig(
        name="nav2manip_pi05_joint22",
        exp_name="inference",
        model=Pi0Config(pi05=True, action_dim=32, action_horizon=HORIZON, max_token_len=500,
                        pytorch_compile_mode=None),
        data=SimpleDataConfig(data_transforms=lambda _: transforms.Group()),
    )
    # The adapter handles quantiles. Keep OpenPI's model transforms and tokenizer.
    return create_trained_policy(cfg, root, norm_stats={})


def _bounds(stats, field, width):
    try:
        lo, hi = (np.asarray(stats[field][k], dtype=np.float32) for k in ("q01", "q99"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Expected {field}.q01 and {field}.q99") from exc
    if (lo.shape != (width,) or hi.shape != (width,) or not np.isfinite([lo, hi]).all()
            or np.any(hi < lo)):
        raise ValueError(f"Invalid {field} bounds. Expected {width} finite, ordered pairs.")
    return lo, hi


def request_seed(episode_id, step):
    message = f"0:openpi_policy:{episode_id}:{step}".encode()
    return int.from_bytes(hashlib.blake2b(message, digest_size=8).digest(), "little")


def _mask_velocity(module, inputs, velocity):
    # The last raw12 channel and model padding must stay zero at every Euler step.
    masked = velocity.clone()
    masked[..., 11:] = 0
    return masked


def _noise(request):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = torch.Generator(device=device)
    rng.manual_seed(request_seed(request["episode_id"], request["step"]))
    noise = torch.normal(0., 1., size=(1, HORIZON, 32), device=device,
                         dtype=torch.float32, generator=rng)
    noise[..., 11:] = 0
    return noise.cpu().numpy()


def _eef_converter(root, stats, low, high, metadata):
    if __package__:
        from . import g1_eef
    else:
        import g1_eef

    if not (root / "model.safetensors").is_file():
        raise ValueError("eef22 expects PyTorch model.safetensors")
    if stats.get("state_names") != g1_eef.STATE_NAMES or np.any(high <= low):
        raise ValueError("Invalid eef22 state order or quantile range")
    if (stats.get("action_mode") != "measured_delta" or stats.get("action_horizon") != HORIZON
            or stats.get("sample_hz") != 20):
        raise ValueError("Expected measured_delta actions at 20 Hz with horizon 50")
    convert = g1_eef.G1State(root / "galbot_g1.urdf")
    with (root / "model.safetensors").open("rb") as stream:
        weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata.update(
        model_state_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
        state_stats_schema="eef22", state_audit_enabled=True, state_audit_abs_tolerance=1e-4,
        state_q01=low.tolist(), state_q99=high.tolist(), inactive_left_gripper_width=0.,
        runtime_urdf_sha256=g1_eef.URDF_SHA256, policy_noise_mode="keyed", policy_seed=0,
        checkpoint_sha256=weights_hash, stats_sha256=hashlib.sha256(
            (root / "momanip_robocasa12_action_stats.json").read_bytes()).hexdigest(),
    )
    return convert


def load(metadata, checkpoint, *, on_loaded=None):
    """Load a compatible checkpoint once and return a server prediction function."""
    if not checkpoint:
        raise ValueError("Pass --checkpoint with a local OpenPI checkpoint directory")
    if metadata["action_horizon"] != HORIZON or not metadata["accepts_native_image_size"]:
        raise ValueError("Use --horizon 50 and omit --image-size")
    if metadata["model_state_schema"] != "joint22" or set(metadata["image_keys"]) != set(CAMERAS):
        raise ValueError("Expected joint22 and three Nav2Manip cameras")

    root = Path(checkpoint).expanduser().resolve(strict=True)
    if (root / "params").is_dir() == (root / "model.safetensors").is_file():
        raise ValueError("Provide exactly one of params/ or model.safetensors")
    stats = json.loads((root / "momanip_robocasa12_action_stats.json").read_text(encoding="utf-8"))
    if stats.get("state_schema") not in ("joint22", "eef22"):
        raise ValueError("Expected joint22 or eef22 training statistics")
    low, high = _bounds(stats, "states", 22)
    amin, amax = _bounds(stats, "action", 12)
    convert = (_eef_converter(root, stats, low, high, metadata)
               if stats["state_schema"] == "eef22" else None)
    model = _load_policy(root)
    if convert is not None:
        # Pinned OpenPI accepts initial noise but has no per-step action mask.
        model._model.action_out_proj.register_forward_hook(_mask_velocity)

    def predict(request):
        prompt = request["prompt"].strip().lower()
        if not prompt:
            raise ValueError("Expected a non-empty instruction")
        state = request["observation/state"]
        if convert is not None:
            state = convert(state)
        scaled = np.zeros(22, np.float32)
        np.divide(state - low, high - low, out=scaled, where=high > low)
        scaled = np.where(high > low, np.clip(2 * scaled - 1, -1, 1), 0.0).astype(np.float32)
        if convert is not None:
            # The baseline tokenizes all 32 entries, including ten padding zeros.
            # OpenPI's default padding happens after state tokenization.
            scaled = np.pad(scaled, (0, 10))
        images = {name: request["observation/images"][key] for key, name in CAMERAS.items()}
        inputs = {
            "image": images,
            "image_mask": {name: np.True_ for name in images},
            "state": scaled,
            "prompt": prompt,
        }
        result = (model.infer(inputs, noise=_noise(request))
                  if convert is not None else model.infer(inputs))
        actions = np.asarray(result["actions"])
        if actions.shape != (HORIZON, 32) or actions.dtype.kind != "f" or not np.isfinite(actions).all():
            raise ValueError("Expected finite floating point OpenPI actions of shape (50, 32)")
        raw = 0.5 * (actions[:, :12].astype(np.float32) + 1) * (amax - amin) + amin
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite physical actions")
        # EEF, gripper, base, lift, unused -> base, lift, EEF, binary gripper.
        wire = raw[:, [7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6]]
        wire[:, 10] = wire[:, 10] >= 0.5
        if convert is None:
            return wire
        tol = metadata["state_audit_abs_tolerance"]
        outside = (state < low - tol) | (state > high + tol)
        return {"actions": wire, "state_audit": {
            "schema": "eef22", "values": state.tolist(), "outside_q01_q99": outside.tolist(),
        }}

    if on_loaded is not None:
        on_loaded(model)
    return predict
