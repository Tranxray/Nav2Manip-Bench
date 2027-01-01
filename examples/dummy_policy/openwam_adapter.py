"""OpenWAM G1 single-frame policy. See docs/openwam.md for the required runtime."""

import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import g1_eef
    from .server import IMAGE_KEYS
else:
    import g1_eef
    from server import IMAGE_KEYS


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checkpoint(root):
    models = sorted(root.glob("checkpoint_step_*.safetensors"))
    if len(models) != 1:
        raise ValueError("Expected one checkpoint_step_*.safetensors")
    tokenizer = sorted(p for p in (root / "tokenizer").rglob("*") if p.is_file())
    if not tokenizer:
        raise ValueError("Expected a local tokenizer")
    bindings = root / "momanip_bindings.json"
    paths = [models[0], root / "config.yaml", root / "normalization_stats.npy", bindings, *tokenizer]
    hashes = {str(p.relative_to(root)): _digest(p) for p in paths}
    if hashes["normalization_stats.npy"] != json.loads(bindings.read_bytes())["normalization_sha256"]:
        raise ValueError("Normalization statistics differ from the checkpoint bindings")
    return models[0].name, hashes


def _load_model(root, name):
    from openwam.deploy.server import _build_argparser, build_server_from_config, resolve_deploy_args

    args = _build_argparser().parse_args([
        "--config", str(root / "deploy.yaml"), "--ckpt-dir", str(root / "checkpoint"),
        "--ckpt-name", name, "--inference-mode", "sync", "--inference-horizon", "5",
    ])
    config, folder = resolve_deploy_args(args)
    server = build_server_from_config(cfg=config, ckpt_dir=folder, ckpt_name=name, device="cuda:0")
    server._init_policy()
    return server


def _validate_runtime(server):
    cfg = server.cfg
    if (cfg.inference.denoise_steps != 10 or cfg.inference.denoise_mode != "sync"
            or cfg.inference.inference_mode != "sync" or cfg.inference.inference_horizon != 5
            or not cfg.optimization.compile.enabled or not cfg.optimization.dit_cache.enabled
            or cfg.optimization.decode_video):
        raise ValueError("Expected synchronous 10-step denoising, compilation and DiT cache, without video decoding")
    if getattr(server.engine.architecture, "binary_command_dims", None):
        raise ValueError("Expected G1 physical actions without extra binary projections")


def _wire(actions):
    if hasattr(actions, "detach"):
        actions = actions.detach().float().cpu().numpy()
    raw = np.asarray(actions)
    if raw.shape != (32, 11) or raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("Expected 32 × 11 finite physical OpenWAM actions")
    wire = raw.astype(np.float32)[:, [7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6]]
    wire[:, 10] = wire[:, 10] >= 0.5
    return wire


def load(metadata, checkpoint):
    from PIL import Image

    if not checkpoint:
        raise ValueError("Pass --checkpoint with an OpenWAM inference directory")
    if (metadata["action_horizon"] != 32 or metadata["recommended_replan_steps"] != 5
            or metadata["image_keys"] != IMAGE_KEYS or not metadata["accepts_native_image_size"]):
        raise ValueError("Use --horizon 32 --replan-steps 5 with three native RGB views")
    root = Path(checkpoint).expanduser().resolve(strict=True)
    stats_path = root / "reference_action_stats.json"
    stats = json.loads(stats_path.read_bytes())
    if (stats.get("state_schema") != "eef22" or stats.get("state_names") != g1_eef.STATE_NAMES
            or stats.get("sample_hz") != 20 or stats.get("action_mode") != "measured_delta"):
        raise ValueError("Expected eef22 audit statistics for measured_delta at 20 Hz")
    lo, hi = (np.asarray(stats["states"][k], dtype=np.float32) for k in ("q01", "q99"))
    if (lo.shape != (22,) or hi.shape != (22,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo)):
        raise ValueError("Invalid eef22 quantiles")
    convert = g1_eef.G1State(root / "galbot_g1.urdf")
    name, hashes = _checkpoint(root / "checkpoint")
    metadata.update(
        model_family="openwam", model_state_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
        state_stats_schema="eef22", state_audit_enabled=True, state_audit_abs_tolerance=1e-4,
        state_q01=lo.tolist(), state_q99=hi.tolist(), inactive_left_gripper_width=0.,
        runtime_urdf_sha256=g1_eef.URDF_SHA256, policy_noise_mode="fixed_seed", policy_seed=42,
        stats_sha256=_digest(stats_path), checkpoint_sha256=hashes, deploy_sha256=_digest(root / "deploy.yaml"),
        openwam_denoise_steps=10, openwam_denoise_mode="sync", openwam_compile=True,
        openwam_dit_cache=True, openwam_decode_video=False, openwam_binary_command_dims=[],
    )
    server = _load_model(root, name)
    _validate_runtime(server)

    def predict(request):
        state = convert(request["observation/state"])
        prompt = request["prompt"].strip().lower()
        if not prompt:
            raise ValueError("Expected a nonempty instruction")
        views = ("head_camera", "left_wrist_camera", "right_wrist_camera")
        images = {view: Image.fromarray(request["observation/images"][key])
                  for view, key in zip(views, IMAGE_KEYS, strict=True)}
        # The native preprocessor handles the canvas, rot6d and min-max scaling.
        obs = {"images": images, "state": state.tolist(), "prompt": prompt}
        inputs = server._obs_preprocessor.preprocess(obs)
        conditions = server._policy._build_conditions(inputs)
        conditions["seed"] = 42
        actions = _wire(server.engine.generate(conditions)["actions"])
        tol = metadata["state_audit_abs_tolerance"]
        outside = (state < lo - tol) | (state > hi + tol)
        return {"actions": actions, "state_audit": {
            "schema": "eef22", "values": state.tolist(), "outside_q01_q99": outside.tolist(),
        }}

    # Trigger compilation before the evaluator starts its episode timer.
    for _ in range(2):
        predict({"observation/state": np.zeros(22, np.float32), "prompt": "pick up the object.",
                 "observation/images": {key: np.zeros((480, 640, 3), np.uint8) for key in IMAGE_KEYS}})
    return predict
