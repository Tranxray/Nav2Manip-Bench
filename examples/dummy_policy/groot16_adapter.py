"""Single-frame GR00T N1.6 with G1 eef22 state and raw12 actions. See docs/groot16.md."""
from pathlib import Path
import hashlib
import json

import numpy as np

if __package__:
    from . import g1_eef
    from .server import IMAGE_KEYS
else:
    import g1_eef
    from server import IMAGE_KEYS

MODEL = "nvidia/Eagle-Block2A-2B-v2"
HORIZON = 50
INTERVAL = 5
BASE_SEED = 42


def request_seed(episode_id, step):
    """Map a fixed five-step control interval to the original inference index."""
    if not episode_id or type(step) is not int or step < 0 or step % INTERVAL:
        raise ValueError("Expected an episode ID and a nonnegative multiple of five")
    key = json.dumps([BASE_SEED, episode_id, step // INTERVAL], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (1 << 63)


def _inputs(request, normalized, processor):
    from PIL import Image

    prompt = request["prompt"].strip().lower()
    if not prompt:
        raise ValueError("Expected a non-empty instruction")
    images = [Image.fromarray(request["observation/images"][k]) for k in IMAGE_KEYS]
    content = [{"type": "text", "text": prompt}]
    content.extend({"type": "image", "image": image, "max_pixels": 114688} for image in images)
    chat = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
    state = np.zeros((1, 128), dtype=np.float32)
    state[0, :22] = normalized
    return {
        "state": state, "state_mask": np.arange(128)[None, :] < 22,
        "embodiment_id": np.asarray(10, dtype=np.int64),
        "vlm_content": {"text": text, "conversation": chat, "images": images},
    }


def _load_model(root, config):
    import torch
    from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
    from gr00t.model.gr00t_n1d6.gr00t_n1d6 import Gr00tN1d6
    from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6DataCollator

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This example requires CUDA with bfloat16 support")
    config = dict(config, use_flash_attention=False, tune_visual=False, tune_llm=False,
                  tune_top_llm_layers=0, tune_projector=False, tune_diffusion_model=False,
                  tune_vlln=False, backbone_trainable_params_fp32=False)
    # The installed GR00T package provides the local Eagle processor and its Python code.
    options = {"trust_remote_code": True, "local_files_only": True}
    model, info = Gr00tN1d6.from_pretrained(
        str(root), config=Gr00tN1d6Config(**config), local_files_only=True,
        transformers_loading_kwargs=options, use_safetensors=True, output_loading_info=True,
        low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete GR00T checkpoint load ({key})")
    model.to(dtype=torch.bfloat16).requires_grad_(False).to("cuda").eval()
    collate = Gr00tN1d6DataCollator(MODEL, transformers_loading_kwargs=options)
    device = torch.cuda.current_device()

    def infer(request, state, seed):
        sample = _inputs(request, state, collate.processor)
        batch = collate([sample])["inputs"]
        if tuple(batch["state"].shape) != (1, 1, 128) or batch["input_ids"].shape[-1] > 40960:
            raise ValueError("Invalid state shape or Eagle context length")
        with torch.random.fork_rng(devices=[device]), torch.inference_mode():
            torch.random.default_generator.manual_seed(seed)
            torch.cuda.default_generators[device].manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actions = model.get_action(batch)["action_pred"]
            if tuple(actions.shape) != (1, HORIZON, 128):
                raise ValueError("Expected a single 50 × 128 prediction")
            return actions[0].float().cpu().numpy()

    return infer


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(metadata, checkpoint):
    if not checkpoint:
        raise ValueError("Pass --checkpoint with a local GR00T N1.6 checkpoint directory")
    if (metadata["action_horizon"] != HORIZON or metadata["recommended_replan_steps"] != INTERVAL
            or metadata["image_keys"] != IMAGE_KEYS or not metadata["accepts_native_image_size"]):
        raise ValueError("Use --horizon 50 --replan-steps 5 with three native RGB views")
    root = Path(checkpoint).expanduser().resolve(strict=True)
    config = json.loads((root / "config.json").read_bytes())
    expected = dict(model_type="Gr00tN1d6", model_name=MODEL, action_horizon=HORIZON,
                    max_state_dim=128, max_action_dim=128, apply_sincos_state_encoding=False,
                    use_relative_action=False)
    if any(config.get(key) != val for key, val in expected.items()):
        raise ValueError("Expected an N1.6 Eagle checkpoint with padded states and measured deltas")
    weights = sorted(root.glob("model*.safetensors"))
    if not weights:
        raise ValueError("Missing safetensors weights")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if shards != {p.name for p in weights} or (root / "model.safetensors").exists():
            raise ValueError("Checkpoint index does not match the local weight shards")
    elif [p.name for p in weights] != ["model.safetensors"]:
        raise ValueError("Expected a safetensors index for sharded weights")
    stats_path = root / "experiment_cfg" / "pooled_stats.json"
    stats = json.loads(stats_path.read_bytes())
    if (stats.get("state_schema") != "eef22" or stats.get("state_names") != g1_eef.STATE_NAMES
            or stats.get("sample_hz") != 20 or stats.get("action_mode") != "measured_delta"
            or stats.get("action_horizon") != HORIZON):
        raise ValueError("Expected G1 eef22 statistics for measured_delta at 20 Hz")

    def bounds(key, width):
        lo, hi = (np.asarray(stats[key][k], np.float32) for k in ("q01", "q99"))
        if (lo.shape != (width,) or hi.shape != (width,) or not np.isfinite([lo, hi]).all()
                or np.any(hi < lo) or (key == "states" and np.any(hi == lo))):
            raise ValueError(f"Invalid {key} quantiles")
        return lo, hi

    low, high = bounds("states", 22)
    amin, amax = bounds("action", 12)
    convert = g1_eef.G1State(root / "galbot_g1.urdf")
    metadata.update(
        model_family="groot_n16", model_state_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
        state_stats_schema="eef22", state_audit_enabled=True, state_audit_abs_tolerance=1e-4,
        state_q01=low.tolist(), state_q99=high.tolist(), inactive_left_gripper_width=0.,
        runtime_urdf_sha256=g1_eef.URDF_SHA256, policy_seed=BASE_SEED,
        policy_noise_mode="keyed_episode_inference_index", stats_sha256=_sha256(stats_path),
        checkpoint_sha256={f.name: _sha256(f) for f in [root / "config.json", *weights]},
    )
    if index.is_file():
        metadata["checkpoint_sha256"][index.name] = _sha256(index)
    infer = _load_model(root, config)

    def predict(request):
        seed = request_seed(request["episode_id"], request["step"])
        state = convert(request["observation/state"])
        normalized = np.clip(2 * (state - low) / (high - low) - 1, -1, 1)
        actions = np.asarray(infer(request, normalized, seed))
        if (actions.shape != (HORIZON, 128) or actions.dtype.kind != "f"
                or not np.isfinite(actions).all()):
            raise ValueError("Expected finite GR00T actions of shape (50, 128)")
        raw = 0.5 * (actions[:, :12].astype(np.float32) + 1) * (amax - amin) + amin
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite physical actions")
        wire = raw[:, [7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6]]
        wire[:, 10] = wire[:, 10] >= 0.5
        tol = metadata["state_audit_abs_tolerance"]
        outside = (state < low - tol) | (state > high + tol)
        return {"actions": wire, "state_audit": {
            "schema": "eef22", "values": state.tolist(), "outside_q01_q99": outside.tolist(),
        }}

    return predict
