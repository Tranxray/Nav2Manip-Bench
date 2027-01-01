"""Single-frame NavFoM MLP adapter for G1 checkpoints. See docs/navfom.md."""

import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import g1_eef
    from .server import IMAGE_KEYS
else:
    import g1_eef
    from server import IMAGE_KEYS


def _tower_images(request, processor):
    from PIL import Image

    size = (getattr(processor, "crop_size", None) or processor.size)["height"]
    fill = tuple(int(x * 255) for x in processor.image_mean)
    images = []
    for key in IMAGE_KEYS:
        image = Image.fromarray(request["observation/images"][key])
        w, h = image.size
        side = max(w, h)
        square = Image.new("RGB", (side, side), fill)
        square.paste(image, ((side - w) // 2, (side - h) // 2))
        images.append(square.resize((size, size)))
    return images


def _tokens(tokenizer, prompt):
    prompt = prompt.strip().lower()
    if not prompt:
        raise ValueError("Expected a non-empty instruction")
    index = tokenizer.convert_tokens_to_ids("<Traj>")
    if index is None or index == tokenizer.unk_token_id:
        raise ValueError("The NavFoM tokenizer must contain <Traj>")
    ids, = tokenizer([prompt], add_special_tokens=True, truncation=False)["input_ids"]
    # Three views each occupy 64 patches and a camera token. One token encodes the state.
    if len(ids) + 1 + 196 > 3072:
        raise ValueError("Instruction exceeds the 3072-token context")
    return tokenizer.pad({"input_ids": [[*ids, index]]}, padding=True, return_tensors="pt")


def _load_model(root):
    # Select a local model implementation explicitly. Never import a class named by the checkpoint.
    module, _, name = os.environ.get("NAVFOM_MODEL_CLASS", "").partition(":")
    if not module or not name:
        raise ValueError("Set NAVFOM_MODEL_CLASS to the installed G1 model class as module:ClassName")
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This example requires CUDA with bfloat16 support")
    cls = getattr(importlib.import_module(module), name)
    model_dir = root / "policy"
    config = cls.config_class.from_pretrained(str(model_dir), local_files_only=True)
    config.siglip_path = str(root / "siglip")
    config.dinov2_path = str(root / "dinov2")
    config.unfreeze_mm_vision_tower = False
    config.momanip_defer_vision = True
    config._attn_implementation = "sdpa"
    model, report = cls.from_pretrained(str(model_dir), config=config, local_files_only=True,
                                        torch_dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True)
    if any(report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("NavFoM weights do not match the G1 model")
    processors = model.initialize_vision()
    if len(processors) != 2:
        raise ValueError("Expected SigLIP and DINOv2 image processors")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), padding_side="right", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to("cuda").eval()

    def infer(request, state):
        tokens = _tokens(tokenizer, request["prompt"])
        pixels = []
        for processor in processors:
            rgb = _tower_images(request, processor)
            tensor = processor(images=rgb, return_tensors="pt")["pixel_values"]
            if tensor.ndim != 4 or tensor.shape[:2] != (3, 3):
                raise ValueError("Expected three RGB images per vision tower")
            pixels.append(tensor.unsqueeze(0).to("cuda"))
        inputs = {key: tokens[key].to("cuda") for key in ("input_ids", "attention_mask")}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(**inputs, pixel_values=pixels, state=torch.from_numpy(state[None]).to("cuda"))
            return result["actions"].float().cpu().numpy()

    return infer


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checkpoint_files(root):
    paths = []
    for folder in ("policy", "siglip", "dinov2"):
        base = root / folder
        index = base / "model.safetensors.index.json"
        files = sorted(base.glob("model*.safetensors"))
        if index.is_file():
            shards = set(json.loads(index.read_bytes())["weight_map"].values())
            if not files or shards != {p.name for p in files} or (base / "model.safetensors").exists():
                raise ValueError(f"Invalid {folder} shard index")
        elif [p.name for p in files] != ["model.safetensors"]:
            raise ValueError(f"Expected {folder} safetensors or a shard index")
        if not (base / "config.json").is_file():
            raise ValueError(f"Missing {folder} configuration")
        paths.extend(files)
        paths.extend(sorted(p for p in base.iterdir() if p.suffix in {".json", ".txt", ".jinja"} and p.is_file()))
    return {str(p.relative_to(root)): _digest(p) for p in paths}


def load(metadata, checkpoint):
    if not checkpoint:
        raise ValueError("Pass --checkpoint with a NavFoM inference directory")
    if (metadata["action_horizon"] != 50 or metadata["image_keys"] != IMAGE_KEYS
            or not metadata["accepts_native_image_size"]):
        raise ValueError("Use --horizon 50 with three native RGB views")
    root = Path(checkpoint).expanduser().resolve(strict=True)
    cfg = json.loads((root / "policy/config.json").read_bytes())
    if (cfg.get("action_model") != "mlp" or cfg.get("momanip_adapter") is not True
            or cfg.get("action_dim") != 11 or cfg.get("streaming_num") != 50):
        raise ValueError("Expected a G1 NavFoM MLP with 50 × 11 outputs")
    stats_path = root / "momanip_robocasa12_action_stats.json"
    stats = json.loads(stats_path.read_bytes())
    if (stats.get("state_schema") != "eef22" or stats.get("state_names") != g1_eef.STATE_NAMES
            or stats.get("sample_hz") != 20 or stats.get("action_mode") != "measured_delta"
            or stats.get("action_horizon") != 50):
        raise ValueError("Expected G1 eef22 statistics for measured_delta at 20 Hz")

    def bounds(key, width):
        low, high = (np.asarray(stats[key][field], dtype=np.float32) for field in ("q01", "q99"))
        if (low.shape != (width,) or high.shape != (width,) or not np.isfinite([low, high]).all()
                or np.any(low > high) or (key == "states" and np.any(low == high))):
            raise ValueError(f"Invalid {key} quantiles")
        return low, high

    lo, hi = bounds("states", 22)
    amin, amax = bounds("action", 12)
    convert = g1_eef.G1State(root / "galbot_g1.urdf")
    metadata.update(
        model_family="navfom", model_state_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
        state_stats_schema="eef22", state_audit_enabled=True, state_audit_abs_tolerance=1e-4,
        state_q01=lo.tolist(), state_q99=hi.tolist(), inactive_left_gripper_width=0.,
        runtime_urdf_sha256=g1_eef.URDF_SHA256, policy_noise_mode="deterministic",
        stats_sha256=_digest(stats_path), checkpoint_sha256=_checkpoint_files(root),
    )
    infer = _load_model(root)

    def predict(request):
        state = convert(request["observation/state"])
        scaled = np.clip((state - lo) / (hi - lo) * 2 - 1, -1, 1)
        result = np.asarray(infer(request, scaled))
        if result.shape != (1, 50, 11) or result.dtype.kind != "f" or not np.isfinite(result).all():
            raise ValueError("Expected a finite NavFoM prediction of shape (1, 50, 11)")
        raw = 0.5 * (result[0].astype(np.float32) + 1) * (amax[:11] - amin[:11]) + amin[:11]
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite physical actions")
        wire = raw[:, [7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6]]
        wire[:, 10] = wire[:, 10] >= 0.5
        tol = metadata["state_audit_abs_tolerance"]
        outside = (state < lo - tol) | (state > hi + tol)
        return {"actions": wire, "state_audit": {
            "schema": "eef22", "values": state.tolist(), "outside_q01_q99": outside.tolist(),
        }}

    return predict
