"""Per-episode G1 MemoryVLA adapter. See docs/memoryvla.md."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import random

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


def _seed(episode):
    key = f"42:memoryvla:{episode}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def _load_model(path):
    import torch

    module, sep, name = os.environ.get("MEMORYVLA_POLICY_CLASS", "").partition(":")
    if not (module and sep and name):
        raise ValueError("Set MEMORYVLA_POLICY_CLASS to your installed G1 module:ClassName")
    policy_type = getattr(importlib.import_module(module), name)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    policy = policy_type.from_checkpoint(str(path), device="cuda:0", dtype=torch.bfloat16)
    if Path(policy.normalizer.path).resolve() != (path.parents[1] / "momanip_statistics.json").resolve():
        raise ValueError("The policy loaded different normalization statistics")
    if getattr(policy.model, "use_ema", False) or policy.model.cog_mem_bank.mem_length != 16:
        raise ValueError("Expected a non-EMA model with a 16-entry memory bank")
    policy.model.llm_backbone.policy_hidden_only = True
    policy.model.llm_backbone.llm.config.use_cache = False
    return policy, torch.manual_seed


class _Session:
    def __init__(self, policy, seed, convert, bounds):
        self.policy = policy
        self.seed = seed
        self.convert = convert
        self.lo, self.hi = bounds
        self.episode = None
        self.last_step = None
        self.prompt = None

    def on_disconnect(self):
        if self.episode is not None:
            self.policy.reset(self.episode)
        self.episode = self.last_step = self.prompt = None

    def __call__(self, request):
        from PIL import Image

        episode, step, prompt = request["episode_id"], request["step"], request["prompt"]
        if not episode.strip() or not prompt.strip():
            raise ValueError("Expected a nonempty episode ID and instruction")
        if any(request.get(k) for k in ("history_update_only", "history_end", "history_reset")):
            raise ValueError("MemoryVLA updates its memory on inference only")
        if step == 0:
            self.on_disconnect()
            self.seed(_seed(episode))
            self.episode, self.prompt = episode, prompt
        elif episode != self.episode or prompt != self.prompt or step != self.last_step + 5:
            raise ValueError("Start at step 0 and send consecutive replans for the same episode and instruction")

        state = self.convert(request["observation/state"])
        views = [Image.fromarray(np.ascontiguousarray(request["observation/images"][key])) for key in IMAGE_KEYS]
        result = self.policy.predict(images=views, state=state, instruction=prompt, environment_id=episode,
                                     frame_index=step, reset=step == 0, ddim_steps=10, cfg_scale=1.5)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if (actions.shape != (50, 11) or not np.isfinite(actions).all()
                or not np.isin(actions[:, 10], (0., 1.)).all()):
            raise ValueError("Expected 50 × 11 finite wire actions with binary gripper commands")
        self.last_step = step
        outside = (state < self.lo - 1e-4) | (state > self.hi + 1e-4)
        return {"actions": actions, "state_audit": {
            "schema": "eef22", "values": state.tolist(), "outside_q01_q99": outside.tolist(),
        }}


def load(metadata, checkpoint):
    if not checkpoint:
        raise ValueError("Pass --checkpoint pointing to a G1 MemoryVLA .pt file")
    if (metadata["action_horizon"] != 50 or metadata["recommended_replan_steps"] != 5
            or metadata["image_keys"] != IMAGE_KEYS or not metadata["accepts_native_image_size"]):
        raise ValueError("Use --horizon 50 --replan-steps 5 with native RGB")
    path = Path(checkpoint).expanduser().absolute()
    if path.suffix != ".pt" or path.parent.name != "checkpoints" or not path.is_file():
        raise ValueError("Expected a checkpoints/*.pt file")
    root = path.parents[1]
    config = json.loads((root / "config.json").read_bytes())
    required = dict(action_dim=11, state_dim=22, future_action_window_size=49, use_ema=False, mem_length=16,
                    retrieval_layers=2, fusion_type="gate", consolidate_type="tome", use_timestep_pe=True)
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Incompatible G1 memory or action configuration")
    stats_path = root / "momanip_statistics.json"
    stats = json.loads(stats_path.read_bytes())
    if (stats.get("state_schema") != "eef22" or stats.get("state_names") != g1_eef.STATE_NAMES
            or stats.get("action_mode") != "measured_delta" or stats.get("action_horizon") != 50
            or stats.get("sample_hz") != 20):
        raise ValueError("Expected eef22 and measured_delta statistics for a 50-step G1 model")
    lo, hi = (np.asarray(stats["states"][k], dtype=np.float32) for k in ("q01", "q99"))
    if lo.shape != (22,) or hi.shape != (22,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Invalid eef22 state quantiles")
    convert = g1_eef.G1State(root / "galbot_g1.urdf")
    metadata.update(
        model_family="memoryvla", model_state_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
        policy_memory="native_cogmembank_permembank_per_episode", policy_seed=42,
        policy_noise_mode="episode_seeded_global_generator", ddim_steps=10, cfg_scale=1.5,
        state_stats_schema="eef22", state_audit_enabled=True, state_audit_abs_tolerance=1e-4,
        state_q01=lo.tolist(), state_q99=hi.tolist(), inactive_left_gripper_width=0.,
        runtime_urdf_sha256=g1_eef.URDF_SHA256, checkpoint_sha256=_digest(path),
        stats_sha256=_digest(stats_path), config_sha256=_digest(root / "config.json"),
        dataset_statistics_sha256=_digest(root / "dataset_statistics.json"),
    )
    policy, seed = _load_model(path)
    return _Session(policy, seed, convert, (lo, hi))
