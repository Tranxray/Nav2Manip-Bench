"""Read packaged states and commands, and save policy traces atomically."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from long_horizon_vla.benchmark.config import _json_default, file_sha256
from long_horizon_vla.benchmark.initial_snapshot import read_snapshot

STATE_FORMAT = "momanip_benchmark_initial_state_v1"
COMMAND_FORMAT = "momanip_benchmark_certificate_commands_v1"


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.inprogress")


def json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def rng_to_json(rng: Any, numpy_rng: Any, python_rng: Any) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = numpy_rng
    version, internal, gauss = python_rng
    return {"task_bit_generator": json_safe(rng),
            "numpy_legacy": {"name": name, "keys": np.asarray(keys).tolist(), "pos": int(pos),
                             "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
            "python_random": {"version": version, "internal": list(internal), "gauss": gauss}}


def rng_from_json(payload: dict[str, Any]) -> tuple[Any, Any, Any]:
    numpy_legacy = payload["numpy_legacy"]
    numpy_rng = (numpy_legacy["name"], np.asarray(numpy_legacy["keys"], dtype=np.uint32),
                 numpy_legacy["pos"], numpy_legacy["has_gauss"], numpy_legacy["cached_gaussian"])
    python = payload["python_random"]
    python_rng = (python["version"], tuple(python["internal"]), python["gauss"])
    return payload["task_bit_generator"], numpy_rng, python_rng


def load_state(directory: Path) -> tuple[np.ndarray, dict[str, np.ndarray], Any, dict[str, Any]]:
    directory = Path(directory)
    with np.load(directory / "initial_state.npz", allow_pickle=False) as data:
        state = data["integration_state"].copy()
        model_state = {key.removeprefix("model__"): data[key].copy()
                       for key in data.files if key.startswith("model__")}
    context = json.loads((directory / "initial_context.json").read_text(encoding="utf-8"))
    if context.get("format") != STATE_FORMAT:
        raise ValueError(f"unexpected initial state format in {directory}")
    digest = hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()
    if digest != context["integration_state_sha256"]:
        raise ValueError(f"integration state hash mismatch in {directory}")
    model_capture_contract(context)
    if 'model_capture' in context:
        from long_horizon_vla.benchmark.capture import validate_capture_parameters
        validate_capture_parameters(context['model_capture'], model_state)
    return state, model_state, read_snapshot(directory / "initial_snapshot.h5"), context


def model_capture_contract(context: dict[str, Any]):
    """Absent old metadata remains absent; present invalid metadata never falls back."""
    if not isinstance(context, dict):
        raise ValueError('invalid capture context')
    if 'model_capture' not in context:
        return None, 'legacy_missing'
    from long_horizon_vla.benchmark.capture import validate_capture_model_profile
    capture = context['model_capture']
    validate_capture_model_profile(capture)
    return capture, 'present'


def load_commands(directory: Path) -> list[Any]:
    """Load a packaged expert certificate after verifying its file digest."""
    from long_horizon_vla.benchmark.command_io import read_commands

    directory = Path(directory)
    meta = json.loads((directory / "commands.meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != COMMAND_FORMAT:
        raise ValueError(f"unexpected command format in {directory}")
    path = directory / "commands.h5"
    if file_sha256(path) != meta["commands_h5_sha256"]:
        raise ValueError(f"command file hash mismatch in {directory}")
    return read_commands(path, meta["command_count"], meta["none_command_steps"])


def save_trace(path: Path, *, qpos: np.ndarray, qvel: np.ndarray, time: np.ndarray,
               extra: dict[str, np.ndarray] | None = None) -> str:
    path = Path(path)
    tmp = _tmp(path)
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, qpos=qpos, qvel=qvel, time=time, **(extra or {}))
    tmp.replace(path)
    return file_sha256(path)


def load_trace(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}
