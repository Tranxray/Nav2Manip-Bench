"""Navigation with an image history followed by single-frame π0.5. See docs/navpi05.md."""

import atexit
import importlib
import logging
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys

import msgpack
import numpy as np

from . import server


def stop_index(velocity, speed, yaw):
    """Return the start of the stationary suffix, including an empty suffix."""
    v = np.asarray(velocity, dtype=np.float64)
    if v.shape != (50, 3) or not np.isfinite(v).all():
        raise ValueError("Expected finite [50, 3] body velocities")
    moving = (np.hypot(v[:, 0], v[:, 1]) >= speed) | (np.abs(v[:, 2]) >= yaw)
    return int(np.flatnonzero(moving)[-1]) + 1 if moving.any() else 0


def _move(model, device):
    import torch

    model.to(device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _send(connection, data):
    connection.send_bytes(msgpack.packb(data, use_bin_type=True, default=server._encode_array))


def _receive(connection):
    return msgpack.unpackb(connection.recv_bytes(20 * 1024**2), raw=False, object_hook=server._decode_array)


def _run_manipulation(connection, root):
    from . import pi05_adapter

    meta = server.metadata(50, 5)
    loaded = []
    predict = pi05_adapter.load(meta, root, on_loaded=loaded.append)
    if meta["model_state_schema"] != "eef22":
        raise ValueError("Use an eef22 post-navigation π0.5 checkpoint")
    model, = loaded
    _move(model._model, "cpu")
    active = False
    _send(connection, meta)
    while True:
        try:
            op, request = _receive(connection)
        except EOFError:
            return
        if op == "activate" or op == "park":
            active = op == "activate"
            _move(model._model, model._pytorch_device if active else "cpu")
            _send(connection, True)
        elif op == "infer" and active:
            _send(connection, predict(request))
        else:
            raise ValueError("Invalid manipulation operation or inactive model")


class Manipulator:
    """Keep OpenPI in its own Python environment. Only this process controls placement."""

    def __init__(self, python, root):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.pipe, child = Pipe()
        with child:
            self.worker = subprocess.Popen(
                [python, "-m", "examples.dummy_policy.navpi05_adapter", str(child.fileno()), str(root)],
                pass_fds=(child.fileno(),), env=env, cwd=Path(__file__).resolve().parents[2],
            )
        atexit.register(self.close)
        try:
            self.meta = self.read(1200)
        except BaseException:
            self.close()
            raise

    def read(self, timeout):
        if not self.pipe.poll(timeout):
            self.close()
            raise TimeoutError("π0.5 worker timed out")
        return _receive(self.pipe)

    def call(self, operation, data=None):
        _send(self.pipe, [operation, data])
        return self.read(120)

    def close(self):
        self.pipe.close()
        try:
            self.worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()


class TwoStage:
    def __init__(self, nav, manip, convert, meta):
        self.nav = nav
        self.manip = manip
        self.convert = convert
        self.low = np.array(meta["state_q01"], dtype=np.float32)
        self.high = np.array(meta["state_q99"], dtype=np.float32)
        self.tol = meta["state_audit_abs_tolerance"]
        self.navigating = True
        self.session = None

    def on_disconnect(self):
        self.session = None

    def place(self, navigation):
        if self.navigating == navigation:
            return
        if navigation:
            self.manip.call("park")
            _move(self.nav.model, self.nav.device)
        else:
            _move(self.nav.model, "cpu")
            self.manip.call("activate")
        self.navigating = navigation

    def __call__(self, request):
        episode = request["episode_id"]
        identity = episode, request["history_session_id"]
        step = request.get("step")
        if request.get("history_reset"):
            if step != 0:
                raise ValueError("Expected history reset at step zero")
            self.place(True)
            self.pending = False
            self.session = identity
            self.next_step = 0
        if self.session != identity:
            raise ValueError("Unknown episode or session")
        if request.get("history_end"):
            self.session = None
            return {"history_ended": True}
        if step != self.next_step:
            raise ValueError("Expected consecutive control steps")
        self.next_step += 1
        images = request["observation/images"]
        if request.get("history_update_only"):
            if self.navigating:
                self.nav.observe(episode, step, images)
            return {"history_updated": True}
        if not request["prompt"].strip():
            raise ValueError("Expected a nonempty instruction")
        if self.navigating:
            if not self.pending:
                result = self.navigate(request)
                if result is not None:
                    return result
            logging.info("Switching to π0.5 for %s at step %s", episode, step)
            self.place(False)
        data = {k: request[k] for k in ("episode_id", "step", "prompt", "observation/state", "observation/images")}
        return self.manip.call("infer", data)

    def navigate(self, request):
        state = request["observation/state"]
        eef = np.asarray(self.convert(state), dtype=np.float32)
        if eef.shape != (22,) or not np.isfinite(eef).all():
            raise ValueError("Expected finite eef22")
        step = request["step"]
        self.nav.observe(request["episode_id"], step, request["observation/images"], reset=step == 0)
        out = self.nav.infer_current(request["prompt"], eef22=eef)
        if out.get("action_schema") != "navfom_base_velocity_v1":
            raise ValueError("Expected navfom_base_velocity_v1")
        velocity = np.asarray(out["base_velocity"], dtype=np.float32)
        delta = np.asarray(out["base_delta"], dtype=np.float32)
        stop = stop_index(velocity, 0.03, 0.05)
        if delta.shape != velocity.shape or not np.allclose(delta, 0.05 * velocity, atol=1e-6):
            raise ValueError("Expected 20 Hz body deltas")
        if stop == 0 or stop_index(velocity, 0.06, 0.10) == 0:
            return None
        self.pending = stop <= 5
        actions = np.zeros((50, 11), dtype=np.float32)
        actions[:, :3] = delta
        actions[:, 3] = state[server.STATE_NAMES.index("torso_lift")]
        actions[:, 10] = state[server.STATE_NAMES.index("right_gripper_width")] < 0.06
        outside = (eef < self.low - self.tol) | (eef > self.high + self.tol)
        return {"actions": actions, "state_audit": {
            "schema": "eef22", "values": eef.tolist(), "outside_q01_q99": outside.tolist(),
        }}


def load(metadata, checkpoint):
    from .g1_eef import G1State, URDF_SHA256

    if (metadata["action_horizon"] != 50 or metadata["recommended_replan_steps"] != 5
            or not metadata["accepts_native_image_size"]):
        raise ValueError("Use --horizon 50 --replan-steps 5 with native images")
    root = Path(checkpoint).expanduser().resolve(strict=True)
    convert = G1State(root / "manipulation" / "galbot_g1.urdf")
    module, name = os.environ["NAVPI05_HISTORY_CLASS"].split(":", 1)
    factory = getattr(importlib.import_module(module), name)
    manip = Manipulator(os.environ["PI05_PYTHON"], root / "manipulation")
    try:
        if manip.meta["runtime_urdf_sha256"] != URDF_SHA256:
            raise ValueError("Mismatched G1 robot")
        nav = factory(str(root / "navigation"), siglip_path=str(root / "siglip"),
                      dinov2_path=str(root / "dinov2"), device="cuda:0", seed=42)
        budget = int(nav.config.frame_budget)
        if budget <= 0:
            raise ValueError("Expected a positive history frame budget")
        metadata.update(manip.meta)
        metadata.update(
            model_family="navpi05", policy_memory="navigation_history",
            max_history_head_images=budget, history_head_image_key=server.IMAGE_KEYS[0],
            history_sampling_owner="policy_server", history_stream_protocol_version=1,
            history_stream_requires_end=True, nav_stats_sha256=nav.codec.sha256, nav_seed=42,
        )
        return TwoStage(nav, manip, convert, metadata)
    except BaseException:
        manip.close()
        raise


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        _run_manipulation(channel, Path(sys.argv[2]))
