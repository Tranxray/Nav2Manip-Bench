"""Exercise the standalone policy over real sockets with the benchmark client."""

from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from examples.dummy_policy import server
from long_horizon_vla.agent.policy import WebsocketPolicyClient
from long_horizon_vla.runtime.policy_client import PolicySession, validate_metadata


@contextmanager
def running(**options):
    with server.make_server(port=0, **options) as endpoint:
        thread = Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            port = endpoint.socket.getsockname()[1]
            with WebsocketPolicyClient(port=port, connect_timeout_s=2, retry_interval_s=0.05) as client:
                yield client, port
        finally:
            endpoint.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()


def observation(size=None):
    state = np.zeros(22, dtype=np.float32)
    state[3], state[19] = 0.15, 0.0625
    return {
        "observation/state": state,
        "observation/images": {key: np.zeros((*(size or server.NATIVE_SIZES[key]), 3), np.uint8)
                               for key in server.IMAGE_KEYS},
        "episode_id": "test-01", "prompt": "Pick up the blue cup", "step": 0,
    }


def test_default_server_native_rgb_and_state_audit(caplog):
    request = observation()
    from long_horizon_vla.runtime.policy_client import REFERENCE_CAMERAS
    assert server.NATIVE_SIZES == REFERENCE_CAMERAS
    with running() as (client, port):
        meta = client.metadata
        assert validate_metadata(meta) == 0.05
        assert meta["model_state_schema"] == "joint22"
        assert meta["recommended_replan_steps"] == 5
        assert meta["accepts_native_image_size"] is True
        assert meta["image_keys"] == [
            "observation.rgbs.camera_front_head_left_rgb",
            "observation.rgbs.camera_left_wrist",
            "observation.rgbs.camera_right_wrist",
        ]
        http = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            http.request("GET", "/healthz")
            assert http.getresponse().read() == b"OK\n"
        finally:
            http.close()
        reply = client.infer(request)
        expected = np.zeros((5, 11), np.float32)
        expected[:, [3, 10]] = [0.15, 1.0]
        assert reply["actions"].dtype == np.float32
        np.testing.assert_array_equal(reply["actions"], expected)
        assert reply["state_audit"]["schema"] == "joint22"
        np.testing.assert_array_equal(reply["state_audit"]["values"], request["observation/state"])
        request["step"] = 5
        request["observation/state"][19] = 0.08
        expected[:, 10] = 0.0
        np.testing.assert_array_equal(client.infer(request)["actions"], expected)
    assert "connection handler failed" not in caplog.text


def test_adapter_loads_checkpoint_and_replans(tmp_path):
    weight = np.zeros((31, 33), np.float32)
    weight[3, 3::11] = 1
    weight[22, 10::11] = 1
    bias = np.zeros(33, np.float32)
    bias[0::11] = [0.01, 0.02, 0.03]
    checkpoint = tmp_path / "model.npz"
    np.savez(checkpoint, weight=weight, bias=bias)
    with running(horizon=3, replan_steps=2, image_size=(2, 4),
                 policy="examples.dummy_policy.model_adapter:load", checkpoint=checkpoint) as (client, _):
        checkpoint.unlink()  # The model is already loaded.
        request = observation((2, 4))
        images = request["observation/images"]
        with PolicySession(client, instruction="Pick", episode_id="01", replan_steps=2) as session:
            assert session.image_size == (2, 4)
            for i in range(3):
                images[server.IMAGE_KEYS[0]][..., 0] = 0 if i == 0 else 255
                action, reset = session.step(request["observation/state"], images)
                assert reset == (i % 2 == 0)
                np.testing.assert_allclose(action[[0, 3, 10]], [[0.01, 0.02, 0.01][i], 0.15, int(i == 2)])
            assert session.stats["inferences"] == 2


@pytest.mark.parametrize("invalid", ["nan", "camera", "dtype", "shape"])
def test_invalid_observation_returns_text_error(invalid):
    request = observation((2, 4))
    if invalid == "nan":
        request["observation/state"][0] = np.nan
    elif invalid == "camera":
        request["observation/images"].pop(server.IMAGE_KEYS[0])
    elif invalid == "dtype":
        request["observation/state"] = np.zeros(22, np.float64)
    else:
        request["observation/images"][server.IMAGE_KEYS[1]] = np.zeros((4, 2, 3), np.uint8)
    with running(image_size=(2, 4)) as (client, _):
        with pytest.raises(RuntimeError, match="Invalid observation"):
            client.infer(request)


@pytest.mark.parametrize("output", [np.zeros((11,)), np.full((5, 11), np.nan)])
def test_invalid_model_output_is_rejected(monkeypatch, output):
    monkeypatch.setattr(server, "hold", lambda *_: output)
    with running() as (client, _):
        with pytest.raises(RuntimeError, match="Inference failed"):
            client.infer(observation())


def test_reference_evaluator_first_state():
    pytest.importorskip("pyroki")
    from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import (
        _align_initial_source_state, _safe_hold_action, _update_state_audits, _validate_actions,
    )
    from long_horizon_vla.benchmark.policy_eval import check_metadata, resolve_control_dt

    request = observation()
    source = request["observation/state"].copy()
    source[0] = 0.1
    episode = SimpleNamespace(source_model_state=lambda schema: source if schema == "joint22" else None,
                              episode_name="test", evaluation_contract_format="test")
    with running() as (client, _):
        meta = client.metadata
        check_metadata(meta, 5)
        assert resolve_control_dt(meta) == 0.05
        state, audit = _align_initial_source_state(
            source, episode, meta, source_start_frame=0, zero_first_non_settle_base_velocity=True)
        assert state[0] == 0
        request["observation/state"] = state
        reply = client.infer(request)
        _update_state_audits(None, reply, audit)
        assert audit["status"] == "passed"
        actions = _validate_actions(reply["actions"], meta)
        np.testing.assert_array_equal(actions[0], _safe_hold_action(state, meta))


def test_policy_preflight_real_socket(capsys):
    import json
    from tools import momanip_benchmark as cli

    with running(horizon=1, replan_steps=1) as (_, port):
        cli.main(["check-policy", "--port", str(port), "--timeout", "5"])
    report = json.loads(capsys.readouterr().out)
    assert report["initial_audit"] == "passed"
    assert report["action_shape"] == [1, 11]
    assert report["replan_steps"] == 1


def test_handshake_failure_closes_each_connection(monkeypatch):
    import msgpack
    import websockets.sync.client

    closed = []

    @contextmanager
    def connect(*args, **kwargs):
        def recv(*, timeout):
            assert 0 < timeout <= 1
            if not closed:
                raise OSError("dropped before metadata")
            return msgpack.packb(["invalid metadata"])

        try:
            yield SimpleNamespace(recv=recv)
        finally:
            closed.append(True)

    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    with pytest.raises(TypeError, match="metadata must be a mapping"):
        WebsocketPolicyClient(retry_interval_s=0, connect_timeout_s=1)
    assert len(closed) == 2


def pi05_files(tmp_path):
    import json

    (tmp_path / "params").mkdir()
    stats = {
        "state_schema": "joint22",
        "states": {"q01": [-1.0] * 21 + [0.0], "q99": [3.0] * 21 + [0.0]},
        "action": {"q01": list(range(6)) + [0.0] + list(range(7, 12)),
                   "q99": list(range(2, 8)) + [1.0] + list(range(9, 14))},
    }
    path = tmp_path / "momanip_robocasa12_action_stats.json"
    path.write_text(json.dumps(stats))
    return path, stats


def test_pi05_round_trip(tmp_path, monkeypatch):
    from examples.dummy_policy import pi05_adapter

    pi05_files(tmp_path)
    calls = []
    loaded = []

    def infer(inputs):
        calls.append(inputs)
        normalized = np.zeros((50, 32), np.float32)
        normalized[0, 6] = -0.001
        normalized[1, 0] = 2
        normalized[:, 11:] = 99
        return {"actions": normalized}

    def load(root):
        loaded.append(root)
        return SimpleNamespace(infer=infer)

    monkeypatch.setattr(pi05_adapter, "_load_policy", load)
    request = observation()
    request["prompt"] = " Pick UP the Cup  "
    request["observation/state"][[0, 1, 2, 21]] = [-3, 1, 4, 2]
    for i, key in enumerate(server.IMAGE_KEYS):
        request["observation/images"][key] = np.full((*server.NATIVE_SIZES[key], 3), 10 + i, np.uint8)
    with running(horizon=50, replan_steps=25, checkpoint=str(tmp_path),
                 policy="examples.dummy_policy.pi05_adapter:load") as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["recommended_replan_steps"] == 25
        for step in [0, 25]:
            request["step"] = step
            reply = client.infer(request)
            np.testing.assert_array_equal(reply["state_audit"]["values"], request["observation/state"])
            actions = reply["actions"]
            assert actions.dtype == np.float32 and actions.shape == (50, 11)
            np.testing.assert_array_equal(actions[0], [8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 0])
            np.testing.assert_array_equal(actions[1], [8, 9, 10, 11, 3, 2, 3, 4, 5, 6, 1])
    assert loaded == [tmp_path] and len(calls) == 2
    assert calls[0]["prompt"] == "pick up the cup"
    np.testing.assert_array_equal(calls[0]["state"][[0, 1, 2, 21]], [-1, 0, 1, 0])
    for i, name in enumerate(["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]):
        assert calls[0]["image_mask"][name]
        np.testing.assert_array_equal(calls[0]["image"][name], request["observation/images"][server.IMAGE_KEYS[i]])


@pytest.mark.parametrize("error", ["schema", "width", "order", "nan", "horizon", "ambiguous"])
def test_pi05_validation_precedes_loading(tmp_path, error):
    import json
    from examples.dummy_policy import pi05_adapter

    path, stats = pi05_files(tmp_path)
    if error == "schema":
        stats["state_schema"] = "eef22"
    elif error == "width":
        stats["action"]["q01"].pop()
    elif error == "order":
        stats["action"]["q99"][0] = -3
    elif error == "nan":
        stats["states"]["q99"][0] = float("nan")
    elif error == "ambiguous":
        (tmp_path / "model.safetensors").touch()
    path.write_text(json.dumps(stats))
    with pytest.raises(ValueError):
        pi05_adapter.load(server.metadata(5 if error == "horizon" else 50), tmp_path)


@pytest.mark.parametrize("shape", [(5, 32), (50, 11), (50, 32)])
def test_pi05_rejects_wrong_or_nonfinite_output(tmp_path, monkeypatch, shape):
    from examples.dummy_policy import pi05_adapter

    pi05_files(tmp_path)
    output = np.zeros(shape, dtype=np.float32)
    if shape == (50, 32):
        output[0, 6] = np.nan
    model = SimpleNamespace(infer=lambda request: {"actions": output})
    monkeypatch.setattr(pi05_adapter, "_load_policy", lambda root: model)
    predict = pi05_adapter.load(server.metadata(50), tmp_path)
    with pytest.raises(ValueError, match="OpenPI actions"):
        predict(observation())


def test_pi05_eef22_server(tmp_path, monkeypatch):
    import json
    from examples.dummy_policy import g1_eef, pi05_adapter

    path, stats = pi05_files(tmp_path)
    (tmp_path / "params").rmdir()
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    stats.update(state_schema="eef22", state_names=g1_eef.STATE_NAMES, action_mode="measured_delta",
                 sample_hz=20, action_horizon=50, states={"q01": [-1.] * 22, "q99": [1.] * 22})
    path.write_text(json.dumps(stats))
    (tmp_path / "galbot_g1.urdf").write_bytes(b"wrong robot")
    with pytest.raises(ValueError, match="galbot_g1"):
        pi05_adapter.load(server.metadata(50), tmp_path)

    def convert(state):
        values = state.copy()
        values[4] = 1.1
        return values

    monkeypatch.setattr(g1_eef, "G1State", lambda _: convert)
    recorded = []

    def infer(inputs, *, noise):
        recorded.append((inputs["state"], noise))
        return {"actions": np.zeros((50, 32), np.float32)}

    hooks = []
    projection = SimpleNamespace(register_forward_hook=hooks.append)
    model = SimpleNamespace(infer=infer, _model=SimpleNamespace(action_out_proj=projection))
    monkeypatch.setattr(pi05_adapter, "_load_policy", lambda _: model)
    monkeypatch.setattr(pi05_adapter, "_noise",
                        lambda req: pi05_adapter.request_seed(req["episode_id"], req["step"]))
    request = observation()
    request.update(episode_id="example", step=5)
    with running(horizon=50, policy="examples.dummy_policy.pi05_adapter:load",
                 checkpoint=str(tmp_path)) as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["model_state_schema"] == "eef22"
        assert client.metadata["state_names"] == server.STATE_NAMES
        assert client.metadata["model_state_names"] == g1_eef.STATE_NAMES
        for step in [5, 10, 5]:
            request["step"] = step
            reply = client.infer(request)
            audit = reply["state_audit"]
            assert audit["schema"] == "eef22"
            np.testing.assert_array_equal(audit["values"], convert(request["observation/state"]))
            assert np.flatnonzero(audit["outside_q01_q99"]).tolist() == [4]
            assert reply["actions"].shape == (50, 11)
    assert hooks == [pi05_adapter._mask_velocity]
    velocity = np.ones((1, 50, 32))
    masked = hooks[0](None, None, SimpleNamespace(clone=velocity.copy))
    assert masked[..., :11].all() and not masked[..., 11:].any()
    assert velocity.all()
    assert recorded[0][0].shape == (32,)
    np.testing.assert_array_equal(recorded[0][0][22:], np.zeros(10))
    assert recorded[0][0][4] == 1.
    assert recorded[0][1] == recorded[2][1] == 15132158352037404891
    assert recorded[1][1] != recorded[0][1]


def test_pi05_g1_kinematics(tmp_path, monkeypatch):
    import hashlib
    from examples.dummy_policy import g1_eef

    # Synthetic two-link chains check rotation order, TCP offset and sign.
    xml = "<robot>"
    for side in ["left", "right"]:
        xml += f"""
        <joint type="revolute">
          <parent link="torso_base_link"/><child link="{side}_arm"/>
          <origin xyz="0 0 1"/><axis xyz="0 0 1"/>
        </joint>
        <joint type="fixed">
          <parent link="{side}_arm"/><child link="{side}_gripper_tcp_link"/>
          <origin xyz="1 0 0"/>
        </joint>"""
    file = tmp_path / "test.urdf"
    file.write_text(xml + "</robot>")
    monkeypatch.setattr(g1_eef, "URDF_SHA256", hashlib.sha256(file.read_bytes()).hexdigest())
    state = observation()["observation/state"]
    state[4] = np.pi / 2
    result = g1_eef.G1State(file)(state)
    np.testing.assert_allclose(result[4:7], [0, 1, 1], atol=1e-6)
    np.testing.assert_allclose(result[12:19], [1, 0, 1, 0, 0, 0, -1])
    assert result[7:11] @ g1_eef.REFERENCE["left"] > 0
    np.testing.assert_array_equal(result[[3, 11, 19]], state[[3, 11, 19]])


def groot16_files(folder):
    import json
    from examples.dummy_policy import g1_eef, groot16_adapter as adapter

    (folder / "model.safetensors").touch()
    (folder / "experiment_cfg").mkdir()
    cfg = dict(model_type="Gr00tN1d6", model_name=adapter.MODEL, action_horizon=50, max_state_dim=128,
               max_action_dim=128, apply_sincos_state_encoding=False, use_relative_action=False)
    (folder / "config.json").write_text(json.dumps(cfg))
    stats = dict(state_schema="eef22", state_names=g1_eef.STATE_NAMES, sample_hz=20,
                 action_mode="measured_delta", action_horizon=50,
                 states={"q01": [-1] * 22, "q99": [3] * 22},
                 action={"q01": list(range(6)) + [0] + list(range(7, 12)),
                         "q99": list(range(2, 8)) + [1] + list(range(9, 14))})
    path = folder / "experiment_cfg" / "pooled_stats.json"
    path.write_text(json.dumps(stats))
    return path, stats


def test_groot16_round_trip(tmp_path, monkeypatch):
    from examples.dummy_policy import g1_eef, groot16_adapter as adapter

    groot16_files(tmp_path)
    calls = []

    def convert(state):
        values = state.copy()
        values[4] = -2
        return values

    def infer(request, state, seed):
        calls.append((state, seed))
        result = np.zeros((50, 128), np.float32)
        result[:, 11:] = 42
        result[1, 6] = -0.001
        return result

    monkeypatch.setattr(g1_eef, "G1State", lambda _: convert)
    monkeypatch.setattr(adapter, "_load_model", lambda *args: infer)
    with running(horizon=50, policy="examples.dummy_policy.groot16_adapter:load",
                 checkpoint=str(tmp_path)) as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["policy_seed"] == 42
        assert client.metadata["model_state_names"] == g1_eef.STATE_NAMES
        request = dict(observation(), episode_id="sample")
        for step in (0, 40, 0):
            reply = client.infer(dict(request, step=step))
            np.testing.assert_array_equal(reply["actions"][0], [8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 1])
            assert reply["actions"][1, -1] == 0
            assert reply["state_audit"]["schema"] == "eef22"
            assert np.flatnonzero(reply["state_audit"]["outside_q01_q99"]).tolist() == [4]
    assert calls[0][0][4] == -1 and calls[0][0][0] == -0.5
    assert calls[0][1] == calls[2][1] == 576358413163416464
    assert calls[0][1] != calls[1][1]


def test_groot16_native_eagle_inputs():
    from examples.dummy_policy.groot16_adapter import _inputs

    request = observation()
    request["observation/images"] = {
        key: np.zeros((2, i + 4, 3), np.uint8) for i, key in reversed(list(enumerate(server.IMAGE_KEYS)))
    }
    features = _inputs(request, np.ones(22, np.float32), SimpleNamespace(apply_chat_template=lambda c, **kw: "chat"))
    assert features["state"].shape == (1, 128)
    assert np.array_equal(features["state"], features["state_mask"])
    assert features["state_mask"].sum() == 22 and features["state"][0, 22:].sum() == 0
    assert features["embodiment_id"] == 10
    content = features["vlm_content"]["conversation"][0]["content"]
    assert content[0]["text"] == "pick up the blue cup"
    assert [e["image"].size for e in content[1:]] == [(4, 2), (5, 2), (6, 2)]
    assert all(e["max_pixels"] == 114688 for e in content[1:])


@pytest.mark.parametrize("error", ["quantiles", "schema", "shards", "interval", "step", "nonfinite", "shape"])
def test_groot16_rejects_incompatible_inputs(tmp_path, monkeypatch, error):
    import json
    from examples.dummy_policy import g1_eef, groot16_adapter as adapter

    path, stats = groot16_files(tmp_path)
    meta = server.metadata(50, replan_steps=2 if error == "interval" else 5)
    if error == "schema":
        stats["state_schema"] = "joint22"
    if error == "quantiles":
        stats["states"]["q99"][0] = -1
    if error == "shards":
        (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"abc":"other.safetensors"}}')
    path.write_text(json.dumps(stats))
    monkeypatch.setattr(g1_eef, "G1State", lambda _: lambda x: x)
    output = np.zeros((50, 12 if error == "shape" else 128), np.float32)
    if error == "nonfinite":
        output[-1, -1] = np.nan
    monkeypatch.setattr(adapter, "_load_model", lambda *args: lambda *inputs: output)
    if error in ("step", "nonfinite", "shape"):
        predict = adapter.load(meta, tmp_path)
        with pytest.raises(ValueError):
            predict(dict(observation(), step=3 if error == "step" else 0))
    else:
        with pytest.raises(ValueError):
            adapter.load(meta, tmp_path)


def navfom_files(root):
    import json
    from examples.dummy_policy import g1_eef

    for folder in ("policy", "siglip", "dinov2"):
        path = root / folder
        path.mkdir()
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").touch()
    (root / "policy/config.json").write_text(json.dumps(
        dict(action_model="mlp", momanip_adapter=True, action_dim=11, streaming_num=50)))
    stats = dict(state_schema="eef22", state_names=g1_eef.STATE_NAMES, sample_hz=20,
                 action_mode="measured_delta", action_horizon=50,
                 states={"q01": [-1] * 22, "q99": [1] * 22},
                 action={"q01": list(range(6)) + [0] + list(range(7, 12)),
                         "q99": list(range(2, 8)) + [1] + list(range(9, 14))})
    (root / "momanip_robocasa12_action_stats.json").write_text(json.dumps(stats))


def test_navfom_single_frame(tmp_path, monkeypatch):
    from examples.dummy_policy import g1_eef, navfom_adapter as adapter

    navfom_files(tmp_path)
    request = observation()
    request["observation/state"][0] = -1.2

    def infer(req, scaled):
        assert scaled[0] == -1
        np.testing.assert_allclose(scaled[3], 0.15, atol=1e-6)
        result = np.zeros((1, 50, 11), np.float32)
        result[0, 1, 6] = -0.001
        result[0, 1, 0] = 2
        return result

    monkeypatch.setattr(g1_eef, "G1State", lambda _: lambda x: x)
    monkeypatch.setattr(adapter, "_load_model", lambda _: infer)
    with running(horizon=50, policy="examples.dummy_policy.navfom_adapter:load",
                 checkpoint=str(tmp_path)) as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["model_family"] == "navfom"
        assert len(client.metadata["checkpoint_sha256"]) == 6
        reply = client.infer(request)
        np.testing.assert_array_equal(reply["actions"][0], [8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 1])
        assert reply["actions"][1, -1] == 0 and reply["actions"][1, 4] == 3
        assert reply["state_audit"]["schema"] == "eef22"
        assert np.flatnonzero(reply["state_audit"]["outside_q01_q99"]).tolist() == [0]


@pytest.mark.parametrize("case", ["weights", "index", "empty", "nonfinite", "shape", "base", "interval"])
def test_navfom_rejects_incompatible_model(tmp_path, monkeypatch, case):
    from examples.dummy_policy import g1_eef, navfom_adapter as adapter

    navfom_files(tmp_path)
    monkeypatch.setattr(g1_eef, "G1State", lambda _: lambda x: x)
    if case == "weights":
        (tmp_path / "siglip/model.safetensors").unlink()
    if case == "base":
        (tmp_path / "policy/config.json").write_text('{"action_model": "mlp"}')
    if case == "index":
        (tmp_path / "policy/model.safetensors.index.json").write_text('{"weight_map":{"x":"missing"}}')
    if case in ("shape", "nonfinite"):
        result = np.zeros((1, 50, 12 if case == "shape" else 11), np.float32)
        if case == "nonfinite":
            result[0, -1, -1] = np.nan
        monkeypatch.setattr(adapter, "_load_model", lambda _: lambda *_: result)
        predict = adapter.load(server.metadata(50), tmp_path)
        with pytest.raises(ValueError):
            predict(observation())
    else:
        monkeypatch.delenv("NAVFOM_MODEL_CLASS", raising=False)
        with pytest.raises(ValueError):
            adapter.load(server.metadata(5 if case == "interval" else 50), tmp_path)


def test_navfom_towers_preserve_camera_order_and_use_per_tower_padding():
    from examples.dummy_policy.navfom_adapter import _tower_images

    request = observation()
    request["observation/images"] = {
        key: np.full((2, 4, 3), i + 1, np.uint8) for i, key in reversed(list(enumerate(server.IMAGE_KEYS)))
    }
    first = _tower_images(request, SimpleNamespace(crop_size={"height": 4}, image_mean=[0, 1, 0.5]))
    second = _tower_images(request, SimpleNamespace(size={"height": 8}, image_mean=[0, 0, 1]))
    assert [im.size for im in second] == [(8, 8)] * 3
    for i, im in enumerate(first):
        assert im.size == (4, 4) and im.getpixel((0, 0)) == (0, 255, 127)
        assert im.getpixel((1, 1)) == (i + 1,) * 3
        assert second[i].getpixel((0, 0))[2] > 240


def test_navfom_text_budget_and_trajectory_token():
    from examples.dummy_policy.navfom_adapter import _tokens

    class Tokenizer:
        unk_token_id = 1
        index = 7
        length = 2875

        def convert_tokens_to_ids(self, token):
            assert token == "<Traj>"
            return self.index

        def __call__(self, text, *, add_special_tokens, truncation):
            assert text == ["pick up"] and add_special_tokens and not truncation
            return {"input_ids": [[3] * self.length]}

        def pad(self, mapping, **kw):
            return mapping

    tokenizer = Tokenizer()
    assert _tokens(tokenizer, " Pick UP ")["input_ids"][0][-1] == 7
    tokenizer.length += 1
    with pytest.raises(ValueError, match="context"):
        _tokens(tokenizer, "pick up")
    tokenizer.index = 1
    with pytest.raises(ValueError, match="Traj"):
        _tokens(tokenizer, "pick up")


def openwam_files(root):
    import hashlib
    import json

    from examples.dummy_policy import g1_eef

    ckpt = root / "checkpoint"
    (ckpt / "tokenizer").mkdir(parents=True)
    for path in ("checkpoint_step_9.safetensors", "config.yaml", "normalization_stats.npy", "tokenizer/model"):
        (ckpt / path).write_bytes(b"test")
    digest = hashlib.sha256(b"test").hexdigest()
    (ckpt / "momanip_bindings.json").write_text(json.dumps({"normalization_sha256": digest}))
    (root / "deploy.yaml").write_text("test")
    stats = dict(state_schema="eef22", state_names=g1_eef.STATE_NAMES, sample_hz=20, action_mode="measured_delta",
                 states={"q01": [-1] * 22, "q99": [1] * 22})
    (root / "reference_action_stats.json").write_text(json.dumps(stats))


def openwam_runtime():
    return SimpleNamespace(
        cfg=SimpleNamespace(
            inference=SimpleNamespace(denoise_steps=10, denoise_mode="sync", inference_mode="sync", inference_horizon=5),
            optimization=SimpleNamespace(compile=SimpleNamespace(enabled=True), dit_cache=SimpleNamespace(enabled=True),
                                         decode_video=False)),
        engine=SimpleNamespace(architecture=SimpleNamespace(binary_command_dims=[])),
    )


def test_openwam_physical_units_and_sync(tmp_path, monkeypatch):
    from examples.dummy_policy import g1_eef, openwam_adapter as adapter

    openwam_files(tmp_path)
    runtime = openwam_runtime()
    calls = []

    def generate(conditions):
        assert conditions["seed"] == 42
        calls.append(conditions["obs"])
        raw = np.tile(np.arange(11, dtype=np.float32), (32, 1))
        raw[:, 6] = 0.5
        raw[1, 6] = 0.499
        return {"actions": raw}

    runtime.engine.generate = generate
    runtime._obs_preprocessor = SimpleNamespace(preprocess=lambda obs: {"obs": obs})
    runtime._policy = SimpleNamespace(_build_conditions=lambda inputs: inputs)
    monkeypatch.setattr(adapter, "_load_model", lambda root, name: runtime)
    monkeypatch.setattr(g1_eef, "G1State", lambda path: lambda x: x + np.float32(0.25))
    req = observation()
    req["observation/state"][0] = 2
    req["prompt"] = " PICK up the mug.  "
    req["observation/images"] = {
        key: np.full((*server.NATIVE_SIZES[key], 3), i + 1, np.uint8)
        for i, key in reversed(list(enumerate(server.IMAGE_KEYS)))
    }
    with running(horizon=32, policy="examples.dummy_policy.openwam_adapter:load",
                 checkpoint=str(tmp_path)) as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["model_family"] == "openwam"
        assert len(client.metadata["checkpoint_sha256"]) == 5
        assert len(calls) == 2
        reply = client.infer(req)
        assert len(calls) == 3
        obs = calls[-1]
        assert obs["state"][0] == 2.25 and obs["prompt"] == "pick up the mug."
        views = ("head_camera", "left_wrist_camera", "right_wrist_camera")
        for view, key in zip(views, server.IMAGE_KEYS, strict=True):
            np.testing.assert_array_equal(np.asarray(obs["images"][view]), req["observation/images"][key])
        assert reply["state_audit"]["values"] == obs["state"]
        assert np.flatnonzero(reply["state_audit"]["outside_q01_q99"]).tolist() == [0]
        assert reply["actions"].shape == (32, 11)
        np.testing.assert_array_equal(reply["actions"][0], [7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 1])
        assert reply["actions"][1, 10] == 0


@pytest.mark.parametrize("case", ["ambiguous", "stats", "norm", "horizon", "interval", "resize",
                                   "binary", "denoise", "cache", "video"])
def test_openwam_incompatible_setup(tmp_path, monkeypatch, case):
    import json

    from examples.dummy_policy import g1_eef, openwam_adapter as adapter

    openwam_files(tmp_path)
    runtime = openwam_runtime()
    monkeypatch.setattr(adapter, "_load_model", lambda root, name: runtime)
    monkeypatch.setattr(g1_eef, "G1State", lambda path: lambda x: x)
    if case == "ambiguous":
        (tmp_path / "checkpoint/checkpoint_step_8.safetensors").touch()
    elif case == "stats":
        path = tmp_path / "reference_action_stats.json"
        stats = json.loads(path.read_bytes())
        stats["states"]["q99"][3] = -1
        path.write_text(json.dumps(stats))
    elif case == "norm":
        (tmp_path / "checkpoint/normalization_stats.npy").write_bytes(b"wrong")
    elif case == "binary":
        runtime.engine.architecture.binary_command_dims = [6]
    elif case == "denoise":
        runtime.cfg.inference.denoise_steps = 8
    elif case == "cache":
        runtime.cfg.optimization.dit_cache.enabled = False
    elif case == "video":
        runtime.cfg.optimization.decode_video = True
    meta = server.metadata(50 if case == "horizon" else 32, 2 if case == "interval" else 5,
                           (16, 32) if case == "resize" else None)
    with pytest.raises(ValueError):
        adapter.load(meta, tmp_path)


@pytest.mark.parametrize("raw", [np.zeros((1, 32, 11)), np.full((32, 11), np.nan),
                                 np.zeros((32, 11), np.int32)])
def test_openwam_invalid_actions(raw):
    from examples.dummy_policy.openwam_adapter import _wire

    with pytest.raises(ValueError):
        _wire(raw)


def memoryvla_files(root):
    import json

    from examples.dummy_policy import g1_eef

    (root / "checkpoints").mkdir()
    path = root / "checkpoints/model.pt"
    path.write_bytes(b"weights")
    config = dict(action_dim=11, state_dim=22, future_action_window_size=49, use_ema=False, mem_length=16,
                  retrieval_layers=2, fusion_type="gate", consolidate_type="tome", use_timestep_pe=True)
    stats = dict(state_schema="eef22", state_names=g1_eef.STATE_NAMES, sample_hz=20, action_mode="measured_delta",
                 action_horizon=50, states={"q01": [-1] * 22, "q99": [1] * 22})
    (root / "config.json").write_text(json.dumps(config))
    (root / "dataset_statistics.json").write_text("{}")
    (root / "momanip_statistics.json").write_text(json.dumps(stats))
    return path


def test_memoryvla_session(tmp_path, monkeypatch):
    from examples.dummy_policy import g1_eef, memoryvla_adapter as adapter

    path = memoryvla_files(tmp_path)
    log, seeds, bank = [], [], []

    def predict(**params):
        assert params["ddim_steps"] == 10 and params["cfg_scale"] == 1.5
        assert [im.getpixel((0, 0))[0] for im in params["images"]] == [1, 2, 3]
        log.append((params["environment_id"], params["frame_index"], params["reset"]))
        bank.append(params["state"][0])
        result = np.zeros((50, 11), np.float32)
        result[:, 0] = sum(bank)
        return {"actions": result}

    def reset(episode):
        log.append(("end", episode))
        bank.clear()

    runtime = SimpleNamespace(predict=predict, reset=reset)
    monkeypatch.setattr(adapter, "_load_model", lambda path: (runtime, seeds.append))
    monkeypatch.setattr(g1_eef, "G1State", lambda path: lambda x: x + np.float32(0.25))
    request = observation()
    request["observation/state"][0] = 1.
    for i, key in enumerate(server.IMAGE_KEYS):
        request["observation/images"][key][:] = i + 1
    with running(horizon=50, policy="examples.dummy_policy.memoryvla_adapter:load",
                 checkpoint=str(path)) as (client, _):
        assert validate_metadata(client.metadata) == 0.05
        assert client.metadata["model_family"] == "memoryvla" and client.metadata["policy_memory"] != "none"
        first = client.infer(request)
        assert first["actions"][0, 0] == 1.25
        assert np.flatnonzero(first["state_audit"]["outside_q01_q99"]).tolist() == [0]
        assert client.infer(dict(request, step=5))["actions"][0, 0] == 2.5
        np.testing.assert_array_equal(first["actions"], client.infer(request)["actions"])
        assert client.infer(dict(request, episode_id="different"))["actions"][0, 0] == 1.25
    assert log == [("test-01", 0, True), ("test-01", 5, False), ("end", "test-01"), ("test-01", 0, True),
                   ("end", "test-01"), ("different", 0, True), ("end", "different")]
    assert seeds[:2] == [1803924474824334384] * 2 and seeds[2] != seeds[0]
    assert not bank


@pytest.mark.parametrize("case", ["missing", "duplicate", "skip", "changed", "prompt", "stream",
                                   "shape", "gripper", "numeric"])
def test_memoryvla_rejects_bad_sequence_or_actions(case):
    from examples.dummy_policy.memoryvla_adapter import _Session

    actions = np.zeros((50, 11), np.float32)
    policy = SimpleNamespace(predict=lambda **opts: {"actions": actions}, reset=lambda episode: None)
    session = _Session(policy, lambda seed: None, lambda x: x, (-1., 1.))
    request = observation()
    if case != "missing":
        session(request)
    next_request = dict(request, step=5)
    if case == "duplicate":
        session(next_request)
    elif case == "skip":
        next_request["step"] = 10
    elif case == "changed":
        next_request["episode_id"] = "other"
    elif case == "prompt":
        next_request["prompt"] = "new instruction"
    elif case == "stream":
        next_request["history_update_only"] = True
    elif case == "shape":
        actions = actions[:5]
    elif case == "gripper":
        actions[0, 10] = 0.9
    elif case == "numeric":
        actions[0, 0] = np.nan
    with pytest.raises(ValueError):
        session(next_request)


def test_memoryvla_connection_ownership(tmp_path, monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.sync.client import connect

    from examples.dummy_policy import g1_eef, memoryvla_adapter as adapter

    path = memoryvla_files(tmp_path)
    log = []
    runtime = SimpleNamespace(predict=lambda **kwargs: {"actions": np.zeros((50, 11))}, reset=log.append)
    monkeypatch.setattr(adapter, "_load_model", lambda path: (runtime, lambda seed: None))
    monkeypatch.setattr(g1_eef, "G1State", lambda path: lambda x: x)
    with running(horizon=50, policy="examples.dummy_policy.memoryvla_adapter:load",
                 checkpoint=str(path)) as (first, port):
        first.infer(observation())
        with connect(f"ws://127.0.0.1:{port}") as second, pytest.raises(ConnectionClosedError) as exc:
            second.recv(timeout=3)
        assert exc.value.rcvd.code == 1013 and not log
        first.infer(dict(observation(), step=5))
        first.close()
        with WebsocketPolicyClient(port=port, connect_timeout_s=3) as third:
            assert log == ["test-01"]
            third.infer(dict(observation(), episode_id="new"))
    assert log == ["test-01", "new"]


@pytest.mark.parametrize("case", ["configuration", "quantiles", "horizon", "resize", "interval"])
def test_memoryvla_rejects_incompatible_inputs(tmp_path, monkeypatch, case):
    import json

    from examples.dummy_policy import memoryvla_adapter as adapter

    path = memoryvla_files(tmp_path)
    if case == "configuration":
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_bytes()), use_ema=True)))
    elif case == "quantiles":
        stats = tmp_path / "momanip_statistics.json"
        obj = json.loads(stats.read_bytes())
        obj["states"]["q01"] = [0] * 21
        stats.write_text(json.dumps(obj))
    meta = server.metadata(32 if case == "horizon" else 50, 1 if case == "interval" else 5,
                           (224, 224) if case == "resize" else None)
    with pytest.raises(ValueError):
        adapter.load(meta, path)


@pytest.mark.parametrize("moving,speed,switch", [(0, 0., 0), (50, 0.045, 0), (1, 0.2, 5),
                                                  (5, 0.2, 5), (6, 0.2, None), (50, 0.2, None)])
def test_two_stage_stream(tmp_path, monkeypatch, moving, speed, switch):
    from examples.dummy_policy import g1_eef, navpi05_adapter as adapter

    seen, placement, requests = [], [], []
    velocity = np.zeros((50, 3), np.float32)
    velocity[:moving, 0] = speed
    nav = SimpleNamespace(
        config=SimpleNamespace(frame_budget=465), codec=SimpleNamespace(sha256="1" * 64),
        device="cuda:0", model=object(),
        observe=lambda episode, step, images, reset=False: seen.append((step, len(images), reset)),
        infer_current=lambda prompt, eef22: dict(action_schema="navfom_base_velocity_v1",
                                                base_velocity=velocity, base_delta=velocity * 0.05),
    )
    meta = server.metadata(50)
    meta.update(model_state_schema="eef22", state_stats_schema="eef22", model_state_names=g1_eef.STATE_NAMES,
                state_audit_enabled=True, inactive_left_gripper_width=0., state_q01=[-1.] * 22, state_q99=[1.] * 22,
                state_audit_abs_tolerance=1e-4, runtime_urdf_sha256=g1_eef.URDF_SHA256)

    def call(op, data=None):
        if op != "infer":
            placement.append(op)
            return True
        assert not any(k.startswith("history") for k in data)
        requests.append(data["step"])
        return {"actions": np.ones((50, 11), np.float32), "state_audit": {
            "schema": "eef22", "values": data["observation/state"].tolist(), "outside_q01_q99": [False] * 22}}

    monkeypatch.setenv("NAVPI05_HISTORY_CLASS", "examples.dummy_policy.navpi05_adapter:history")
    monkeypatch.setenv("PI05_PYTHON", "python")
    monkeypatch.setattr(adapter, "history", lambda *a, **kw: nav, raising=False)
    monkeypatch.setattr(adapter, "Manipulator", lambda *a: SimpleNamespace(meta=meta, call=call))
    monkeypatch.setattr(adapter, "_move", lambda model, device: placement.append(device))
    monkeypatch.setattr(g1_eef, "G1State", lambda path: lambda x: x)
    with running(horizon=50, policy="examples.dummy_policy.navpi05_adapter:load",
                 checkpoint=str(tmp_path)) as (client, _):
        assert client.metadata["max_history_head_images"] == 465
        from long_horizon_vla.benchmark.policy_eval import check_metadata
        check_metadata(client.metadata, 5)
        for _ in range(2):
            with PolicySession(client, instruction="Pick", episode_id="test-01", replan_steps=5) as session:
                for step in range(11):
                    obs = observation()
                    state = obs["observation/state"]
                    state[19] = 0.004
                    action, reset = session.step(state, obs["observation/images"])
                    assert reset == (step % 5 == 0)
                    if switch is not None and step >= switch:
                        np.testing.assert_array_equal(action, np.ones(11))
                    else:
                        np.testing.assert_allclose(action, [velocity[step % 5, 0] * 0.05, 0, 0, 0.15,
                                                            0, 0, 0, 0, 0, 0, 1])
            assert session.stats["history_cleanup"] == "ended"
            assert session.stats["history_updates"] == 8
    length = 11 if switch is None else max(1, switch)
    assert seen == [(i, 1 if i % 5 else 3, i == 0) for i in range(length)] * 2
    assert requests == ([] if switch is None else list(range(switch, 11, 5)) * 2)
    assert placement == ([] if switch is None else ["cpu", "activate", "park", "cuda:0", "cpu", "activate"])


@pytest.mark.parametrize("case", ["unknown", "gap", "duplicate", "reset", "wrong-end"])
def test_two_stage_stream_errors(case):
    from examples.dummy_policy import navpi05_adapter as adapter

    obj = adapter.TwoStage(SimpleNamespace(observe=lambda *a: None), None, None,
                           dict(state_q01=[], state_q99=[], state_audit_abs_tolerance=0))
    obj.session = ("id", "one")
    obj.next_step = 3
    message = dict(episode_id="id", history_session_id="one", step=3, history_update_only=True)
    message["observation/images"] = {}
    message.update({"unknown": {"episode_id": "new"}, "gap": {"step": 4}, "duplicate": {"step": 2},
                    "reset": {"history_reset": True}, "wrong-end": {"history_end": True,
                                                                      "history_session_id": "two"}}[case])
    with pytest.raises(ValueError):
        obj(message)


@pytest.mark.parametrize("case", ["conflict", "extra-view", "empty", "invalid-flag", "negative"])
def test_history_frame_validation(case):
    import msgpack

    meta = server.metadata(50)
    meta.update(history_sampling_owner="policy_server", history_head_image_key=server.IMAGE_KEYS[0])
    message = dict(episode_id="id", history_session_id="one", step=3, history_update_only=True)
    message["observation/images"] = observation()["observation/images"]
    if case != "extra-view":
        message["observation/images"] = {server.IMAGE_KEYS[0]: message["observation/images"][server.IMAGE_KEYS[0]]}
    message.update({"conflict": {"history_end": True}, "extra-view": {}, "empty": {"history_session_id": ""},
                    "invalid-flag": {"history_end": 1}, "negative": {"step": -1}}[case])
    with pytest.raises(ValueError):
        server.decode_request(msgpack.packb(message, use_bin_type=True, default=server._encode_array), meta)


def test_two_stage_velocities():
    from examples.dummy_policy.navpi05_adapter import stop_index

    velocity = np.zeros((50, 3))
    for i, row in enumerate([(0.03, 0., 0.), (0., 0., -0.05), (0.028, -0.028, 0.)]):
        velocity[i * 7] = row
        assert stop_index(velocity, 0.03, 0.05) == i * 7 + 1
    for bad in (velocity[:4], np.full_like(velocity, np.nan)):
        with pytest.raises(ValueError):
            stop_index(bad, 0.03, 0.05)


def test_manipulator_process(tmp_path, monkeypatch):
    import sys
    from examples.dummy_policy import navpi05_adapter as adapter

    # Exercise the actual inherited connection and wire arrays in a clean child.
    script = tmp_path / "worker"
    script.write_text(f"""#!{sys.executable}
import sys
sys.path.insert(0, '.')
from examples.dummy_policy import navpi05_adapter as adapter, pi05_adapter
from types import SimpleNamespace
import numpy as np

log = []
adapter._move = lambda model, device: log.append(device)
def load(metadata, root, on_loaded):
    assert root.name == 'checkpoint'
    metadata['model_state_schema'] = 'eef22'
    on_loaded(SimpleNamespace(_pytorch_device='cuda:0', _model=None))
    def predict(request):
        assert log == ['cpu', 'cuda:0']
        assert request['observation/images'][adapter.server.IMAGE_KEYS[0]].shape == (480, 640, 3)
        return dict(actions=np.full((50,11),request['observation/state'][3],np.float32))
    return predict
pi05_adapter.load = load
with adapter.Connection(int(sys.argv[3])) as channel:
    adapter._run_manipulation(channel, adapter.Path(sys.argv[4]))
assert log == ['cpu', 'cuda:0', 'cpu']
""")
    script.chmod(0o700)
    monkeypatch.setenv("PYTHONPATH", "unrelated-navigation-runtime")
    child = adapter.Manipulator(str(script), tmp_path / "checkpoint")
    try:
        assert child.meta["model_state_schema"] == "eef22"
        assert child.call("activate") is True
        req = observation()
        req["observation/images"][server.IMAGE_KEYS[0]] = np.zeros((480, 640, 3), np.uint8)
        result = child.call("infer", req)
        np.testing.assert_array_equal(result["actions"], np.full((50, 11), 0.15, np.float32))
        assert child.call("park") is True
    finally:
        child.close()
    assert child.worker.returncode == 0


def test_four_camera_handshake_requires_diagnostic_mode(monkeypatch):
    from tools import momanip_benchmark as cli
    monkeypatch.setattr(server, "IMAGE_KEYS", [*server.IMAGE_KEYS, "observation.rgbs.camera_front_head_right_rgb"])
    with running() as (_, port):
        command = ["check-policy", "--port", str(port), "--timeout", "5"]
        with pytest.raises(SystemExit, match="wrist RGB"):
            cli.main(command)
        cli.main([*command, "--allow-custom-cameras"])


@pytest.mark.parametrize("bad", ["extra", "small", "prompt", "episode_id"])
def test_native_server_rejects_malformed_requests(bad):
    request = observation()
    if bad == "extra":
        request["observation/images"]["extra"] = np.zeros((480, 640, 3), np.uint8)
    elif bad == "small":
        request["observation/images"][server.IMAGE_KEYS[1]] = np.zeros((1, 1, 3), np.uint8)
    else:
        request[bad] = "  "
    with running() as (client, _):
        with pytest.raises(RuntimeError, match="Invalid observation"):
            client.infer(request)


@pytest.mark.parametrize("case", ["correct", "short", "long", "schema", "torso", "nan", "eef22"])
def test_first_audit_without_frozen_model_state(case):
    pytest.importorskip("pyroki")
    from long_horizon_vla.app.eval.momanip_pick_v0_eval_app import (
        _align_initial_source_state, _update_state_audits,
    )

    episode = SimpleNamespace(source_model_state=lambda schema: None,
                              source_base_velocity=lambda index: np.zeros(3))
    state = np.zeros(22, dtype=np.float32)
    state[3] = 0.15
    meta = server.metadata()
    if case == "eef22":
        meta["model_state_schema"] = "eef22"
    aligned, audit = _align_initial_source_state(
        state, episode, meta, source_start_frame=0, zero_first_non_settle_base_velocity=True)
    values = aligned.copy()
    if case == "short":
        values = values[:3]
    if case == "long":
        values = np.append(values, 0.)
    if case in ("torso", "eef22", "nan"):
        values[3] = np.nan if case == "nan" else 0.27
    schema = "other" if case == "schema" else meta["model_state_schema"]
    reply = {"state_audit": {"schema": schema, "values": values}}
    if case in ("correct", "eef22"):
        _update_state_audits(None, reply, audit)
        assert audit["status"] == "passed"
        assert audit["audit_scope"] == ("base_velocity" if case == "eef22" else "joint22_observation")
    else:
        with pytest.raises((RuntimeError, ValueError)):
            _update_state_audits(None, reply, audit)
