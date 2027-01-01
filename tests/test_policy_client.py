"""Exercise synchronous OpenPI requests with a local in-memory client."""

import numpy as np
import pytest

from long_horizon_vla.runtime.policy_client import (
    ACTION_NAMES,
    OPENPI_STATE_NAMES,
    PolicyError,
    PolicySession,
    validate_metadata,
)


def metadata(history=False, **overrides):
    result = dict(
        protocol_version=1, action_schema="momanip_delta_eef_v1",
        observation_schema="momanip_openpi_state22_v1", state_dim=22,
        output_action_dim=11, action_names=list(ACTION_NAMES),
        state_names=list(OPENPI_STATE_NAMES), gripper_state_mode="width",
        control_dt=0.05, sample_hz=20, action_horizon=7, image_keys=[],
    )
    if history:
        result.update(
            image_keys=["wrist", "head"], image_size=[2, 3], max_history_head_images=4,
            history_head_image_key="head", history_sampling_owner="policy_server",
            history_stream_protocol_version=1, history_stream_requires_end=True,
        )
    result.update(overrides)
    return result


class Client:
    def __init__(self, **kwargs):
        self.metadata = metadata(**kwargs)
        self.calls = []
        self.actions = np.arange(77).reshape(7, 11)
        self.update_ok = self.end_ok = True
        self.audit = None

    def infer(self, request):
        self.calls.append(request)
        if request.get("history_end"):
            return {"history_ended": self.end_ok}
        if request.get("history_update_only"):
            return {"history_updated": self.update_ok}
        return {"actions": self.actions, "state_audit": self.audit}


def episode(client, **kwargs):
    return PolicySession(client, episode_id="ep", instruction="Pick the cup", **kwargs)


STATE = np.zeros(22)
RGB = {"head": np.zeros((2, 3, 3), dtype=np.uint8), "wrist": np.ones((2, 3, 3), dtype=np.uint8)}


def test_state_only_policy_discards_unused_horizon():
    client = Client()
    with episode(client) as session:
        assert session.control_dt == 0.05 and session.image_size is None
        for step in range(11):
            action, replanned = session.step(STATE)
            assert replanned == (step % 5 == 0)
            assert action.dtype == np.float32
            np.testing.assert_array_equal(action, client.actions[step % 5])
    assert [call["step"] for call in client.calls] == [0, 5, 10]
    assert all(call["observation/images"] == {} for call in client.calls)
    assert session.stats["history_updates"] == 0


def test_infer_only_client_accepts_explicit_metadata():
    client = Client()
    del client.metadata
    with pytest.raises(PolicyError, match="metadata"):
        episode(client)
    with episode(client, metadata=metadata()) as session:
        action, replanned = session.step(STATE)
        assert replanned
        np.testing.assert_array_equal(action, client.actions[0])


def test_history_only_sends_head_between_replans_and_ends_once():
    client = Client(history=True)
    with episode(client) as session:
        assert session.image_keys == ("wrist", "head")
        assert session.image_size == (2, 3)
        for _ in range(8):
            session.step(STATE, RGB)
        session.finish_history()
    session.close()
    assert len(client.calls) == 9
    assert session.stats["history_cleanup"] == "ended"
    assert session.stats["history_updates"] == 6
    assert session.stats["inferences"] == 2
    sid = client.calls[0]["history_session_id"]
    for step, call in enumerate(client.calls[:-1]):
        assert call["history_session_id"] == sid
        assert call["step"] == step and call["episode_id"] == "ep"
        if step in (0, 5):
            assert call["history_reset"] == (step == 0)
            assert call["prompt"] == "Pick the cup"
            assert call["observation/state"].dtype == np.float32
            assert set(call["observation/images"]) == {"head", "wrist"}
        else:
            assert call["history_update_only"] is True
            assert list(call["observation/images"]) == ["head"]
            assert "observation/state" not in call and "prompt" not in call
    assert client.calls[-1] == {"episode_id": "ep", "history_session_id": sid, "history_end": True}
    with pytest.raises(PolicyError, match="ended"):
        session.step(STATE, RGB)
    with episode(client) as fresh:
        fresh.step(STATE, RGB)
    assert client.calls[-1]["history_session_id"] != sid


@pytest.mark.parametrize("override", [
    {"protocol_version": True}, {"action_horizon": 4}, {"model_action_horizon": 8},
    {"state_names": list(reversed(OPENPI_STATE_NAMES))}, {"action_names": []},
    {"observation_schema": "bad"}, {"gripper_state_mode": "binary"},
    {"control_dt": 0.0502, "sample_hz": 1 / 0.0502}, {"control_dt": float("nan")},
    {"sample_hz": 40}, {"action_prefix_horizon": 1}, {"action_history_horizon": 1},
    {"image_size": [3, 0]}, {"accepts_native_image_size": "False"},
    {"image_keys": []}, {"history_stream_requires_end": False},
    {"history_sampling_owner": "none"}, {"history_head_image_key": "missing"},
    {"history_stream_protocol_version": 2}, {"max_history_head_images": -1},
])
def test_incompatible_metadata_rejected_before_first_call(override):
    with pytest.raises(PolicyError):
        validate_metadata(metadata(history=True, **override))


@pytest.mark.parametrize("actions", [None, np.zeros((5, 11)), np.zeros((7, 12)),
                                     np.full((7, 11), "1"), np.full((7, 11), 1e200)])
def test_bad_actions_still_release_history(actions):
    client = Client(history=True)
    client.actions = actions
    with pytest.raises(PolicyError, match="actions"):
        with episode(client) as session:
            session.step(STATE, RGB)
    assert len(client.calls) == 2 and client.calls[-1]["history_end"]


def test_nonfinite_unused_action_rejected_and_original_error_preserved():
    client = Client(history=True)
    client.actions = np.zeros((7, 11))
    client.actions[-1, 0] = np.nan
    client.end_ok = False
    with pytest.raises(PolicyError, match="Non-finite actions"):
        with episode(client) as session:
            session.step(STATE, RGB)
    assert session.stats["history_cleanup"].startswith("error")


def test_invalid_input_never_opens_history():
    client = Client(history=True)
    with episode(client) as session:
        for state in [np.zeros(21), np.full(22, np.inf)]:
            with pytest.raises(PolicyError, match="state"):
                session.step(state, RGB)
        for bad in [None, {"head": RGB["head"]}, dict(RGB, head=np.zeros((2, 3, 3))),
                    dict(RGB, head=np.zeros((3, 2, 3), dtype=np.uint8))]:
            with pytest.raises(PolicyError, match="RGB"):
                session.step(STATE, bad)
    assert client.calls == []


def test_history_acknowledgements_required():
    client = Client(history=True)
    client.update_ok = False
    with pytest.raises(PolicyError, match="update rejected"):
        with episode(client) as session:
            session.step(STATE, RGB)
            session.step(STATE, RGB)
    assert client.calls[-1]["history_end"]
    client.end_ok = False
    with pytest.raises(PolicyError, match="end rejected"):
        with episode(client) as session:
            session.step(STATE, RGB)
    assert session.stats["history_cleanup"] == "end_unconfirmed"


def test_no_request_queued_behind_transport_error():
    class Broken(Client):
        def infer(self, request):
            self.calls.append(request)
            raise TimeoutError("socket timeout")

    client = Broken(history=True)
    with pytest.raises(PolicyError, match="timeout"):
        with episode(client, inference_timeout_s=1) as session:
            session.step(STATE, RGB)
    assert len(client.calls) == 1
    assert session.stats["history_cleanup"] == "unconfirmed_transport_error"


def test_audited_model_with_native_rgb():
    client = Client(
        image_keys=["head"], accepts_native_image_size=True, supports_inference_time_rtc=True,
        state_audit_enabled=True, state_audit_abs_tolerance=1e-4, model_state_schema="eef22",
        model_state_names=list(OPENPI_STATE_NAMES), state_stats_schema="eef22",
        state_q01=[-1.] * 22, state_q99=[1.] * 22,
        runtime_urdf_sha256="a" * 64, inactive_left_gripper_width=0.,
    )
    values = np.zeros(22)
    values[3] = 2.0
    client.audit = {"schema": "eef22", "values": values, "outside_q01_q99": values > 1}
    with episode(client) as session:
        assert session.image_size is None
        session.step(STATE, RGB)
    client.audit["outside_q01_q99"] = np.zeros(22, dtype=bool)
    with pytest.raises(PolicyError, match="mask"):
        with episode(client) as session:
            session.step(STATE, RGB)
