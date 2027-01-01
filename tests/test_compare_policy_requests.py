"""Replay real diagnostic files against the standalone WebSocket example."""
import hashlib
import json
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from examples.dummy_policy import server
from long_horizon_vla.benchmark.policy_diagnostics import PolicyDiagnostics
from long_horizon_vla.runtime.commands import AgentCommand
from tools.compare_policy_requests import compare, main


@pytest.fixture
def episode(tmp_path):
    log = PolicyDiagnostics()
    for step in range(26):
        if step % 5 == 0:
            state = np.zeros(22, np.float32)
            state[3] = step / 100
            obs = {"step": step, "observation/state": state,
                   "observation/images": {k: np.full((2, 4, 3), step + i, np.uint8)
                                          for i, k in enumerate(server.IMAGE_KEYS)}}
            log.request(obs, None)
            log.response(server.hold(obs, 10))
        log.command(step, AgentCommand(), None)
    info = log.save(tmp_path, None)
    assert info["image_steps"] == [0, 15, 20, 25]
    record = {"problem_id": "task-7", "instruction": "Pick up the mug.",
              "instruction_sha256": hashlib.sha256(b"Pick up the mug.").hexdigest(),
              "status": "completed", "steps": 25, "failure_reason": "cylinder_switch_overlap",
              "protocol": {"control_dt": 0.05, "replan_steps": 5, "history_sampling_owner": "none"},
              "policy_diagnostics": info}
    (tmp_path / "result.json").write_text(json.dumps(record))
    return tmp_path


def test_local_server_and_missing_middle_images(episode, capsys):
    with server.make_server(port=0, horizon=10, image_size=(2, 4)) as endpoint:
        thread = Thread(target=endpoint.serve_forever, daemon=True)
        thread.start()
        try:
            assert main(["--port", str(endpoint.socket.getsockname()[1]),
                         "--episode", str(episode), "--repeat"]) == 0
        finally:
            endpoint.shutdown()
            thread.join(timeout=3)
    report = json.loads(capsys.readouterr().out)
    assert report["match"] and report["checked"] == 4
    row, = report["episodes"]
    assert row["total_requests"] == 6 and row["replan_steps"] == 5
    assert [q["step"] for q in row["requests"]] == [0, 15, 20, 25]
    assert all(q["repeat_exact"] for q in row["requests"])


def test_changed_tail_and_nonrepeatable_response(episode):
    seen = []

    def infer(request):
        step = request["step"]
        assert request["episode_id"] == "task-7" and request["prompt"] == "Pick up the mug."
        for i, name in enumerate(server.IMAGE_KEYS):
            assert np.all(request["observation/images"][name] == step + i)
        actions = server.hold(request, 10)
        if step == 15 and step not in seen:
            actions[-1, 0] = 0.125
        seen.append(step)
        return {"actions": actions}

    report = compare(episode, SimpleNamespace(metadata=server.metadata(10), infer=infer), repeat=True)
    assert not report["match"]
    assert report["requests"][1] == {"step": 15, "exact": False, "repeat_exact": False,
                                    "max_abs": 0.125, "prefix_max_abs": 0.0}
    assert seen == [0, 0, 15, 15, 20, 20, 25, 25]


@pytest.mark.parametrize("case", ["prompt", "history", "feedback", "absent", "steps", "response", "state"])
def test_invalid_observations_and_incompatible_replays(episode, case):
    path = episode / "result.json"
    r = json.loads(path.read_bytes())
    if case == "prompt":
        r["instruction"] = "Edited."
    elif case == "history":
        r["protocol"]["history_sampling_owner"] = "policy_server"
    elif case == "feedback":
        r["protocol"]["self_collision_precheck"] = {"enabled": True}
    elif case == "absent":
        del r["policy_diagnostics"]
    elif case == "steps":
        r["policy_diagnostics"]["image_steps"].pop()
    elif case == "state":
        file = episode / "policy_diagnostics.npz"
        with np.load(file, allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["state_25"][1] = np.nan
        np.savez(file, **arrays)
    path.write_text(json.dumps(r))
    calls = []

    def infer(request):
        calls.append(request)
        return {"actions": np.full((10, 11), np.nan)}

    with pytest.raises(ValueError):
        compare(episode, SimpleNamespace(metadata=server.metadata(10), infer=infer))
    assert len(calls) == int(case == "response")



@pytest.mark.parametrize("field", ["protocol", "metadata"])
def test_reject_internal_memory_before_inference(episode, field):
    meta = server.metadata(10)
    path = episode / "result.json"
    record = json.loads(path.read_bytes())
    target = meta if field == "metadata" else record["protocol"]
    target["policy_memory"] = "per_episode"
    path.write_text(json.dumps(record))
    client = SimpleNamespace(metadata=meta, infer=lambda _: pytest.fail("Memory policy received an incomplete replay"))
    with pytest.raises(ValueError, match="history"):
        compare(episode, client)


def test_request_replay_preserves_opaque_session(episode):
    path = episode / "result.json"
    row = json.loads(path.read_bytes())
    row["opaque_episode_id"] = True
    path.write_text(json.dumps(row))
    client = SimpleNamespace(metadata=server.metadata(10))
    with pytest.raises(ValueError, match="episode ID"):
        compare(episode, client)
    row["policy_episode_id"] = "a" * 32
    path.write_text(json.dumps(row))

    def infer(request):
        assert request["episode_id"] == row["policy_episode_id"]
        return {"actions": server.hold(request, 10)}

    client.infer = infer
    assert compare(episode, client)["problem_id"] == "task-7"
