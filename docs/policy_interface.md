# Connect a policy

The evaluator connects to your WebSocket server. The [standalone example](../examples/dummy_policy/server.py)
uses a synchronous, 20 Hz policy with three RGB cameras and a 22-value joint
state. It commands zero base and arm deltas, preserves torso lift and keeps the
measured gripper class. Expect a failed pick or a timeout when using it.

## Start the dummy server

Run from the repository root in a separate Python 3.11 or 3.12 environment.
This process needs only NumPy, MessagePack and websockets. It can run on CPU
without assets, a checkpoint or a simulator.

```sh
python -m venv .venv-policy
. .venv-policy/bin/activate
python -m pip install -r examples/dummy_policy/requirements.txt
python examples/dummy_policy/server.py --host 127.0.0.1 --port 19600
```

The example binds to loopback and serves plain WebSocket traffic without
authentication. Keep it on a trusted host. To check readiness from another
terminal, run `curl -fsS http://127.0.0.1:19600/healthz` and expect `OK`.

From a second terminal in the checkout, test one synthetic observation with
the reference OpenPI handshake. The check sends native or resized RGB
images, checks the first state audit and action chunk, and closes any history
session. It uses no task data, simulator or GPU on the client. The server
will actually perform inference.

```sh
. .venv-policy/bin/activate
python tools/momanip_benchmark.py check-policy --port 19600
```

The check cannot verify asset bindings, training statistics or task success.
The default server returns shape `(5, 11)`, with the fourth value near 0.15
and the last value equal to 1. To run a real task, switch to the
[evaluator environment](evaluation.md#evaluate-a-policy) in the second terminal.

## Serve your own model

For single-frame π0.5 policies using G1 joint angles or tool poses,
see [the OpenPI example](pi05.md). For G1 tool poses, we also provide
[GR00T N1.6](groot16.md), [NavFoM](navfom.md) and [OpenWAM](openwam.md) adapters.
[MemoryVLA](memoryvla.md) retains memory across replans. The [two-stage NavFoM → π0.5
adapter](navpi05.md) uses separate environments for navigation and manipulation.

Use `--policy module:factory` to load a Python adapter. Put the module next to
`server.py` or install it in the policy environment. The server calls
`factory(metadata, checkpoint)` once before opening its port. Return a
function `predict(request)` that produces an array shaped `(action_horizon, 11)`.
The server serializes inference calls. Setting `policy_memory` to a value
other than `"none"` reserves the server for one connection at a time. In
that mode the server calls `predict.on_disconnect()` if provided. Use one
server per worker for policies with memory.

The [example adapter](../examples/dummy_policy/model_adapter.py) loads a NumPy
linear model. Its inputs are the 22 state values followed by the three mean RGB
values per camera in metadata order. It ignores the prompt. The following
test weights copy the torso lift into each predicted step and leave all other
outputs at zero. Stop the dummy server before using the same port.

```sh
export CHECKPOINT="$(mktemp -d)/weights.npz"
python - <<'PY'
import os
import numpy as np

weight = np.zeros((31, 5 * 11), np.float32)
weight[3, 3::11] = 1
np.savez(os.environ["CHECKPOINT"], weight=weight, bias=np.zeros(55, np.float32))
PY
python examples/dummy_policy/server.py --port 19600 \
    --policy model_adapter:load --checkpoint "$CHECKPOINT" \
    --horizon 5 --replan-steps 5 --image-size 224 224
```

Replace the weight loader and prediction function with your model. Apply the
training-time image transforms, tokenization and normalization in the adapter.
The input arrays are read-only. Copy them before modifying them. Return
denormalized actions in the units below, with no batch dimension. The example
converts numeric outputs to float32 and rejects wrong shapes or nonfinite values.
For joint22, returning an action array lets the server attach the original
state. To use another representation, set `model_state_schema` in the factory
metadata and return a map with `actions` and `state_audit` from the predictor.
The [π0.5 adapter](pi05.md#g1-tool-poses-for-eef22) implements this for eef22. If an episode includes frozen model
states, the schema must have an entry in `source_model_states`. For packages
without frozen states, the evaluator compares all 22 joint22 values with
the observation sent to the server. For other model representations, it
checks the three reset velocities. The result records which comparison
ran in `initial_state_audit.audit_scope`.

## Protocol

Each connection begins with the **server** sending a binary MessagePack
metadata map. The client then sends one map per replan and waits for one
reply. Protocol keys are strings. Each array is encoded as a map with binary
keys, as in the [evaluator codec](../src/long_horizon_vla/agent/policy/msgpack_numpy.py).

```python
{b"__ndarray__": True, b"dtype": array.dtype.str,
 b"shape": list(array.shape), b"data": array.tobytes(order="C")}
```

The example accepts little-endian float32 (`<f4`) states and unsigned byte
(`|u1`) images, with a 16 MiB limit per incoming message. A text reply signals
an error to the evaluator.

### Handshake

Use [`metadata()`](../examples/dummy_policy/server.py) for the complete field
names and order. The example advertises protocol version 1, observation schema
`momanip_openpi_state22_v1`, gripper mode `width`, model state `joint22` and
action schema `momanip_delta_eef_v1`. The ordered `state_names` and
`action_names` lists must match the evaluator exactly.

- `control_dt=0.05` means each action advances 50 ms of simulated time.
  `sample_hz=20` is the corresponding frequency.
- The server returns `action_horizon` rows. The evaluator executes the first
  `recommended_replan_steps` rows and discards the rest. The evaluator flag
  `--replan-steps` can override that count. Use a value from 1 through the horizon.
- By default `accepts_native_image_size=true` keeps each camera's own resolution.
  `--image-size HEIGHT WIDTH` sets it to false and asks the evaluator to resize
  each view to `image_size=[height, width]` using bilinear interpolation.
- If the server declares a runtime robot URDF, send `runtime_urdf_sha256`.
  The evaluator compares it to the bound local robot. It ignores remote
  filesystem paths. Full normalization audits require this digest.
- The dummy policy uses `history_sampling_owner="none"`. A server declaring
  `history_sampling_owner="policy_server"` receives a reset on the first
  replan, head-only updates between replans and an explicit end message. Synchronous benchmark evaluation requires zero action history and
  prefix horizons.

### Request

| Key | Value |
|---|---|
| `episode_id` | Problem ID by default, or a per-episode opaque string |
| `step` | Zero-based control step, typically 0, 5, 10, … |
| `prompt` | Selected instruction string |
| `observation/state` | Finite float32 array of shape `(22,)` |
| `observation/images` | Map of camera keys to RGB uint8 arrays of shape `(height, width, 3)` |

The example server requires a nonempty episode ID and prompt. Send exactly
the requested cameras at their native resolutions, or use the image size
negotiated with the server when resizing is enabled.

Fine and Coarse scoring requires the three views used by the dummy policy.
The handshake, evaluator and offline scorer check this camera set. For
diagnostics, use `check-policy --allow-custom-cameras` and
`evaluate --instructions sealed` to try other nonempty subsets of the
four views. Sizes are native height × width.

| RGB key | Size | Dummy policy |
|---|---|---|
| `observation.rgbs.camera_front_head_left_rgb` | 480 × 640 | Yes |
| `observation.rgbs.camera_front_head_right_rgb` | 480 × 640 | No |
| `observation.rgbs.camera_left_wrist` | 224 × 400 | Yes |
| `observation.rgbs.camera_right_wrist` | 224 × 400 | Yes |

The optional self-collision precheck can trigger an early replan with
`action_feedback`. The dummy policy ignores that field.

| State indices (zero-based) | Measurement |
|---|---|
| 0–2 | Body-frame base x and y velocities in m/s, yaw rate in rad/s. All three start at zero. |
| 3 | Torso lift in metres relative to the zero joint pose |
| 4–10, 11 | Left arm joints 1–7 in radians, then gripper width in metres |
| 12–18, 19 | Right arm joints 1–7 in radians, then gripper width in metres |
| 20–21 | Head joints 1 and 2 in radians |

### Reply

Return `actions` and `state_audit` in the same map. The reference evaluator
checks the first reply's schema and state values even when optional
normalization statistics are absent. For a joint22 policy send
`state_audit={"schema": "joint22", "values": request["observation/state"]}`
on each inference. Omit `state_audit_enabled` unless implementing the full
statistics audit.

| Action columns (zero-based) | Command per control step |
|---|---|
| 0–2 | Body-frame base x and y increments in metres, yaw increment in radians |
| 3 | Absolute torso lift target in metres |
| 4–6 | Right tool centre point x, y, z increments in the torso frame, in metres |
| 7–9 | Right tool rotation vector in the torso frame, in radians |
| 10 | Right gripper closed at values ≥ 0.5, open otherwise |

The base uses local x and y translation with yaw about z. Torso lift is an
absolute target in [0, 0.30] m. The gripper commands select 0 m closed or
0.125 m open. The rotation vector is expressed in the torso frame and
left-multiplies the current tool reference, `R_next = Exp(delta) @ R_ref`.

The controller resets the tool reference to the measured pose on each replan.
Within a chunk it accumulates tool deltas relative to the previous target.
The dummy policy chooses the closed command when the measured right gripper
width is at most 0.0625 m.

### Navigation and collision geometry

The robot starts in cylinder navigation mode. Non-chassis targets stay at
the held pose until a commanded joint differs from its held target by more
than 0.02 rad or a gripper width differs by more than 0.005 m. These are
differences from the held pose, so small changes can accumulate. The first
such command switches permanently to full geometry. Disallowed penetration
at the switch ends the episode with `cylinder_switch_overlap`. The floor
and the target are excluded from this switch check.
