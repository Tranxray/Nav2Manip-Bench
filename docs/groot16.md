# Evaluate a single-frame GR00T N1.6 policy

The [adapter](../examples/dummy_policy/groot16_adapter.py) serves a G1
checkpoint trained with the state and action conventions below. Run it
in the checkpoint's own CUDA environment. The evaluator runs in a separate
process and communicates over the [policy protocol](policy_interface.md).

## Compatibility

Use a GR00T N1.6 installation with `Gr00tN1d6Config`, `Gr00tN1d6` and
`Gr00tN1d6DataCollator`. The adapter loads local safetensors and uses
the Eagle processor and Python code supplied by that installation. Use
a trusted environment and checkpoint. The adapter was tested with a
modified GR00T runtime with grouped vision attention. Compatibility
with an unmodified upstream installation is unverified. The benchmark
does not distribute this runtime, model weights or training statistics.
A base checkpoint lacks the G1 fine-tuning.

The implementation uses the following contract.

- The model uses Eagle-Block2A-2B-v2, a 50-step horizon, 128 state
  and action channels, and embodiment ID 10. Disable sinusoidal state
  encoding and relative-action conversion in the checkpoint.
- The server converts joint positions to [G1 tool poses](pi05.md#g1-tool-poses-for-eef22).
  It scales the 22 coordinates to [-1, 1] using training quantiles,
  clips outliers and pads the state with zeros. The state mask selects
  only the first 22 channels.
- The prompt is trimmed and lowercased. The processor receives the native
  head, left wrist and right wrist RGB images in that order, each with
  a 114,688 pixel budget.
- The adapter denormalizes the first 12 action channels once and maps
  them to the [11 control channels](pi05.md#shared-image-and-action-transforms).
  Use a model trained on measured deltas at 20 Hz.
- Noise depends on seed 42, episode ID and the zero-based prediction index. The adapter recovers the index from
  the control step divided by five. Keep the evaluator on a fixed
  five-step interval starting at step zero. This lets you replay saved
  inputs even if they skip intermediate predictions.

## Start the server

Activate the GR00T environment with CUDA bfloat16 support. It also needs
NumPy, SciPy, Pillow, MessagePack and WebSockets. From the benchmark root,
set `MODEL` to the local checkpoint directory and `BUNDLE` to the
[extracted G1 assets](assets.md). Check the runtime without starting
a simulator.

```sh
python -c 'import gr00t, scipy, PIL, numpy, msgpack, websockets, torch; print(torch.__version__, torch.cuda.get_device_name()); assert torch.cuda.is_bf16_supported()'
```

The adapter expects `config.json`, either `model.safetensors` or indexed
safetensors shards, and `experiment_cfg/pooled_stats.json`. The latter
must provide `states.q01`, `states.q99`, `action.q01` and `action.q99`
with lengths 22, 22, 12 and 12. Include `state_schema` set to `eef22`,
the exact [state names](../examples/dummy_policy/g1_eef.py) under
`state_names`, `action_mode` set to `measured_delta`, `sample_hz` set to
20 and `action_horizon` set to 50. Use the quantiles from this checkpoint's
training run. The state bounds must be strictly increasing.

Create a temporary directory of links to avoid changing the training run.

```sh
MODEL="$(realpath "$MODEL")"
CHECKPOINT="$(mktemp -d)"
mkdir "$CHECKPOINT/experiment_cfg"
ln -s "$MODEL/config.json" "$MODEL"/model*.safetensors "$CHECKPOINT/"
if test -f "$MODEL/model.safetensors.index.json"; then
    ln -s "$MODEL/model.safetensors.index.json" "$CHECKPOINT/"
fi
ln -s "$MODEL/experiment_cfg/pooled_stats.json" "$CHECKPOINT/experiment_cfg/"
ln -s "$(realpath "$BUNDLE"/robots/*/urdf/galbot_g1.urdf)" "$CHECKPOINT/galbot_g1.urdf"
HF_HUB_OFFLINE=1 python examples/dummy_policy/server.py \
    --policy groot16_adapter:load --checkpoint "$CHECKPOINT" \
    --horizon 50 --replan-steps 5 --host 127.0.0.1 --port 19600
```

Wait for the listening message. In another terminal, activate the evaluator
and follow the [single-problem instructions](evaluation.md#evaluate-a-policy).
Skip the dummy server launch. For existing episodes with diagnostic images,
use the [saved request comparison](reproduction.md#compare-a-policy-on-stored-observations).
