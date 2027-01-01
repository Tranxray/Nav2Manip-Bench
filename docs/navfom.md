# Evaluate a single-frame NavFoM policy

The [NavFoM adapter](../examples/dummy_policy/navfom_adapter.py) connects
a G1 MLP checkpoint to the benchmark. It accepts one instruction, the
current joint state and three native RGB images. This example covers
the single-stage NavFoM baseline. The two-stage [NavFoM → π0.5](navpi05.md) policy
has a separate controller and uses history.

## Model requirements

Use the environment in which you serve your G1 model. You need a CUDA
GPU with bfloat16 support, Python 3.11 or newer, PyTorch, Transformers,
Pillow, NumPy, SciPy, MessagePack and WebSockets. Model code, tokenizer,
weights and statistics are supplied by the user. The benchmark can
run with other policy servers without installing NavFoM.

Set `NAVFOM_MODEL_CLASS` to your trusted, locally installed
`module:ClassName`. The module must already be importable in the policy
environment. The checkpoint does not choose executable code. Use a
Transformers-compatible G1 class with the following interface.

- `config_class.from_pretrained` and `from_pretrained` accept local files.
  The configuration sets `momanip_adapter=true`, `action_model="mlp"`,
  `streaming_num=50` and `action_dim=11`. The model must support SDPA
  and the `siglip_path` and `dinov2_path` configuration fields.
- `initialize_vision()` returns two image processors in SigLIP, DINOv2 order.
- A forward call takes `input_ids`, `attention_mask`, `pixel_values`
  (two tensors, each shaped `[1, 3, 3, H, W]`) and `state` shaped
  `[1, 22]`. Return a mapping with normalized `actions` shaped
  `[1, 50, 11]`. Use the G1 model with camera embeddings and a state
  projector. A navigation-only checkpoint lacks these inputs.

## Prepare the inputs

Start from the benchmark root. Set `MODEL` to the G1 checkpoint directory
with tokenizer and indexed safetensors or a single `model.safetensors`.
Set `SIGLIP` and `DINOV2` to the corresponding local vision tower
directories with safetensors and processor configurations. Set `STATS`
to the checkpoint's training statistics file and `BUNDLE` to the
[extracted G1 assets](assets.md). Create a temporary directory of links.

```sh
: "${NAVFOM_MODEL_CLASS:?Set the local model implementation as module:ClassName}"
: "${MODEL:?}" "${SIGLIP:?}" "${DINOV2:?}" "${STATS:?}" "${BUNDLE:?}"
CHECKPOINT="$(mktemp -d)"
ln -s "$(realpath "$MODEL")" "$CHECKPOINT/policy"
ln -s "$(realpath "$SIGLIP")" "$CHECKPOINT/siglip"
ln -s "$(realpath "$DINOV2")" "$CHECKPOINT/dinov2"
ln -s "$(realpath "$STATS")" "$CHECKPOINT/momanip_robocasa12_action_stats.json"
ln -s "$(realpath "$BUNDLE"/robots/*/urdf/galbot_g1.urdf)" "$CHECKPOINT/galbot_g1.urdf"
```

Use the [G1 eef22 fields and quantiles](pi05.md#g1-tool-poses-for-eef22).
The server scales the 22 tool-pose state values into [-1, 1] and clips
outliers. It uses only the first 11 entries of the 12 training action
quantiles. In training order these correspond to right tool motion,
gripper, base motion and lift. The adapter restores physical units and
reorders the columns for the evaluator. A gripper value of at least
0.5 after denormalization closes the gripper.

Each processor receives head, left wrist and right wrist views. Before
processing, the adapter pads each image to a square with that tower's
mean color and resizes to its input resolution. The adapter lowercases
the trimmed instruction and appends the `<Traj>` token. It reserves
196 positions for camera and state features and rejects instructions
that would exceed 3,072 positions.

## Run the policy

```sh
export NAVFOM_MODEL_CLASS
HF_HUB_OFFLINE=1 python examples/dummy_policy/server.py \
    --policy navfom_adapter:load --checkpoint "$CHECKPOINT" \
    --horizon 50 --replan-steps 5 --host 127.0.0.1 --port 19600
```

The server hashes the model and vision assets before loading.
After the listening message, follow [the evaluator instructions](evaluation.md#evaluate-a-policy)
in another terminal. Skip the dummy policy launch. You can also
[compare saved observations](reproduction.md#compare-a-policy-on-stored-observations)
without starting Isaac Sim.
