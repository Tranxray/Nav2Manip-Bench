# Evaluate a MemoryVLA policy

The [MemoryVLA adapter](../examples/dummy_policy/memoryvla_adapter.py) serves
G1 policies with cognitive and perceptual memory banks. The policy updates both
banks once per inference. The evaluator sends a new request every five control
steps at 20 Hz. Each reply contains 50 rows of 11 physical commands.

## Model environment

Install a trusted G1 MemoryVLA implementation and the
[policy server dependencies](../examples/dummy_policy/requirements.txt) in
a separate Python 3.11 environment with PyTorch, CUDA, SciPy and Pillow.
Set `MEMORYVLA_POLICY_CLASS` to its import path, for example
`momanip.policy:MomanipPolicy` for a runtime that exposes this entry point.
You need the G1 model, its language assets, tokenizer and normalization data.
The benchmark does not include them.

The class must implement `from_checkpoint(path, device, dtype)`,
`reset(environment_id)` and `predict` with the keyword arguments in the
adapter. The loader checks the normalizer path, uses bfloat16, selects the
hidden states of the language backbone and disables its key-value cache.
The policy receives the original instruction, three Pillow images in head,
left wrist, right wrist order and the physical [G1 tool poses](pi05.md#g1-tool-poses-for-eef22).
Its `actions` output must already use the benchmark column order and units.

Provide a trusted checkpoint directory with this layout. Loading a PyTorch
checkpoint can execute code. Verify its source before starting the server.

```text
run/
├── checkpoints/
│   └── model.pt
├── config.json
├── dataset_statistics.json
├── momanip_statistics.json
└── galbot_g1.urdf
```

Use the URDF from the benchmark asset bundle and keep the three JSON files
from the same training run as the model. The paper configuration uses a
16-entry memory bank, two retrieval layers, gated fusion, ToMe consolidation
and timestep embeddings. Inference uses the non-EMA weights, ten DDIM steps
and guidance scale 1.5. The server reports file digests in its handshake.

## Launch

From the repository root, set `CHECKPOINT` to the local `.pt` file,
`MEMORYVLA_LLM_ASSETS` to the language assets directory, and
`MEMORYVLA_POLICY_CLASS` to the class described above.

```sh
: "${CHECKPOINT:?Set CHECKPOINT to the G1 file under checkpoints/}"
: "${MEMORYVLA_POLICY_CLASS:?Set the installed policy as module:ClassName}"
: "${MEMORYVLA_LLM_ASSETS:?Set the local language assets directory}"
export MEMORYVLA_POLICY_CLASS MEMORYVLA_LLM_ASSETS
export MEMORYVLA_VISION_PRETRAINED=0 MEMORYVLA_ATTENTION=sdpa
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python examples/dummy_policy/server.py \
    --policy memoryvla_adapter:load --checkpoint "$CHECKPOINT" \
    --horizon 50 --replan-steps 5 --host 127.0.0.1 --port 19600
```

In a separate terminal follow [the evaluator instructions](evaluation.md#evaluate-a-policy)
with one worker. Skip the dummy server launch.

## Episode boundaries

Use one client at a time per server. A second client cannot take over an
active episode. Step 0 starts a new episode, including when a caller repeats
the same problem ID. The adapter clears previous memory and seeds PyTorch
from the problem ID and base seed 42. Continue with the same instruction and
ID at steps 5, 10 and so on. Disconnecting releases the episode memory.

The model owns its memory and does not consume separate frame updates.
Replaying a later observation requires all earlier requests in order,
including images and random draws. Saved evaluation diagnostics keep only
selected RGB observations. The single-frame request comparison tool therefore
rejects this policy. For an isolated check, compare step 0 after reset.
