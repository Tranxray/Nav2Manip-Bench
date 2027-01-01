# Evaluate a single-frame OpenWAM policy

The [OpenWAM adapter](../examples/dummy_policy/openwam_adapter.py) sends three
RGB views, the instruction and physical G1 tool poses to an OpenWAM runtime.
It targets the G1 variant used in the paper with a 32-step action horizon.
The runtime handles the video model, action generation and min-max normalization.
You can run other benchmark policies without installing OpenWAM.

## Requirements

Use a separate Python 3.12 environment with a CUDA-enabled OpenWAM installation
that supports the G1 observation preprocessor and physical 11-column output.
The adapter uses the runtime's `openwam.deploy.server` configuration parser,
`build_server_from_config`, `_init_policy`, `_obs_preprocessor.preprocess`,
`_policy._build_conditions` and `engine.generate`. These APIs are specific to
that runtime. A generic video checkpoint alone cannot drive the robot.

Install the [server requirements](../examples/dummy_policy/requirements.txt),
SciPy and Pillow in that environment. Supply your own trusted model files.
The native loader can deserialize Python objects in the normalization file.
Validate the source and checksums before loading any checkpoint. The server
checks the normalization digest against the local bindings and reports
file hashes during the handshake. A matching local digest cannot authenticate
the source.

## Inference directory

Use a directory containing the following files. Symlinks to local assets work.

```text
openwam-g1/
├── checkpoint/
│   ├── checkpoint_step_10000.safetensors
│   ├── config.yaml
│   ├── momanip_bindings.json
│   ├── normalization_stats.npy
│   └── tokenizer/
├── deploy.yaml
├── galbot_g1.urdf
└── reference_action_stats.json
```

Keep exactly one `checkpoint_step_*.safetensors` file in the checkpoint
directory. The paper uses step 10,000. Use the corresponding configuration,
tokenizer, normalization and bindings from the same training run.
The URDF is the G1 description from the benchmark asset bundle.
The reference JSON uses the [G1 eef22 state order](pi05.md#g1-tool-poses-for-eef22)
with `state_names`, `state_schema` set to `eef22`, `sample_hz` set to 20,
`action_mode` set to `measured_delta`, and 22 entries each in `states.q01`
and `states.q99`. These bounds are for the state audit only. The model
receives unscaled tool poses.

## Run the policy

From the repository root with the model environment active, set
`CHECKPOINT` to the inference directory above and run

```sh
: "${CHECKPOINT:?Set CHECKPOINT to your OpenWAM G1 inference directory}"
HF_HUB_OFFLINE=1 python examples/dummy_policy/server.py \
    --policy openwam_adapter:load --checkpoint "$CHECKPOINT" \
    --horizon 32 --replan-steps 5 --host 127.0.0.1 --port 19600
```

Allow time for two warm-up generations before the server prints its listening
address. In another terminal, follow [the evaluation steps](evaluation.md#evaluate-a-policy)
and skip the dummy server launch. Use the same port and five-step replanning.
To compare action blocks on saved inputs without running the simulator,
see [request comparison](reproduction.md#compare-a-policy-on-stored-observations).

The adapter trims and lowercases the instruction, preserves native head and
wrist image sizes, and uses seed 42 for each generation. The runtime must
use ten synchronous denoising steps, compilation and DiT caching with video
decoding disabled. It returns physical actions in right tool, gripper, base
and lift order, with no extra binary projections. The adapter reorders them
to the benchmark layout and closes the gripper at values of 0.5 or above.
The evaluator executes up to five rows at 20 Hz before requesting new actions.
