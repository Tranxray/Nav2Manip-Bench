# Evaluate a policy or inspect a task

Use the [installation guide](installation.md) to choose an environment.
Run commands from the checkout root. The examples use the [task and asset
directories](assets.md) named by `SEEN`, `UNSEEN` and `BUNDLE`.

## Check the inputs

Run these checks before starting a policy server. They read the packages
and asset files without launching physics or a renderer.

```sh
python tools/momanip_benchmark.py audit --package "$SEEN"
python tools/momanip_benchmark.py audit --package "$UNSEEN"
python tools/momanip_benchmark.py audit-assets \
    --packages "$SEEN" "$UNSEEN" --bundle "$BUNDLE"
```

The package audit checks digests, paths and problem distribution.
`audit-assets` checks per-task asset bindings and object and platform files
needed by the episodes. It also checks repeated platform configuration
digests, verifies each referenced cleanup manifest and matches its source
digests against the asset index. Use the [full portable bundle check](assets.md#check-a-portable-asset-download)
to read every indexed mesh and texture. Missing or changed bindings cause
an error. Keep
the extra objects in `episode_objects_outside_binding` when preparing
a subset. This check cannot establish rendered appearance. The paper
runs used the full asset registry. A smaller bundle can pass per-file
checks and still have a different registry digest.

## Inspect a problem

The [offline environment](installation.md#offline-tools) is sufficient.
This example needs only the Seen package.

```sh
ID=short-kujiale_0034-005
PYTHONPATH=src python -m long_horizon_vla.benchmark.records "$SEEN/problems/$ID"
```

The reader checks the integration state digest, reads the v3 snapshot and
reports the reference distance used by SPL. Evaluation-only problems report
`replay_eligible: false` because no expert commands are distributed.
You can [restore the initial state](#restore-the-initial-state) for any problem.

## Evaluate a policy

Use the [reference environment](installation.md#reference-evaluator) with
the shared setup. Run your [WebSocket policy](policy_interface.md) in a
separate process. For an initial connection test, you can run the dummy
server in a separate terminal and Python environment.

```sh
python -m pip install -r examples/dummy_policy/requirements.txt
python examples/dummy_policy/server.py --host 127.0.0.1 --port 19600
```

Back in the evaluator terminal, try a single problem in a fresh output
directory. Set `PORT` to the listening port of the selected server.

```sh
PORT=19600
OUTPUT="$PWD/runs/smoke"
python tools/momanip_benchmark.py evaluate --package "$SEEN" \
    --bundle "$BUNDLE" --instructions fine --out "$OUTPUT" \
    --host 127.0.0.1 --port "$PORT" --workers 1 \
    --problems short-kujiale_0034-005 --replan-steps 5
```

To check progress from another terminal, run this command from the same
checkout. It reads the latest request and leaves the run files unchanged.

```sh
python tools/momanip_benchmark.py status --run-dir "$PWD/runs/smoke"
```

`pending` means no result file exists yet. Check the worker logs if the
evaluator has stopped with tasks still pending. A complete run has a
`completed` result for every selected task. Find aggregate metrics in
`$OUTPUT/summary.json` and individual results in `$OUTPUT/problems/<id>/result.json`.
A connection test can finish with `status=completed` and `pass=false`.
A successful connection alone says nothing about the policy's task score.

For planning, a single worker on an RTX 5090 with 16 vCPUs took 11.7–11.8
minutes per Short rollout and 24.1–26.1 minutes per Long rollout on four
dummy-policy runs that used the full time limit. Model inference can add
substantial time. Workers select one visible GPU each in round-robin order.
Start with one worker per GPU or fewer to avoid sharing devices.

To cancel a batch, press Ctrl+C or send SIGTERM to the `evaluate` launcher.
It stops its worker process groups and skips queued episodes, including
when stall monitoring is disabled. A separate policy server stays running.
SIGKILL bypasses launcher cleanup. For forced termination, stop the
entire scheduler job or container.

### If a worker stops making progress

The `evaluate` launcher stops an individual worker after 900 seconds
without a progress update, including during startup. This measures elapsed
wall time since the last update. An episode can run for longer while it
keeps making progress. For slow cold starts or long model requests,
increase `--stall-timeout-s` above the longest expected pause. Set it to
`0` to disable monitoring.

Look in `logs/evaluate_<id>.log` for the stall message. By default the
worker writes its stage and step to `logs/evaluate_<id>.progress.json`.
After 120 seconds without an update it attempts to write Python thread
stacks to the adjacent `.progress.json.stacks.txt` file. A stall before
the first update may leave only the worker log. With a single job,
`MOMANIP_EVAL_PROGRESS_FILE` can select a custom progress path.

There is no automatic retry. If the worker stopped without a result file,
`status` shows it as pending and the final summary counts it as
`no_verdict`. The batch exits nonzero. Keep the logs and retry that ID in
a fresh output directory. If the worker stalled during shutdown after
writing a result, the recorded verdict still applies.

### Run both splits

Start the actual policy with its checkpoint and matching normalization
statistics. Keep the same model and configuration across all four runs.
Set `PORT` for this server, choose a fresh run root and omit `--problems`
to evaluate every problem in each package.

```sh
PORT=19600
RUNS="$PWD/runs/policy"
(
    set -e
    for prompt in fine coarse; do
        for split in seen unseen; do
            package="$SEEN"
            if [ "$split" = unseen ]; then package="$UNSEEN"; fi
            python tools/momanip_benchmark.py evaluate --package "$package" \
                --bundle "$BUNDLE" --instructions "$prompt" \
                --out "$RUNS/$prompt-$split" --host 127.0.0.1 --port "$PORT" \
                --workers 1 --replan-steps 5
        done
    done
)
```

Each split contains 400 Short and 400 Long episodes. Use 20 Hz control
and five actions per replan to match the paper's timing. The current
[v5 grasp check](reproduction.md#grasp-check) requires contact on both
sides of the right gripper and a stable relative pose throughout the hold.
Use a new output directory for this protocol. The scene has
four calibrated ROS optical frames. The server requests its policy views
by key. The Short and Long budgets are 60 and 120 seconds, respectively.
Select `--instructions fine` or `--instructions coarse` for scoring.
Both require the left head camera and both wrist cameras. The default
`episode_id` preserves the problem ID used for reproducible policy seeds.

To avoid sending the task key to the server, pass `--opaque-episode-id`
to `evaluate`. All policy requests in an episode share one fresh ID.
The evaluator saves the mapping locally for request replay. This changes
the noise sampled by ID-dependent policies such as π0.5 and GR00T.
Use a separate run directory. The instruction itself can identify a
public task, so a blinded test also needs held-out tasks and an isolated
policy server.

For diagnostics, `--instructions sealed` selects the embedded text
(Coarse in evaluation-only packages).
A versioned `--instruction-manifest` can supply custom text.
Keep the default render and IK profiles. Enabling `--self-collision-precheck`
changes the benchmark protocol. The scorer rejects results from these runs.

A completed policy failure counts toward the score. A policy or infrastructure
error makes the run incomplete and the evaluator exits nonzero. Its diagnostic
summary retains all selected problems in the denominator. Check the per-problem
logs under `logs/`. Repeat the same command to resume interrupted work.
The evaluator checks the saved task ID, protocol and instruction identity.
For manifest-based instructions, keep the same absolute manifest path
when resuming. The evaluator compares the resolved path as well as the digest.
Completed episodes must agree on control interval, rendering, IK validation,
actions per replan and the policy metadata digest. An explicit
`--replan-steps` also has to match. When resuming a partial run, each new
worker compares the server metadata with the saved digest before loading
assets. Two checkpoints can have identical metadata. Always use a fresh
output directory when changing a checkpoint, server or policy configuration.

You can label an experiment with `--policy-name`, `--checkpoint-id` and
`--normalization-id`. For example, append
`--policy-name my-policy --checkpoint-id step-20000 --normalization-id stats-v1`
to each `evaluate` invocation. These optional labels are user declarations.
Use stable digests or version identifiers and never include credentials.
Keep the same fields and values when resuming. A change of server port
alone does not invalidate cached results. The run manifest lists the
completed episodes reused and the problems scheduled for execution.

Before reusing completed reference episodes, `evaluate` checks the saved
prompt, initial state verdict, camera audit, step budget, reference length,
navigation and grasp evidence against the package and recorded trajectory.
Summary and `status` can check local records without the original package.
They cannot independently verify the package fields. If a trace is missing
or damaged, restore the matching file or rerun the affected tasks in a new
directory. These checks leave existing episode files unchanged.

Existing error records are also skipped. Retry those IDs in a new output
directory and keep result sets disjoint when [scoring](reproduction.md).

## Restore the initial state

Use the [CPU environment](installation.md#cpu-physics-and-recording) with
the shared setup. This checks the asset bindings, MuJoCo integration state,
task context and model arrays before any policy action.

```sh
ID=short-kujiale_0034-005
mkdir -p runs
python tools/momanip_benchmark.py restore-one --package "$SEEN" \
    --problem "$ID" --dataset-root "$SEEN/datasets/$ID" --bundle "$BUNDLE" \
    --runtime-root "$PWD/runs/runtime" --out "$PWD/runs/restore.json"
```

Check `passed` in the output. The physics state and model arrays must match
exactly. For derived platform bounds, axes, approach direction, target support
height and minimum self-collision distances, the diagnostic allows an
absolute error of 1e-15 plus eight times binary64 machine epsilon times
the larger absolute value. The distance comparison preserves which side
of zero and each safety margin the value lies on, including equality.
The JSON output reports accepted differences in `geometry_roundoff_max_abs`
and both values in `geometry_roundoff_values`. This affects diagnostics only.
No GPU or policy server is needed.
The archival `replay-package` command requires private expert recordings.
Use `evaluate` for closed-loop rollouts with the released tasks.

## Verify a native MuJoCo export

The experimental verifier needs a trusted scene export per problem.
The task package lacks the compiled geometry and navigation map. Use
the configured simulator environment to create a fresh export.

```sh
ID=short-kujiale_0034-005
SCENES="$PWD/scenes"
PYTHONPATH=src python -m long_horizon_vla.benchmark.native_export \
    --problem "$SEEN/problems/$ID" --bundle "$BUNDLE" --out "$SCENES/$ID"
```

The exporter verifies assets, integration state and recorded model arrays.
It writes a MuJoCo 3.4.0 binary, a clearance grid and a v2 scene manifest
with platform support geometry. Regenerate older exports. The binary still
contains asset geometry after source paths are cleared. Keep it private
unless you have permission to redistribute that geometry.

Use the resulting scene with your own commands or policy.

To build the [standalone verifier](../NATIVE_REPLAY.md), run
`python tools/export_native_replay.py --out replay-source.zip`, extract
it, then install from the archive's top-level directory. The archive
excludes the scene compiler, online renderer and reference policy controller.
Its [Python API](../NATIVE_REPLAY.md#evaluate-a-command-sequence) accepts
a finite sequence of 40 Hz G1 commands without a certificate directory.

The [experimental policy runner](../NATIVE_REPLAY.md#test-a-policy-at-20-hz)
accepts 22-dimensional state and 11-dimensional actions. Keep the dataset
metadata beside the problem directory for camera input. MuJoCo renders
diagnostic views of the physics geometry. Those views and the damped
inverse kinematics solver differ from the reference evaluator. Use the
reference evaluator for paper comparisons.
