# Reproduce and compare scores

Use the Seen and Unseen [task packages](assets.md) from the same release.
Each instruction set covers 1,600 episodes. The scorer also supports archived
packages and rejects a mixture of releases. The current task metadata uses
the evaluation budgets of 60 seconds for Short and 120 seconds for Long.
Earlier Long metadata can list a shorter time. The evaluator has always
used the track budget. Keep both splits and their prompt manifests together.
Keep the model checkpoint, normalization statistics, server configuration,
instruction version, simulator version and asset registry with the run. A score
alone cannot identify a model or training configuration.

## Score one instruction set

Use the [standalone scorer](../readme.md#score-an-existing-run). Set
`RESULTS` to a directory containing both `result.json` and `trace.npz`
under each `problems/<id>/`. For
separate outputs from the [four-run example](evaluation.md#run-both-splits),
use both split directories as shown below.

```sh
RUNS="$PWD/runs/policy"
nav2manip-score --packages "$SEEN" "$UNSEEN" --instructions fine \
    --results "$RUNS/fine-seen" "$RUNS/fine-unseen" > fine.json
nav2manip-score --packages "$SEEN" "$UNSEEN" --instructions coarse \
    --results "$RUNS/coarse-seen" "$RUNS/coarse-unseen" > coarse.json
```

The scorer checks the pinned instruction manifest, problem and episode
metadata, instruction text and digest, protocol, split, track, time limit
and verdict. For a completed task, the completion time must equal the number
of actions divided by 20. Episodes with `task_success=false` must give
a failure reason and have no completion time. The scorer also checks the initial state verdict, 20 Hz
step budget, `v125_exact` rendering and `legacy` IK. Replanning intervals must agree
across the selected results. Paper tables require five actions per replan.

For every completed v5 episode, including a timeout, scoring, trace
validation and resume check the declared contact mode, grasp translation
and rotation limits, hold and release windows, distractor lift reference
and threshold, and self-collision policy. A missing or conflicting value
rejects the record. Keep the original evaluator output. If a record is
incomplete, rerun the episode in a fresh output directory.

A completion requires a switch to physical robot contacts with at least
five control steps available for the recorded hold. A switch at index zero
means the first action used physical contacts. A rejected handoff can
end an episode without executing that action. The final grasp flag must
agree with the recorded grasp state even in failed episodes. The scorer checks the recorded violation
categories, final outcome and simulated duration against the verdict and
step count. A light scene contact alone does not invalidate a pick.
The scorer verifies the trajectory digest, array headers, state counts
and finite values. For evaluation-only packages it checks the clock,
base path and Reach against the frozen target. It includes the initial
state and reconstructs each subsequent base observation one physics
tick before the stored pose. The first distance at or below 3 m counts
even if the robot later leaves the circle. Use the
[trace checker](#verify-path-lengths) for a full initial-state comparison
and a separate NumPy calculation of the path. These checks flag
inconsistent records. They cannot authenticate user-supplied files.

A saved run needs a passed camera audit covering the left head and both
wrist views. Keep the same episode ID mode across paired comparisons.
The paper table tool requires the original problem IDs as policy keys.

The scorer rejects duplicate problem IDs. Missing results, `policy_error`
and `no_verdict` invalidate a full score. For a deliberate subset, specify
`--problems ID ...` and report its size.

| Field | Per-episode value averaged over the selection |
|---|---|
| SR | 1 if the task completed without a violation (`pass`), otherwise 0 |
| CR | 1 if the task completed (`task_success`), otherwise 0 |
| SPL | `pass × reference_length / max(reference_length, measured_length)` |

These are fractions. Multiply them by 100 for percentages. The v1 episode
field `benchmark_metrics.spl.spl` uses completion as its success flag.
The simulator summary reports the paper's violation-free measure as
`paper_spl`. Scoring compares the recorded reference length with
`problem.json` → `certificate.reference_path_m` and recomputes SPL. The
pinned instruction manifest binds that scalar to the problem file. Use
the [trace checker](#verify-path-lengths) to measure your policy's path.

## Report paper metrics

The standard-library reporting script accepts disjoint result roots per
prompt set. Supply both sets for the same policy.

```sh
python tools/report_paper_metrics.py --packages "$SEEN" "$UNSEEN" \
    --fine "$RUNS/fine-seen" "$RUNS/fine-unseen" \
    --coarse "$RUNS/coarse-seen" "$RUNS/coarse-unseen" > paper.json
```

The report gives percentages at full precision. Round once to one decimal
place for comparison with the [paper](https://arxiv.org/abs/2612.20732v1).
Time is in simulated seconds.

| Output | Scope |
|---|---|
| `table_1` | SR overall and per split and track |
| `table_3` | Unseen Long SR for Fine and Coarse, plus their mean |
| `table_10` | Stage rates, SR, CR, SPL, violations and median time across completed episodes |
| `table_11` | SR and CR for regular problems and three diagnostic categories |
| `table_12` | Fine outcome frequencies |

The Table 11 diagnostic categories can overlap. Do not add their counts
to obtain the total number of problems.

For an ablation archive containing **exactly** the 400 Unseen Long
problems per instruction set, point `FINE` and `COARSE` to those result
roots and request Table 3 alone.

```sh
python tools/report_paper_metrics.py --packages "$SEEN" "$UNSEEN" \
    --fine "$FINE" --coarse "$COARSE" --scope unseen-long > ablation.json
```

## Compare two runs

Set `RESULTS` and `REFERENCE` to two runs using the same instruction set.
Each flag accepts multiple disjoint roots.

```sh
nav2manip-score --packages "$SEEN" "$UNSEEN" --instructions fine \
    --results "$RESULTS" --reference "$REFERENCE" > comparison.json
```

Changed fields are listed in reference-then-result order by problem ID.
The comparison includes completion, pass, violation flag, failure reason,
steps, SPL, Reach measurements, final grasp, policy labels, metadata digest
and the recorded trajectory digest. Keep the same declared policy,
checkpoint and normalization identifiers within each run and across
paired Fine and Coarse tables, including which labels are omitted.
Each run must have one policy metadata digest. The reference run may use
a different policy. Fine and Coarse must share a digest for paired tables.
A matching metadata digest alone cannot verify checkpoint identity.

| Scorer exit code | Meaning |
|---|---|
| 0 | Valid score or matching results |
| 1 | Valid comparison with differences |
| 2 | Invalid arguments, inputs or incomplete coverage |

## Verify path lengths

Use the [offline tools environment](installation.md#offline-tools) with
NumPy. A local run stores `trace.npz` beside each `result.json`.

```sh
python tools/check_policy_traces.py --packages "$SEEN" "$UNSEEN" \
    --results "$RESULTS" --instructions fine --output traces.json
```

Use `--instructions coarse` for Coarse or `--problems ID ...` for a subset.
For merged archives with separate worker outputs, specify `--artifacts-root`
with the trusted parent directory of those outputs. The checker consults
`artifacts_dir` only when that option is set and the local trace is absent.

The checker applies the same episode metadata checks as the scorer and
also verifies file digests, initial states, clocks and step counts.
At 20 Hz, the evaluator observes the base at the last physics tick before
integration. Saved positions are one tick later, so the checker reverses
that 0.5 ms tick with the saved velocity. The initial state needs no
correction. For the public tasks, the checker reads a fixed reference
length. It cannot reconstruct the reference path. This length was calculated
before export from the original planar samples, including the final pose
when present. The checker can still validate reference paths in legacy
archives that contain them.

SPL uses the recorded task and violation flags. Trajectories alone cannot
establish whether the grasp and contact decisions were correct. A failed
check exits nonzero, identifies the affected problem and suppresses the
aggregate score.

## Trace a policy decision

For a fresh [evaluation](evaluation.md#evaluate-a-policy), enable diagnostics
in the evaluator process with `export MOMANIP_POLICY_DIAGNOSTICS=1`.
Capture is off by default. The files may contain restricted images and
model outputs. Keep them with the protected run data.

For each episode, `policy_diagnostics.npz` stores the numerical state and
validated action chunk at each replan, plus controller commands before the
chassis rule changes or rejects them. It retains lossless RGB input for
the first request, the last three requests up to the handoff and the final
three requests. These sets can overlap. History-only updates are omitted.
A command rejected before physics can have an index equal to the completed
step count.

Capture is best effort. An error under `policy_diagnostics.error` in
`result.json` leaves the score unchanged. Abrupt termination can leave
no archive. Set `EPISODE` to the directory containing `result.json`,
`trace.npz` and `policy_diagnostics.npz`.

The inspector needs NumPy. Use the CPU physics environment.

```sh
python tools/inspect_policy_diagnostics.py "$EPISODE/policy_diagnostics.npz"
```

The inspector shows the handoff by default, falling back to the final
command or request. Pass `--step N` for a zero-based command index.
The reported image keys name arrays in the archive. Load them with
`numpy.load(path, allow_pickle=False)`.

### Compare a policy on stored observations

Use this check to test a deterministic, single-frame server after changing
an adapter or its inference environment. Run the server on the same host.
In a second terminal activate the [policy client environment](policy_interface.md#start-the-dummy-server).
Use a trusted server and episode directory. The command sends the recorded
RGB arrays, 22 state values, prompt, problem ID and control step over
loopback. It does not start the simulator or write into the episode.

```sh
python tools/compare_policy_requests.py --episode "$EPISODE" --port 19600 --repeat
```

Repeat `--episode` to check several directories. The server must use the
recorded cameras, control interval and action shape. History updates and
action feedback are absent from the capture, so history-dependent policies
and runs using the self-collision precheck are unsupported. A server
that keeps internal state across requests should declare `policy_memory`
with a value other than `none`. The comparison tool rejects declared
memory even when the server does not ask for explicit image history.
It cannot detect undeclared internal memory.

- `total_requests` counts the original replans. Only the `checked` subset
  has stored images. The output identifies each checked control step.
- `max_abs` is the largest absolute difference across the full float32
  action block. `prefix_max_abs` compares the first `replan_steps` rows,
  even if the task ended before all those rows reached the controller.
  Components have different units, so these are numerical diagnostics.
- `--repeat` makes a second call for each saved request and checks that
  the two outputs agree. Exit code 0 means all comparisons were exact,
  1 means a difference, and 2 indicates an input or connection error.

The comparison checks actions on saved inputs. It cannot verify the
identity of a checkpoint or predict the score of a new closed-loop run.

### Replay commands or actions

Use the [CPU simulator](installation.md#cpu-physics-and-recording) with
the shared setup, matching package and asset bundle. This works on completed
standard evaluations with legacy IK and a constant replan interval. It
needs neither Isaac Sim nor a server.

```sh
JAX_PLATFORMS=cpu python tools/replay_policy_actions.py \
    --package "$SEEN" --bundle "$BUNDLE" --episode "$EPISODE" --input commands
JAX_PLATFORMS=cpu python tools/replay_policy_actions.py \
    --package "$SEEN" --bundle "$BUNDLE" --episode "$EPISODE" --input actions
```

The command writes a single JSON report to stdout and diagnostics to stderr.
Add `--audit-substeps` to sample object motion and robot contacts after
every physics step. The `substep_audit` section lists sampled violations
and any additional bodies or contact pairs compared with the original
control-step monitor. This optional check preserves the episode verdict.
It uses the same geometry as the rollout and can increase CPU time.

- `commands` applies recorded joint targets through the original chassis
  and collision rules. Start here to check physics and the verdict.
- `actions` (the default) recomputes inverse kinematics from recorded
  responses. Small target differences can grow after the chassis handoff.
  With fixed responses the policy cannot correct for changed observations.

Both modes use the original budget and check rejected handoff commands
before physics advances. They compare positions, velocities, time, handoff,
verdict and step count. Exit code 0 means these checks matched exactly.
The report includes raw array SHA-256 digests, the first differing state
index and any first controller-target difference. A target difference by
itself leaves the exit code unchanged because chassis rules can hold the
target fixed. This replay does not regenerate images or run model inference.

If two runs agree on `commands` but differ on `actions`, compare the first
differing joint target and the order of the residual groups in the JAXLS
solver logs. Changing the order of floating-point operations can change
the IK solution even when both runs use the same seed.

## Validation scope

The offline scorer computes metrics from the verdicts saved by the
evaluator. Use the [trace checker](#verify-path-lengths) to verify path
lengths for SPL. To check a verdict against the simulated motion,
[replay the recorded commands](#replay-commands-or-actions).

Seen and Unseen are fixed evaluation splits. For studies of generalization
to new homes, check scene coverage separately for each policy.

Rerunning a learned policy requires its checkpoint, normalization
statistics and inference code. See the
[release checklist](../readme.md#release-checklist) for availability.

### Grasp check

The published scores use v2. The current evaluator uses v5. The two
protocols can give different verdicts for the same motion. Report the
`evaluation_protocol` field with your results. Use a fresh output directory
for v5 and the matching code and task package to inspect older runs.
Offline scoring cannot convert earlier records into v5 measurements.
The paper tables have not been recomputed under v5.

A grasp requires a prior lift of at least 8 cm above the target's support,
a close command and a target center within 16 cm of the tool center
point (TCP). At each of five consecutive samples, the target must touch
both opposing sides of the right gripper. Each side can contact the target
with a fingertip or a knuckle. The palm cannot substitute for either side.

The evaluator checks the target pose relative to the TCP at acquisition
and again during the five-step hold at rest. The largest translation and
rotation between any two samples in each window must be at most 2 cm and
15 degrees. At rest the TCP must be within 10 cm of its base-frame goal.
The two windows may overlap. Five control samples span five 20 Hz actions
(0.25 seconds). The check does not rule out motion between samples or
simultaneous support from another surface.

Losing bilateral contact or exceeding the 4 cm reference tolerance
resets the rest count immediately. A grasp can remain latched for two
such samples for drop detection. Neither sample counts toward success.
Opening the gripper clears the latch. The evaluator records bilateral
contact separately from fingertip-only contact. In `final_info`,
`bilateral_gripper_target_contact` covers both opposing sides and
`bilateral_finger_target_contact` requires both fingertips. The two
pose spreads are in metres and radians.

Lifting a distractor more than 6 cm above its own frozen initial body
height ends the episode with `wrong_object_lifted`, even if the target
would otherwise satisfy the hold on that step. This check is separate
from the movement violation. Earlier versions used the placement metadata
for the lift reference, which could differ from the restored height.

In v2, proximity and a short grace period could allow a pick after loss
of contact. Versions v3 and v4 required contact on at least one hand
link. They did not enforce the v5 rotation limit or the five-sample
translation limit during an already established hold.

### Closed-loop checks

Use [saved observations](#compare-a-policy-on-stored-observations) to
compare two servers on the same inputs. Use [action replay](#replay-commands-or-actions)
to compare controller or physics behavior. Neither check measures a
policy's closed-loop success rate.

Even with a fixed seed and identical initial state, a small change in
rendering or numerical precision can change a predicted action. The next
camera view and subsequent contacts may then differ. Investigate systematic
differences before attributing them to random variation.

### Reporting a new run

1. Save the code and data revisions, checkpoint and normalization statistics,
   seed, GPU, driver, simulator version, rendering profile, IK settings,
   control rate and replanning interval.
2. Report pass counts and denominators for each split, horizon and instruction
   level. For repeated runs, give the seeds and results of each run. Report
   incomplete runs and infrastructure failures separately.
3. If a result differs, [compare the runs](#compare-two-runs) and inspect
   the first differing observation or command. A changed score for the
   same saved trace and settings warrants a scoring investigation. Include
   the task ID, settings, and the first divergent step in a bug report.

### Navigation and contact sampling

The main tables weight each task equally. Each split contains 400 Short
and 400 Long tasks. Counts vary by scene. Reach measures entry within
3 m of the initial target XY, including the initial pose. All 800 Short
and three Long tasks start inside that radius. Their track labels remain
fixed for comparability. Reach alone cannot establish route following.

The navigation prefix uses a sliding cylinder of radius 0.30 m. A joint
target change above 0.02 rad or gripper width change above 0.005 m
triggers the one-way handoff to robot geometry. Object displacement and
robot contact are checked once per control step. Brief contacts between
samples may be missed. The monitor exempts wheels from its robot contact
penalty. Self-collision and handoff overlap have separate checks.
See [CPU replay](#replay-commands-or-actions) for finer sampling.

### Initial movement violations

In [27 tasks](initial_movement.csv), the original evaluator recorded a
movement violation on the first control step even with robot contact
disabled. Keep all 1,600 tasks in the denominator for each instruction set.

- **25 offstage platforms.** Starting with v4, the displacement check excludes
  unused context platforms parked outside the scene. Both the declared and
  restored initial positions must lie on the simulator's parking grid.
  Active platforms, supports and in-scene objects remain monitored. The
  exclusion is fixed at reset and recorded in `violations.offstage_platforms`
  in each completed result. The initial states, physics, movement thresholds
  and robot contact checks are unchanged.
- **Two in-scene objects.** In `H-S-short-kujiale_0013-009` and
  `H-S-short-residential_014_160sqm-013`, a distractor can move more than
  1 cm on the first step and prevent a completed pick from counting toward
  violation-free success. The evaluator still checks these objects.
