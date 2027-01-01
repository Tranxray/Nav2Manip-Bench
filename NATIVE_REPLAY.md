# Nav2Manip native replay and policy testing

**This guide applies to the standalone nav2manip-replay package.**
The Nav2Manip-Bench checkout installs the offline scorer. To obtain
the replay commands from that checkout, run the following at its root.

```sh
python tools/export_native_replay.py --out replay-source.zip
python -m zipfile -e replay-source.zip replay-source
cd replay-source/nav2manip_replay
```

If you already extracted the standalone archive, start here in the directory
containing its pyproject.toml.

Use CPython 3.11 on Linux x86-64 and the pinned public dependencies.
Install from the extracted source directory or use the wheel.

```sh
python -m pip install .
nav2manip-policy --help
```

Set `SEEN` to the unpacked `Nav2Manip-Bench/seen` directory and `SCENES` to a directory of
trusted scene exports. The scene directory for a problem must contain
`model.mjb`, `clearance.npy` and `scene.json` from the corresponding equipped
exporter. The runner requires a v2 scene manifest with the support
surface for platform picks. Regenerate older exports before use.
The software archive contains no assets, model weights or problems.
Use only trusted inputs. File digests detect mismatched files and do not
authenticate a scene provider. MuJoCo binary models are version dependent.

Evaluation-only tasks omit expert actions and trajectories. Use your own
command sequence or [test a policy](#test-a-policy-at-20-hz). The
`nav2manip-replay` command requires a legacy archive with expert commands.

## Evaluate a command sequence

Call `nav2manip_replay.benchmark.native_replay.evaluate(problem, scene, commands)`
with the problem directory and exported scene directory as `pathlib.Path`
objects. Use your own controller to supply the commands.

Pass a finite sequence of `nav2manip_replay.runtime.commands.AgentCommand`
objects at 40 Hz. Use `on_step=callback` to receive the one-based step
and diagnostic dictionary after each completed command. The first success
or failure ends evaluation. An unfinished sequence returns
`commands_exhausted`. The `task_success` field describes the pick.
The `pass` field additionally requires clean scene and navigation checks.
Only certificate replay executes and compares the remaining settling trace.

The G1 closed-loop task measures lift from the object bottom. After the
object has risen at least 8 cm, five stable samples with a close command
and a nearby target can establish a grasp. Under v5, the target must
contact both opposing sides of the right gripper in every sample.
A fingertip or knuckle counts on each side. The TCP must be within 10 cm
of its base-frame rest position for five consecutive steps with bilateral
contact. The maximum pairwise target pose changes relative to the TCP
are 2 cm and 15 degrees in both five-step windows.
Losing bilateral contact or exceeding the grasp reference tolerance
resets the rest count even during release grace. The qualifying end of
the acquisition window counts toward that hold.
These are control steps. The archived generic 5 cm and one-second settings
do not describe this closed-loop mode. Lifting a distractor more than 6 cm above
its frozen initial body height overrides success on the same step.

## Test a policy at 20 Hz

The experimental runner accepts the G1 OpenPI joint22 observation and
11-component delta-EEF action schemas. It uses a separate 20 Hz control
loop with 100 physics substeps per action. The short and long track caps
are 1,200 and 2,400 actions. The controller follows the server's
`recommended_replan_steps` and defaults to five actions when it is absent.
It anchors the end-effector reference to the current pose at each replan
and measures the chassis pose every tick. The collision checker latches
self-collisions and continues execution. A latched collision prevents a
pass even if the pick succeeds.

**Use this runner for integration tests.** The built-in solver uses the
MuJoCo Jacobian with damping and joint limits. It omits the self-collision
cost used by the original Pyroki solver. MuJoCo renders the compiled
geometry with different materials and lighting from the Isaac cameras.
Visible meshes are opaque in the diagnostic views, including glass.
The camera headlight uses neutral fill illumination.
Results from this protocol cannot be used to reproduce the paper scores.

### WebSocket policy

Install the optional transport from the extracted source directory. Start
a trusted OpenPI-compatible server separately. The example limits the run
to 12 commands. Omit the limit to use the full track budget.

```sh
python -m pip install '.[online]'
MUJOCO_GL=egl nav2manip-policy --host 127.0.0.1 --port 8000 \
    --problem "$SEEN/problems/short-kujiale_0034-005" \
    --scene "$SCENES/short-kujiale_0034-005" --max-steps 12 > policy.json
```

For RGB input the package needs a working OpenGL context and the original
`datasets/ID/extras/episode_000000/ep_meta.json` alongside the problems.
It checks the metadata digest before reading calibrated camera poses,
intrinsics and distortion. The head and wrist images are uint8 RGB in
HWC order. Servers may request the native resolution or a fixed image
size. History-enabled servers receive head frames between replans and a
history-end request on normal exit. The CLI uses the packaged target
instruction by default. Supply `--instruction` to override it.

A completed run exits with code 0. Read `outcome`, `task_success` and
`pass` in the report to determine the result. `step_limit` means the
requested shorter run ended. `time_limit` indicates the full track budget
was used. This runner does not select a paper prompt split, verify server
weights or bind the server's URDF to a local asset file.

### Local policy without images

The Python interface needs no network connection. The following smoke
test sends a five-action chunk holding the measured torso lift and gripper
state. Replace `infer` with a policy that returns finite float32 actions of
shape `(action_horizon, 11)`. The two name lists define the wire order.

```python
from pathlib import Path
import numpy as np
from nav2manip_replay.benchmark.native_policy import evaluate_policy
from nav2manip_replay.runtime.policy_client import ACTION_NAMES, OPENPI_STATE_NAMES


class Hold:
    metadata = dict(
        protocol_version=1, observation_schema="momanip_openpi_state22_v1",
        state_dim=22, state_names=list(OPENPI_STATE_NAMES), gripper_state_mode="width",
        action_schema="momanip_delta_eef_v1", output_action_dim=11,
        action_names=list(ACTION_NAMES), action_horizon=5, control_dt=0.05, image_keys=[],
    )

    def infer(self, request):
        state = request["observation/state"]
        actions = np.zeros((5, 11), dtype=np.float32)
        actions[:, 3] = state[3]
        actions[:, 10] = float(state[19] <= 0.0625)
        return {"actions": actions}


problem = Path("Nav2Manip-Bench/seen/problems/short-kujiale_0034-005")
report = evaluate_policy(problem, Path("scenes") / problem.name, Hold(), max_steps=12)
print(report["outcome"], report["policy_stats"])
```

For a custom renderer pass `images(index, model, data)` returning a
dictionary matching the server's image keys and size. For an alternative
controller pass `controller_factory(model, data, robot_prim_path)`. Its
`convert(action, replan=...)` method must return an AgentCommand with
boolean `metadata["ik_ok"]`. Treat live model and data buffers as read-only.
The caller owns the policy client. No certificate directory is needed
during policy evaluation.

Run the source tests with pytest after installation.

## License

This software is licensed under the [Apache License 2.0](LICENSE).
The benchmark data and simulation assets have a separate research-use
license. Compiled scenes can contain asset geometry. Keep those files
within the scope of the asset license. Third-party dependencies retain
their own terms.
