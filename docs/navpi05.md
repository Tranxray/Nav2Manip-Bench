# Evaluate NavFoM → π0.5

The [two-stage adapter](../examples/dummy_policy/navpi05_adapter.py)
uses NavFoM to approach the target and π0.5 to pick it up. One server
owns the camera history for one episode at a time. Use a navigation
checkpoint trained on head-camera history and a separate post-navigation
π0.5 checkpoint. The [single-frame NavFoM](navfom.md) and whole-task
π0.5 policies have different training targets.

## Local requirements

Use a CUDA device and two Python environments on the same Linux host. Run
the server from the benchmark root. The navigation environment needs
SciPy, [the policy dependencies](../examples/dummy_policy/requirements.txt)
and your own G1 history implementation. Set `NAVPI05_HISTORY_CLASS` to
its import path in `module:ClassName` form. It must support the following
calls and attributes.

- Construct it with the navigation directory as the first argument and
  keyword arguments `siglip_path`, `dinov2_path`, `device="cuda:0"` and
  `seed=42`. Expose `model.to(device)`, `device`, `config.frame_budget`
  and the navigation statistics digest in `codec.sha256`.
- `observe(episode_id, step, images, reset=False)` receives native RGB
  frames in order at 20 Hz. Reset per-episode memory and sampling at step
  zero. The paper configuration retains a 2 Hz head history with a budget
  of 465 frames. Replans include all three cameras. Intermediate updates
  carry only the head image.
- `infer_current(prompt, eef22=state)` returns `action_schema` set to
  `navfom_base_velocity_v1` and finite `base_velocity` and `base_delta`
  arrays of shape `[50, 3]`. Use body-frame x and y in m/s and yaw in
  rad/s. The deltas equal velocity times 0.05 seconds.

Follow [the OpenPI setup](pi05.md) in the second environment. Prepare a
[PyTorch eef22 checkpoint](pi05.md#g1-tool-poses-for-eef22) with the G1
URDF and post-navigation training statistics. Set `PI05_PYTHON` to the
absolute path of that environment's Python executable. Its packages must
be installed in that environment because the worker clears the parent
process's `PYTHONPATH`.

## Start and test

Set the four directory variables below to absolute paths. Both models,
their runtimes, normalization data and vision towers are supplied locally.

```sh
: "${NAVPI05_HISTORY_CLASS:?}" "${PI05_PYTHON:?}"
: "${NAVIGATION:?}" "${MANIPULATION:?}" "${SIGLIP:?}" "${DINOV2:?}"
export NAVPI05_HISTORY_CLASS PI05_PYTHON
ROOT="$(mktemp -d)"
ln -s "$NAVIGATION" "$ROOT/navigation"
ln -s "$MANIPULATION" "$ROOT/manipulation"
ln -s "$SIGLIP" "$ROOT/siglip"
ln -s "$DINOV2" "$ROOT/dinov2"
python -m examples.dummy_policy.server --host 127.0.0.1 --port 19600 \
  --policy examples.dummy_policy.navpi05_adapter:load --checkpoint "$ROOT" \
  --horizon 50 --replan-steps 5
```

Run [the connection check](policy_interface.md#start-the-dummy-server)
in a second terminal, then [evaluate](evaluation.md#evaluate-a-policy) with
five-step replanning. The check exercises a reset and stream end. Use a
closed-loop run to observe phase changes. Stored sparse RGB frames cannot
reconstruct the full navigation history.

## Switching rules

During navigation only the base moves. The controller holds measured
torso lift and gripper class. For each predicted chunk, find the first
row from which every linear speed is below 0.03 m/s and every absolute
yaw rate is below 0.05 rad/s. If this is row zero, or if the *entire*
chunk stays below 0.06 m/s and 0.10 rad/s, π0.5 acts immediately. If
the stationary suffix starts at row 1 through 5 inclusive, execute the
five-step prefix and switch at the next replan. Row numbers start at zero.

The adapter parks the inactive model on CPU. π0.5 runs in a child process
over an inherited local pipe. History updates continue to be acknowledged
until the evaluator ends the episode. Navigation resumes on the next reset.
