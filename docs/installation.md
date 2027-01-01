# Installation

Run commands from the checkout root in Bash. Use a separate environment
for each task below. The [asset guide](assets.md) describes the directories
referenced by `SEEN`, `UNSEEN` and `BUNDLE`.

## Offline tools

The [scorer](../readme.md#score-an-existing-run) and paper report use Python
3.11 or newer and the standard library. Install the scorer with
`python -m pip install .` or run the scripts in `tools/` from this checkout.

For offline trace checks and the problem reader, install NumPy and h5py in
an isolated environment. The `records` dependency group supplies both.

```sh
uv sync --locked --python 3.11 --only-group records
. .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

If you use pip instead, run `python -m pip install 'numpy>=1.24' h5py` in your
environment and set `PYTHONPATH` as above. Continue with
[problem inspection](evaluation.md#inspect-a-problem) or
[trajectory verification](reproduction.md#verify-path-lengths).

## Reference evaluator

Use Linux x86-64 with glibc 2.35 or newer, CPython 3.11, an RTX GPU and a
driver suitable for Isaac Sim 5.1.0. Install Git and uv. Review NVIDIA's
license terms before starting Isaac Sim. Allow disk space for Kit extensions,
CUDA libraries and the download cache.

```sh
uv venv --python 3.11 .venv-isaac
. .venv-isaac/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --index https://pypi.nvidia.com \
    --overrides requirements/jaxls-override.txt \
    -r requirements/isaacsim-5.1-linux-x86_64.txt
uv pip check --python "$VIRTUAL_ENV/bin/python"
```

Check the host before launching a rendering job. Minimal Ubuntu containers
may need `libopengl0`, `libglu1-mesa` and `libvulkan1`. A missing
`libGLU.so.1` can prevent the MDL SDK from loading `libneuray.so`.
Install missing packages in the container image or ask the host administrator
to provide them. Then run the following from the same environment as the
worker.

```sh
python tools/momanip_benchmark.py check-render
```

This preflight loads the native libraries and checks GPU discovery through
`nvidia-smi -L`. It does not start Kit. Use the [smoke test](evaluation.md#evaluate-a-policy)
to verify device access, Vulkan rendering and camera output.

### Vulkan device missing in a container

If Kit reports no compatible graphics device or stalls before the first
camera frame, run these commands **inside the worker container**, with
the same GPU assignment and environment as the evaluation.

```sh
nvidia-smi -L
vulkaninfo --summary
```

If the second command is missing, install the Vulkan tools for the image
(`vulkan-tools` on Ubuntu). Look for the assigned NVIDIA RTX device in
the Vulkan device list. A CPU renderer such as llvmpipe alone cannot run
the reference evaluator. CUDA can work while Vulkan has no NVIDIA device.

- Check that the container exposes the host driver's graphics libraries,
  including `libGLX_nvidia.so.0` and `libEGL_nvidia.so.0`, and its Vulkan
  ICD manifest. With the NVIDIA Container Toolkit, include `graphics`
  alongside `compute,utility` in the driver capabilities at container
  creation. See [NVIDIA's driver capability guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html).
- Inspect any `VK_DRIVER_FILES` or `VK_ICD_FILENAMES` override. Paths must
  exist inside the container and refer to the intended driver. If the
  container lacks the matching driver files, use an image or runtime
  that mounts them from the host. See the [Kit Linux troubleshooting guide](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/linux_troubleshooting.html).
- Once Vulkan lists the GPU, preserve the original log and rerun the
  smoke test in a fresh output directory. Check all three camera views.

### Installation and first run

If a large wheel repeatedly times out, set `UV_CONCURRENT_DOWNLOADS=2`
and `UV_HTTP_TIMEOUT=1800` in the shell before retrying the install.

Worker logs are redirected and workers cannot answer interactive prompts.
Read [NVIDIA's Isaac Sim license terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses.html).
**Only if you accept those terms**, set the following in each evaluator
shell before running online evaluation.

```sh
export OMNI_KIT_ACCEPT_EULA=YES
```

Installing the Isaac environment on a local disk can reduce installation
time on systems with slow shared storage. Keep logs and results on
persistent storage if the machine is temporary.

CPU state restoration and offline scoring need no Isaac setup.
Test one rendered episode before starting a batch. If a cold Kit cache
triggers `Invalid NodeObj object` during SyntheticData camera
initialization, keep the first render log and retry the same problem once
with a fresh output directory. A repeated failure needs investigation.
A cold worker can also stall after the first frame with repeated
`zenity: not found` messages. See [worker diagnostics](evaluation.md#if-a-worker-stops-making-progress)
for the timeout and stack logs.

The Isaac environment pins NumPy 1.26.0 and websockets 12.0 for Kit. The
override pins Pyroki's JAXLS dependency to the revision used by the controller.
Install the [policy server](policy_interface.md) in a separate environment.
Complete the [shared setup](#shared-setup) below before running the evaluator.

## CPU physics and recording

Use this environment for CPU state restoration, native scene
export, action replay and the local video tools. Rendering new Isaac camera
frames requires the reference environment above. The simulator group uses
the locked CPU controller and MuJoCo dependencies.

```sh
uv sync --locked --python 3.11 --no-install-project --group simulator
. .venv/bin/activate
```

The `uv sync` commands in this guide share the checkout's `.venv` by default.
Syncing a different group there can replace its packages. Use separate
checkouts or set `UV_PROJECT_ENVIRONMENT` to keep multiple CPU environments,
and activate the corresponding directory.

## Shared setup

For either environment that builds scenes, install the standalone USD reader
once inside the activated environment. Scene variants use this reader before
Kit starts. Keep the target directory off the global Python path so Isaac
Sim can load its own USD extensions.

```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --target "$VIRTUAL_ENV/usd-reader" \
    -r requirements/momanip-scene-cleanup.txt
```

Each time you open a new shell, activate your chosen environment, set
`BUNDLE` to the unpacked asset root containing its manifest and set the
following variables. Keep the two task package variables available as well.

```sh
: "${BUNDLE:?Set BUNDLE to the unpacked G1 asset directory}"
export MOMANIP_USD_CORE_DIR="$VIRTUAL_ENV/usd-reader"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MOMANIP_ASSET_BUNDLE_ROOT="$BUNDLE"
export JAX_PLATFORMS=cpu
```

JAX runs the controller on the CPU. Isaac Sim uses the GPU. Proceed to the [input checks](evaluation.md#check-the-inputs).

## Development

Use CPython 3.11 and the locked `test` and `simulator` groups together to
include the OpenCV and Parquet export test. The suite uses test doubles for
physics and rendering. It runs on CPU without assets, a policy server or
Isaac Sim.

```sh
uv sync --locked --python 3.11 --no-install-project --group simulator --group test
PYTHONPATH=src .venv/bin/python -m pytest -q -rs
.venv/bin/python tools/oss_audit.py --check
```

The [CI workflow](../.github/workflows/ci.yml) runs these checks. The
audit follows imports from evaluator, recording and command-line entry
points, checks packaging dependencies and verifies required runtime files.

With both complete task packages available, you can also check scene
round trips, snapshot checksums and agreement with the independent reader.

```sh
PYTHONPATH=src .venv/bin/python tools/check_package_snapshots.py "$SEEN" "$UNSEEN"
```

## Local Kit configuration

The renderer reads the base experience from the installed Isaac Sim 5.1.0.0
wheel and generates a temporary configuration on the rendering worker. It
checks both files against the expected SHA-256 values. An unexpected base
file indicates a different build or a modified installation. Restore the
pinned wheel before starting a reference run. Custom experience paths are
left unchanged. See [third-party notices](../THIRD_PARTY_NOTICES.md).
