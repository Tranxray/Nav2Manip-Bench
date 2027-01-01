# Third-party software and materials

The [dependency inventory](docs/dependency-inventory.tsv) records the package,
version, install set, license label and source for each version used in the
review environments. The benchmark source does not include their wheels,
installed files, model weights or simulation assets.

## Reading the inventory

| Set | Version source |
|---|---|
| uv | [uv.lock](uv.lock), including conditional dependencies and test tools |
| kit | [Isaac Sim environment](requirements/isaacsim-5.1-linux-x86_64.txt) for Linux x86-64 |
| usd | [Standalone USD reader](requirements/momanip-scene-cleanup.txt) |
| policy | Tested versions of the [example server dependencies](examples/dummy_policy/requirements.txt) |

Version rows can belong to multiple sets. The example server accepts a
range of versions. The inventory records one tested combination. Build tools,
CI actions, GPU drivers, OS libraries, Kit extensions downloaded separately
and libraries embedded inside wheels can have additional terms. Consult the
installed distributions for their full licenses, attribution and bundled
component notices. Package metadata can give a family name or several license
choices. The inventory summarizes that metadata and accompanying license files.

## Installation and attribution

- [NVIDIA Isaac Sim 5.1 license files](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses.html)
  cover the simulator and its components. Install Isaac Sim separately and
  review its terms before use. The renderer configures the installed base
  experience locally for camera sensors, Vulkan and the pinned extension
  search paths. The project does not ship NVIDIA's base experience file.
- [MuJoCo](https://github.com/google-deepmind/mujoco/tree/3.4.0)
  provides physics. Its Python wheel includes notices for third-party code.
- [Pyroki](https://github.com/chungmin99/pyroki/tree/388e43e1fc0d0ee382968d3dd72970fd62a0450c)
  and [JAXLS](https://github.com/brentyi/jaxls/tree/50a58be88c5ef74532f09e3f55268b4f02c490e3)
  are installed from pinned MIT-licensed revisions. JAX, JAXLIB and the
  geometry libraries are separate packages.
- USD Core 25.5 includes the Tomorrow Open Source Technology License 1.0
  and additional notices. Keep it separate from Kit's USD implementation.
- The simulator dependency trees include plyfile, whose package includes
  the GNU GPL v3 text. NVIDIA packages also carry separate terms. Review
  the installed packages before distributing an environment or container.

## Optional policy environment

The [π0.5 example](docs/pi05.md) uses a separate installation of
[OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479).
Its lockfile, dependencies and model assets are outside the benchmark
environment inventory. Consult the upstream notices and the terms of your
tokenizer and checkpoint. No OpenPI source, weights or statistics are bundled.

The [GR00T N1.6 example](docs/groot16.md) uses a separately installed GR00T
runtime and its Eagle processor. The benchmark includes no GR00T or Eagle
implementation, model assets or training statistics. Consult the terms of
your runtime and model before use.

The [NavFoM](docs/navfom.md) and [two-stage](docs/navpi05.md) examples
use your own model implementation,
tokenizer, G1 checkpoint and local SigLIP and DINOv2 assets. These
components are separate from the benchmark distribution.

The [OpenWAM example](docs/openwam.md) expects a separately installed G1
runtime and local inference files. The runtime, model, tokenizer and
normalization data are subject to their own terms and are not distributed here.

The [MemoryVLA example](docs/memoryvla.md) relies on a separate policy
implementation, language model assets, weights and training statistics.
Obtain them under their respective terms.

## Data

The task packages, robot, scenes, objects, materials and textures are in
the separate [evaluation dataset](https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench).
Expert trajectories are excluded. Consult their accompanying terms and
attributions. The software license does not grant rights to those files.
