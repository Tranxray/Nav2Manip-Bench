# Task packages and G1 assets

The source archive contains no task packages, weights, simulator binaries or
scene assets. This guide assumes you have authorized copies of the data.
The task packages and simulation assets are distributed under the
Nav2Manip-Bench Research Use License included in the dataset.
Check the license and third-party notices supplied with your dataset
revision before use. The [Apache License 2.0](../LICENSE) covers the
benchmark software only.

## Prepare the portable data

Use Bash, GNU tar and GNU coreutils on Linux. Run these commands in the
checkout root. Keep both the archive directory and the unpacked data
outside the source tree. Allow about 60 GiB for a complete download and
extraction, or 4 GiB for the task packages alone.

Install uv to download the [evaluation data](https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench).
For a public dataset you can skip authentication. If the repository requires
access, first sign in with an authorized account using
`uv tool run --python 3.11 --from 'huggingface_hub==2.8.0' hf auth login`.
Keep credentials out of commands and repository files.
The download script uses the official Hugging Face endpoint. If the host
is unreachable, check your network or configure your approved HTTPS proxy
before retrying. You can also use predownloaded archives as described below.

The download includes `release.json`. Its `version` identifies the task
packages. The fields `benchmark_version`, `scorer_version` and
`evaluation_protocol` identify the matching [software and rules](../readme.md#release-versions).
Compare its `source_git_commit` with
`git rev-parse HEAD` to identify the matching checkout. The source archive
digest refers to the exact Git command in `source_archive_format`. GitHub's
automatic ZIP and TAR downloads use different archive settings.

```sh
export HF_ENDPOINT=https://huggingface.co
export DATASET_ID=Tranxray/Nav2Manip-Bench
export DATA_ROOT="$HOME/nav2manip-data"
bash tools/prepare_data.sh --repo "$DATASET_ID" "$HOME/nav2manip-archives" "$DATA_ROOT"
```

For reproducible downloads, copy the full dataset commit hash from Hugging
Face into `DATASET_REVISION` and add `--revision "$DATASET_REVISION"` after
`--repo "$DATASET_ID"`. This pins the metadata, licenses and archives in
one request. Omitting the option uses the default branch. The local hash
checks still apply, so use the checkout paired with that dataset revision.

If you already have the archives, use this command instead. The input
directory must contain the original `tasks/` and `assets/` subdirectories.

```sh
export DATA_ROOT="$HOME/nav2manip-data"
bash tools/prepare_data.sh "$HOME/nav2manip-archives" "$DATA_ROOT"
```

To skip the eight asset archives, add `--tasks-only` immediately after
`tools/prepare_data.sh` in either command. The script checks each requested
TAR against [the pinned SHA-256 list](../config/release/data.sha256)
before extracting it. If the download stopped, rerun the same command
to reuse cached files. Extraction requires a new output directory. To switch
from tasks only to a full setup, reuse the archives and choose a fresh destination.

In each terminal that will use the data, set the following variables.
Skip the last line for a tasks-only setup.

```sh
export DATA_ROOT="$HOME/nav2manip-data"
export SEEN="$DATA_ROOT/Nav2Manip-Bench/seen"
export UNSEEN="$DATA_ROOT/Nav2Manip-Bench/unseen"
export BUNDLE="$DATA_ROOT/g1-assets"
```

Continue with [installation](installation.md). The following sections
describe the directory layout and checks for custom installations.

## Choose a matching set

The task archives `tasks/Nav2Manip-Bench-seen.tar` and
`tasks/Nav2Manip-Bench-unseen.tar` extract into `Nav2Manip-Bench/seen` and
`Nav2Manip-Bench/unseen`. Use both with the matching G1 bundle. Each split covers both instruction sets. The packages preserve
problem IDs, initial states and the Fine and Coarse prompts. The evaluator
uses target identities, initial poses, rule parameters and one reference
distance per task. They contain no expert commands, paths, feasibility
witnesses or trajectory previews. The separate training dataset is outside
this release.

In current packages, `problem.json` identifies the target support as
`floor` or `platform`. The initial distance in `initial_context.json`
and `ep_meta.json` is the planar distance in metres from the frozen base
position to the target. The task's `certificate/benchmark.json` describes
the 20 Hz policy evaluation. Its five-step hold lasts 0.25 seconds and
the lift threshold is 0.08 m. For the additional contact, pose and
distractor checks, see the [v5 rules](reproduction.md#grasp-check).
The Short and Long budgets are 1,200 and
2,400 actions. Run `audit` to check the fields against the task and
initial state. Earlier packages may include generation settings here.

For evaluation, use the Fine or Coarse instructions in the pinned
manifests. The auxiliary annotations in the initial context and episode
metadata record the same support as the target. A floor target uses
`floor` as its support path. An unavailable Chinese translation is null.
The auxiliary annotation lists the objects on the target support and
the subset with the target class. Its scene matches also include
same-class objects on other supports described by the same platform
terms. The `unique` flag describes that class and support description.
A false value does not determine whether the full Fine or Coarse
prompt disambiguates the target.
The package audit recomputes these fields from the frozen layout in
task version 1.0.4. Older versions can retain generation-time candidates.

The scorer also reads archival packages. Keep both splits on the same
edition. It checks the pinned prompt manifest, problem file and episode
metadata. The simulator also checks the asset bindings. Do not edit a
manifest to work around a mismatch.

A compact bundle may retain the original pool catalog while excluding
platforms that no episode selects. Its registry lists these identifiers in
`omitted_platform_ids`. The evaluator still checks the files for every
selected platform. A catalog entry alone does not imply a distributed model.

## Set the paths

Extract all asset parts into a single destination. Set these variables to the
directories that contain the files shown below. The parent directory names
are arbitrary. You only need the two task packages to score existing results.

```sh
export SEEN=/path/to/Nav2Manip-Bench/seen
export UNSEEN=/path/to/Nav2Manip-Bench/unseen
export BUNDLE=/path/to/g1-assets
```

```text
$SEEN/ or $UNSEEN/
  benchmark.json
  checksums.jsonl
  evaluation_package.json
  datasets/
  instructions/
    fine/annotations.jsonl
    coarse/annotations.jsonl
  problems/
  scene_variants/
  tracks/

$BUNDLE/
  manifest.json
  checksums.jsonl
  bundle_paths.json
  config/registry.json
  objects/
  platforms/
  robots/
  scenes/
  shared/
```

Each split has 400 short and 400 long tasks. The compact portable subset contains
40 scenes, 198 objects and 124 platforms. The original catalog lists 125
platforms, including one that no task selects. Some episodes use objects beyond
the selected target. Preserve the shared materials and the
full episode inventory. Allow about 26 GiB for unpacked assets and 2 GiB
for the two task packages, plus space for archives, environments and outputs.

Paths under `/momanip-release/` in the files describe where items belong
within the export. The evaluator resolves them against your directories.
You do not need to create that path or mount a drive there. Keep input
directories read-only and choose separate writable output directories.

## Check a portable asset download

From the checkout root on Python 3.11 or newer, verify the full portable
asset tree. This reads every file and checks its size and SHA-256 against
the index. The manifest totals include every entry in `checksums.jsonl`,
including configuration files. They exclude the index and manifest
themselves. Use the manifest digest from the provider if available.

```sh
python tools/verify_asset_bundle.py --bundle "$BUNDLE"
```

To pin the manifest itself, append `--manifest-sha256 "$EXPECTED_SHA256"`
with an independently obtained value. Without this argument the check
only establishes internal consistency. The verifier rejects links, extra
files and incomplete builds. Keep download logs outside the data tree.
The original full registry uses a different package format.

For all editions, run the [task and asset checks](evaluation.md#check-the-inputs)
before running a policy. These check the relationship between the data
sets, which the asset file index cannot verify. If a check fails, confirm
the edition, extraction root and file integrity before reinstalling the
simulator. For rendering and physics, follow the [shared setup](installation.md#shared-setup).

## Scope of verification

A successful integrity check does not test rendering. The original scenes
include unresolved material references. The relative HDR reference in
`kujiale_0007` and `kujiale_0105` and a translucent material in
`kujiale_0119` are also missing from the original bundle at those paths.
Keep the released scene files
unchanged when comparing policies. Adding substitute materials or moving
textures can change the RGB arrays seen by a policy. Keep the bundle and
task package digests with each result so that comparisons are traceable.
