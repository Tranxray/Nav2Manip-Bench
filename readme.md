<h1 align="center">Nav2Manip</h1>

<p align="center">
  <strong>Bridging Long-Horizon Navigation and Physical Manipulation with a Unified Model</strong>
</p>

<p align="center">
  Jiahang&nbsp;Liu<sup>1,3,*</sup> &nbsp; Tianyu&nbsp;Xu<sup>1,3,*</sup> &nbsp; Wenbo&nbsp;Cui<sup>3,*</sup> &nbsp; Renshuo&nbsp;Chi<sup>1,2,*</sup> &nbsp; Zhiyong&nbsp;Wang<sup>3</sup> &nbsp; Lu&nbsp;Yue<sup>1,3</sup><br>
  Minghan&nbsp;Li<sup>3</sup> &nbsp; Jiawei&nbsp;Chen<sup>1,3</sup> &nbsp; Ruochen&nbsp;Xu<sup>3,†</sup> &nbsp; Zhizheng&nbsp;Zhang<sup>3,†</sup> &nbsp; He&nbsp;Wang<sup>1,3,†</sup>
</p>

<p align="center">
  <sup>1</sup>Peking University &nbsp; <sup>2</sup>Tsinghua University &nbsp; <sup>3</sup>Galbot<br>
  <sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Equal advising
</p>

<p align="center">
  <a href="https://pku-epic.github.io/Nav2Manip-Web/"><strong>Project page</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.20732"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://pku-epic.github.io/Nav2Manip-Web/#video"><strong>Video</strong></a> &nbsp;·&nbsp;
  <a href="#nav2manip-bench"><strong>Benchmark</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench"><strong>Evaluation data</strong></a> &nbsp;·&nbsp;
  <a href="#release-checklist"><strong>Release checklist</strong></a> &nbsp;·&nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#getting-started"><strong>Get started</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

[![Nav2Manip learns in simulated homes and controls a Galbot G1 in a real lounge and bedroom.](docs/figures/teaser.webp)](https://pku-epic.github.io/Nav2Manip-Web/#video)

**Nav2Manip-Bench** is the simulator and evaluation benchmark for [Nav2Manip](https://arxiv.org/abs/2612.20732). A robot follows a language instruction across rooms, chooses where to stand, and picks out the requested object among distractors. MuJoCo simulates contact and motion, Isaac Sim renders the head and wrist cameras, and Pyroki solves inverse kinematics for the Galbot G1.

The [paper](https://arxiv.org/abs/2612.20732) describes the Nav2Manip policy, including Asymmetric Temporal Memory and Correlation-Aware Noise Forcing, and reports **58 successes in 100 [real-world trials](https://pku-epic.github.io/Nav2Manip-Web/#real)** without real-world fine-tuning.

## Release checklist

- [x] [Simulator and evaluation tools](docs/evaluation.md), including offline scoring and trajectory checks
- [x] [Evaluation data](https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench) with 1,600 tasks, Fine and Coarse instructions, and the G1 and household assets used in the benchmark
- [x] [Policy interface](docs/policy_interface.md), CPU example and adapters for the six baselines below
- [ ] Benchmark-trained baseline checkpoints and matching normalization statistics
- [ ] Training demonstrations for the baselines
- [ ] Nav2Manip training code and configurations
- [ ] Nav2Manip model weights and inference code

### Release versions

| Benchmark | `nav2manip-score` | Task packages | Evaluation protocol |
|:--:|:--:|:--:|:--:|
| 1.0.0 | 1.1.2 | 1.0.4 | v5 |

The [software citation](CITATION.cff) refers to the benchmark. The scorer and task packages have independent versions. For reproducible runs, record both repository commits and the full `evaluation_protocol` from `result.json`. The [data manifest](https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench/blob/main/release.json) lists the matching GitHub commit under `source_git_commit`. The paper reports v2 results.

## Nav2Manip-Bench

The benchmark covers **1,600 tasks in 40 simulated homes**. A robot must grasp the correct object and return its arm to rest within the time limit. A prohibited collision or disturbance of another object invalidates the attempt.

**Seen** and **Unseen** are fixed evaluation splits of 20 homes each. Check training coverage separately for each policy. Each split contains 400 **Short** tasks (60 seconds) and 400 **Long** tasks (120 seconds). Task counts vary by home. Scores weight each task equally. Each task has two instructions for the same initial state. **Coarse** gives the goal, while **Fine** adds route guidance.

> **Coarse** · Go to the round table and pick up the long, narrow yellow package.
>
> **Fine** · Move forward in the windowed area, with the glass doorway on your right. Approach between the low oval wooden table and the glass doorway, and stop facing the floor area just to the right of the table’s near leg. Pick up the long, narrow yellow package.

Both instructions come from `short-kujiale_0034-005`, the [first evaluation example](docs/evaluation.md#evaluate-a-policy).

![Simulator assets and examples of grasping around obstacles, choosing a reachable base pose, and distinguishing similar objects.](docs/figures/simulator.webp)

*The top row shows the full simulation collection. The evaluation subset contains 40 scenes, 124 support platforms, and 198 objects. The bottom row shows how we test grasping around obstacles, navigating to a pose within reach, and identifying the target among distractors.*

## Results

**Violation-free success rate (%)** as reported in [Table 1 of the paper](https://arxiv.org/html/2612.20732v1#S5.T1). Each cell gives **Fine / Coarse**. See [how to interpret the splits and reported scores](docs/reproduction.md#validation-scope).

| Policy | Seen Short | Seen Long | Unseen Short | Unseen Long | Overall |
|:--|--:|--:|--:|--:|--:|
| π<sub>0.5</sub> | 34.2 / 25.5 | 25.2 / 20.2 | 31.2 / 23.5 | 12.5 / 13.2 | 25.8 / 20.6 |
| GR00T N1.6 | 4.8 / 1.8 | 3.2 / 0.8 | 3.2 / 2.8 | 1.5 / 0.5 | 3.2 / 1.4 |
| OpenWAM | 13.8 / 7.5 | 4.2 / 1.8 | 10.5 / 4.5 | 2.5 / 1.2 | 7.8 / 3.8 |
| NavFoM | 3.2 / 2.0 | 0.2 / 0.2 | 3.0 / 0.2 | 0.5 / 0.5 | 1.8 / 0.8 |
| MemoryVLA | 1.2 / 0.8 | 0.0 / 0.0 | 0.8 / 0.8 | 0.2 / 0.0 | 0.6 / 0.4 |
| NavFoM → π<sub>0.5</sub> | 16.5 / 13.2 | 14.5 / 7.5 | 12.0 / 6.2 | 4.8 / 2.8 | 11.9 / 7.4 |
| **Nav2Manip** | **59.8 / 49.2** | **46.5 / 37.0** | **49.8 / 43.0** | **26.5 / 24.8** | **45.6 / 38.5** |

The two-stage baseline uses NavFoM for navigation and π<sub>0.5</sub> for manipulation.

**Reproducibility note.** Results may differ from the published scores due to run-to-run variation, code refactoring, and changes to the [grasp and distractor lift rules](docs/reproduction.md#grasp-check) and [movement checks](docs/reproduction.md#initial-movement-violations).

## Getting started

| Goal | What you need | First step |
|:--|:--|:--|
| Test the policy interface | CPU and Python 3.11 or 3.12 | [Start the dummy policy](docs/policy_interface.md#start-the-dummy-server) |
| Score saved results | Python 3.11+, task packages and policy results | [Install the scorer](#score-an-existing-run) |
| Restore a task on CPU | Linux, MuJoCo, task packages and G1 assets | [Set up CPU physics](docs/installation.md#cpu-physics-and-recording) |
| Run a policy in simulation | Linux, an NVIDIA RTX GPU, Isaac Sim and all ten data archives | [Install the reference evaluator](docs/installation.md#reference-evaluator) |

Clone the benchmark and run the commands below from the repository root.

```sh
git clone https://github.com/Tranxray/Nav2Manip-Bench.git
cd Nav2Manip-Bench
```

## Evaluate your own policy

The evaluator runs at 20 Hz and requests a new action chunk every five control steps. Start with the dummy policy to check connectivity. It holds the robot in place, so a timeout is expected. For a learned policy, bring compatible model code, a checkpoint and matching normalization statistics.

1. [Download and verify](docs/assets.md#prepare-the-portable-data) the [evaluation data](https://huggingface.co/datasets/Tranxray/Nav2Manip-Bench). Use `--tasks-only` for offline scoring. For simulation, download all ten archives and [install the reference evaluator](docs/installation.md#reference-evaluator).
2. [Check the inputs](docs/evaluation.md#check-the-inputs) and [restore the example task on CPU](docs/evaluation.md#restore-the-initial-state).
3. [Connect a policy server](docs/policy_interface.md#serve-your-own-model). For a compatible G1 checkpoint, see the [π<sub>0.5</sub>](docs/pi05.md), [GR00T N1.6](docs/groot16.md), [NavFoM](docs/navfom.md), [OpenWAM](docs/openwam.md), [MemoryVLA](docs/memoryvla.md) and [NavFoM → π<sub>0.5</sub>](docs/navpi05.md) adapters.
4. [Run the example task](docs/evaluation.md#evaluate-a-policy), then [evaluate both splits](docs/evaluation.md#run-both-splits) with Fine and Coarse instructions.

### Score an existing run

The offline scorer needs Python 3.11+, both [task packages](docs/assets.md#prepare-the-portable-data) from the same release, and saved results. Use `--tasks-only` when preparing the data. Scoring runs without the simulator or asset bundle.

From the checkout root, score the two Fine runs from the [evaluation example](docs/evaluation.md#run-both-splits). Keep both `result.json` and `trace.npz` in each `problems/<id>/` directory.

```sh
python -m pip install .
export SEEN=/path/to/Nav2Manip-Bench/seen
export UNSEEN=/path/to/Nav2Manip-Bench/unseen
export RUNS="$PWD/runs/policy"

nav2manip-score --packages "$SEEN" "$UNSEEN" \
    --instructions fine --results "$RUNS/fine-seen" "$RUNS/fine-unseen" > fine.json
```

For Coarse, use `--instructions coarse` with the two `coarse-*` run directories. To score only the [smoke test](docs/evaluation.md#evaluate-a-policy), specify its problem ID.

```sh
nav2manip-score --packages "$SEEN" "$UNSEEN" --instructions fine \
    --results "$PWD/runs/smoke" --problems short-kujiale_0034-005
```

The scorer reports success rate (SR), completion rate (CR), and success weighted by path length (SPL) as fractions under `results.all` and for each split and horizon. See the [reproduction guide](docs/reproduction.md) to compare runs, verify policy paths, or compute the paper tables.

## Reproducibility and known limitations

- The [v5 evaluator](docs/reproduction.md#grasp-check) requires stable contact on both sides of the right gripper for five control steps. Report the protocol with your scores. The paper used v2.
- Rendering and numerical differences can change a trajectory even with a fixed seed. [Record your settings and compare runs](docs/reproduction.md#reporting-a-new-run).
- The evaluator excludes movement of unused platforms parked outside the scene. In [two tasks](docs/reproduction.md#initial-movement-violations), an in-scene object can still trigger a violation before robot contact.
- If a worker stalls on the first render, keep the log and follow the [diagnostic steps](docs/evaluation.md#if-a-worker-stops-making-progress).

## License and data

The code is licensed under [Apache 2.0](LICENSE). [Third-party components](THIRD_PARTY_NOTICES.md) retain their own terms. The [evaluation tasks and simulation assets](docs/assets.md) have a separate research-use license. The evaluation packages include initial states, instructions, targets, and scoring information. Expert actions and reference trajectories remain private. This repository does not include model weights or training data.

## Citation

If you use Nav2Manip-Bench in your research, please cite our paper. See also [CITATION.cff](CITATION.cff).

```bibtex
@misc{nav2manip2026,
  title = {{Nav2Manip}: Bridging Long-Horizon Navigation and
           Physical Manipulation with a Unified Model},
  author = {Jiahang Liu and Tianyu Xu and Wenbo Cui and Renshuo Chi and
            Zhiyong Wang and Lu Yue and Minghan Li and Jiawei Chen and
            Ruochen Xu and Zhizheng Zhang and He Wang},
  year = {2026},
  eprint = {2612.20732},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.20732}
}
```
