# PhysBelief-Bench

PhysBelief-Bench studies how well visual observations support probabilistic forecasts of future physical load. The current benchmark uses first-person RGB history from EgoPressure and evaluates two related tasks in Newtons:

- **E1:** forecast the average published load across the next nine frames.
- **E2:** forecast the joint distribution of the same nine future load values.

Both tasks use the Reference `(H=9, W=9)` physical cutoffs. Visual history ends at the observation cutoff; video models use 16 consecutive frames and static image models use the cutoff frame. The seven participants define development folds with separate Train, Validation and Calibration roles. Validation chooses checkpoints; Calibration is excluded from the main scores. There is no independent final test participant.

The ten core baselines are Gaussian Prior, Causal Time-only Gaussian, ResNet-50, DINOv2 Static, R(2+1)D-18, TSM-ResNet50, SlowFast R50, MViT v2-S, VideoMAE ViT-B, and V-JEPA 2.1. Visual encoders are pretrained and frozen. E1 fits scalar Gaussian heads; E2 fits a shared nine-dimensional full-covariance Gaussian interface. Prior is a deterministic training-only fit. Time-only uses authorized elapsed-time features.

The project also contains compatibility and audit code for earlier experiments. Its presence does not add those models to the ten-baseline benchmark. See [cleanup inventory](docs/RELEASE_INVENTORY.md) and [workflow and provenance](docs/WORKFLOW.md).

## Contents

```text
src/physbelief/  data, tasks, vision, models, training, experiments, evaluation
configs/         recorded protocols and feature-cache configurations
tests/           correctness, integration and historical reproducibility checks
scripts/         cache, numerical and independent audit utilities
docs/            protocols, research reports and release guidance
requirements/    historical validated environment specifications
results/         reference aggregate E1 and E2 metrics
```

Raw and preprocessed participant data, feature caches, pretrained weights, checkpoints and individual predictions are excluded. Data access and redistribution require authorization from the relevant owners. The project owner has not selected a software license for this release; upstream model and dataset terms also apply. VideoMAE's checkpoint is subject to its upstream noncommercial terms; see the model report before use.

## Setup

Use a separate Python environment. Python 3.12 and PyTorch 2.11/CUDA 12.8 were used for the reported E2 work. Historical direct dependencies appear in `requirements/`; they describe specific validated environments and are not a complete cross-platform lockfile. Install the corresponding PyTorch/CUDA build for your hardware, then install this project and test dependencies as described in [WORKFLOW](docs/WORKFLOW.md).

From the repository root, these commands need no private data or pretrained weights:

```bash
python -m physbelief.data.stage0 --help
python -m physbelief.experiments.e1 --help
python -m physbelief.experiments.e2_benchmark --help
python -m physbelief.evaluation.e2_benchmark --help
pytest tests/test_e2_trajectory.py -q
```

Some existing tests need external source checkouts, pretrained checkpoints, Stage 0 data or frozen research releases; a clean checkout alone cannot pass the entire suite. The workflow guide distinguishes these checks and records the tested environment.

## Data and execution

The Stage 0 configuration is `configs/data_stage0.yaml`. Copy it to an ignored local file inside `configs/`, set `paths.raw_data_root` to your local dataset, and run it only in a separate writable workspace. Stage 0 keeps the frame and label tables under the workspace project root; see [WORKFLOW](docs/WORKFLOW.md) before running:

```bash
python -m physbelief.data.stage0 --config configs/data_stage0.local.yaml
```

For E1/E2, place authorized data and caches at the configured project-relative paths or link them into a separate work area. Model-specific CLIs expose data/project roots where supported; feature configurations provide weight paths. Never use `--overwrite` on a location containing irreplaceable assets. Full layout, pretrained source and cache requirements, commands, and write boundaries are in [WORKFLOW](docs/WORKFLOW.md).

The historical E2 formal protocol records source and configuration hashes. This cleaned copy has a new source identity, and the two absolute weight paths were made project-relative. Historical `verify-protocol` therefore cannot certify this copy as the original training source. Reproducing historical predictions requires the original frozen protocol, source identity, checkpoints, prediction files and data; a new benchmark execution requires a separately versioned protocol and provenance. Do not weaken the check or overwrite the original release.

## Published development results

The aggregate tables are [E1 Reference Natural](results/e1_reference_natural.csv) and [E2 Reference Natural](results/e2_reference_natural.csv); their sources and aggregation are described in [results/README](results/README.md). For E1, lower CRPS is better; for E2, lower Energy Score is better.

| Model | E1 CRPS (N) | E2 Energy Score (N) |
|---|---:|---:|
| Gaussian Prior | 4.8834 | 15.8153 |
| Causal Time-only | 4.7413 | 16.3414 |
| ResNet-50 | 4.1483 | 14.5953 |
| DINOv2 Static | 4.1578 | 14.6694 |
| R(2+1)D-18 | 3.9435 | 14.0180 |
| TSM-ResNet50 | 4.4239 | 14.7968 |
| SlowFast R50 | 3.4974 | 12.6714 |
| MViT v2-S | 3.6221 | 13.1614 |
| VideoMAE ViT-B | 3.8609 | 14.5674 |
| V-JEPA 2.1 | 3.2932 | 13.0116 |

E2 uses unnormalized Euclidean Energy Score with 1,024 reproducible draws per physical cutoff, and Variogram Score with `p=1` and normalized inverse-lag weights. In the E2 run, 83 best checkpoints occurred at epoch 25 and some predicted covariances were nearly singular. These results compare different pretrained systems and compute budgets on seven development participants. They are not final-test estimates.

The broader T1.2.5 audit remains **blocked**: 15/16 gates passed, while 43 historical GMM CRPS rows exceeded the registered tolerance. Its failure was not relaxed. It concerns a historical GMM outside the ten Gaussian rows here; see [audit](docs/t1/t1_2_5_crps_audit.md) and [results notes](results/README.md).

For collaboration use branches and pull requests as described in [CONTRIBUTING](CONTRIBUTING.md). Review the staged files and obtain project-owner approval before the first push or any public release.
