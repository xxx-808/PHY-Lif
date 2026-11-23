# E1 and E2 workflow

This document describes the released code and the external inputs needed to
run it. The aggregate tables in `results/` do not require access to the private
dataset. Full reproduction requires the exact participant data, generated
manifests, pretrained weights and feature caches, and historical audit inputs.
Their availability and distribution are subject to the project owner and the
upstream providers.

## Environment

The E2 validation server used Python 3.12.3, PyTorch 2.11.0 and torchvision
0.26.0 with CUDA 12.8. `requirements/e2-reference-validation.txt` records its
direct versions, including pandas and SciPy for the independent E2 evaluator.
It is not a transitive lockfile and does not specify a portable CUDA driver or
PyTorch wheel source. The other `requirements/*validated.txt` files document
different historical environments; do not combine them as one lockfile.

Create a Python 3.12 environment, install a mutually compatible PyTorch and
torchvision pair for the target system, then from the release directory:

```bash
python -m pip install -r requirements/e2-reference-validation.txt
python -m pip install -e .
python -m pytest -q
```

Some tests need a GPU, official model source checkouts, weights, or private
data. A clean machine can therefore report skipped or unavailable checks. The
project's base installation dependencies alone are insufficient for training
and independent evaluation. Reproducing CUDA-specific numerics also requires
recording the actual driver, GPU, kernels and dependency versions.

## Private workspace and Stage 0

Use a separate writable workspace with no access to the original experiment
outputs. Stage 0's config controls raw, preprocessed and sample paths; its
project root is the parent of the `configs` directory containing that config.
The path for its frame and label tables is tied to that project root, so use
the default names within the new workspace. In the following example, set
`RELEASE_ROOT`, `EGO_PRESSURE_ROOT` and `WORK_ROOT` to local absolute paths.
Do not use an existing production output directory as `WORK_ROOT`.

```bash
mkdir -p "$WORK_ROOT/configs"
cp "$RELEASE_ROOT/configs/data_stage0.yaml" "$WORK_ROOT/configs/data_stage0.yaml"
```

Edit **only the private workspace copy** of `data_stage0.yaml`: set
`paths.raw_data_root` to the absolute `EGO_PRESSURE_ROOT`; leave
`preprocessed_root: 01_preprocessed` and `samples_root: 02_benchmark_samples`.
Then, from the release checkout with the package installed:

```bash
physbelief-stage0 --config "$WORK_ROOT/configs/data_stage0.yaml"
```

The loader expects the local EgoPressure shard layout and provenance files used
by Stage 0, including `COPY_VALIDATION.json`, `sequence_ids.json` and
`MANIFEST_SHA256.csv`. It writes derived tables and a handoff under `WORK_ROOT`.
The default without `--overwrite` refuses existing outputs. `--overwrite`
recursively removes the configured output directories; never point it at the
original research data or published artifacts.

Training runners use project-root-relative `01_preprocessed`,
`02_benchmark_samples` and `artifacts` paths. Supply a private workspace with
those directory names, or mount appropriate private directories there. A
symbolic link alone does **not** enforce read-only access: use a read-only mount
or filesystem permissions for source artifacts, and separate writable output
locations. For reference evaluation, never point a build or training command at
the original published output tree. E1 runners also accept `--raw-data-root`.

## E1

The reference task uses 16 authorized observations through cutoff and the mean
published load in frames `t+1..t+9`. Training and predictions use seven
participant-exclusive development folds. To inspect command options without
data:

```bash
physbelief-e1 --help
physbelief-feature-cache --help
physbelief-e1-resnet50 --help
physbelief-e1-r2plus1d18 --help
physbelief-e1-tsm-resnet50 --help
physbelief-e1-slowfast-r50 --help
physbelief-e1-mvit-v2-s --help
physbelief-e1-videomae --help
physbelief-t1-vjepa21 --help
```

The last entry is the existing V-JEPA reference-task runner; its T1 name does
not imply a different E1 target when used with the reference configuration.
Feature configurations pin model variants, preprocessing and weight hashes.
DINOv2, SlowFast and V-JEPA additionally require their corresponding official
source checkouts; weights and caches are not distributed here. See each
baseline's documentation and config for its exact asset identity and command.

For example, after preparing a separate workspace with the necessary frozen
frame cache and splits, the following performs one real E1 DINOv2 Static run
and writes new outputs in that workspace:

```bash
physbelief-e1 train-fold --project-root "$WORK_ROOT" \
  --raw-data-root "$EGO_PRESSURE_ROOT" --models static_rgb \
  --fold dev_fold_00 --seed 0 --device cuda
```

The workspace must also contain the referenced experiment configuration;
`--help` alone does not validate the dataset, caches or checkpoint workflow.
Use the formal configurations and all folds/seeds for a comparable matrix.

## E2

E2 uses the same reference physical cutoffs and predicts the nine future load
values jointly. `physbelief-e2-targets --project-root "$WORK_ROOT"` reads the
Stage 0 forecast manifest, frame tables and labels; it checks every trajectory
mean against its E1 label and refuses to overwrite an existing target release.

The official protocol uses FP32 head training, a full covariance Gaussian,
and 1,024 independent draws per physical cutoff with fixed seed 20261123 for
Energy Score. The score uses the unnormalized Euclidean norm. Variogram Score
uses `p=1` and normalized inverse-lag weights. The official matrix has 196
runs. These rules and the exact metrics and hierarchy are in
`configs/experiments/e2_formal.yaml` and `docs/e2_trajectory_benchmark.md`.

With the historical private assets mounted under their expected relative paths
and from the relevant project root, the original commands were:

```bash
python -m physbelief.experiments.e2_benchmark verify-protocol
python -m physbelief.experiments.e2_benchmark run-all
python -m physbelief.evaluation.e2_benchmark build
python -m physbelief.evaluation.e2_benchmark verify
```

`run-all` defaults to eight CUDA devices; `--devices cuda:0` selects one. The
training and build commands write outputs; use an isolated writable workspace,
not a read-only historical release. The final `verify` reads the release and
prediction files and checks their hashes.

### Historical provenance and a new execution

The original formal E2 gate checks every recorded protocol input and the
**entire training-time source snapshot**. The cleaned checkout, its new Git
history, different config paths and omitted private files do not have that
historical identity. Accordingly, `verify-protocol` can fail on a clean checkout
even when its mathematical implementation is unchanged. The original frozen
manifest must not be edited or replaced to claim historical verification.

To reproduce the historical verification, authorized collaborators need the
original immutable source snapshot and private inputs at the recorded paths.
To run a *new* comparable study, first prepare a separate workspace, recreate
or obtain the required Stage 0 data and eight verified caches, record its
source/environment, and freeze a new protocol before starting. Keep the
published scientific settings unless an explicitly versioned change is
intended. `scripts/freeze_e2_protocol.py` is the historical freezing tool: it
requires the original readiness diagnostics, checkpoints and test record, and
refuses to overwrite an existing formal config or protocol release. It is not
a turnkey bootstrap for an empty checkout. A new execution must create and
verify its own complete freeze and provenance; it cannot inherit a historical
PASS merely by copying the old manifest. The published tables remain results
from seven-participant development cross-validation, not an independent test.
