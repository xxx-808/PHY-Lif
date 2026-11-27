# Code-review fixes (branch `debug/review-fixes`)

This branch fixes the implementation bugs and implementation/protocol
inconsistencies confirmed in the E1/E2 code review. It does not change any
frozen configuration, cache, checkpoint, prediction file or published result.
Any source change gives the checkout a new source-snapshot identity, so the
historical `verify-protocol` correctly refuses this branch as the original
training source; a new execution needs a separately versioned protocol.

| # | Change | Files | Effect on frozen E1/E2 results |
|---|---|---|---|
| 1 | Checkpoint-selection aggregation is now explicit: `training.checkpoint_aggregation` = `window_micro` (default, historical) or `episode_macro` (matches the reported aggregation and E2). Every epoch now also logs `validation_episode_macro_crps`. | `training/selection.py` (new), `training/e1_visual.py`, `training/e1_baselines.py` | None by default. Frozen E1 configs do not set the key and keep window-micro selection. New protocols should set `episode_macro`. |
| 2 | Normal CDF/survival used by GMM CRPS and quantiles now use `scipy.special.ndtr` instead of the Abramowitz–Stegun 7.1.26 polynomial (~7e-8 CDF error, up to ~3e-6 N CRPS error). `scipy` is now a base dependency. | `models/distributions.py`, `pyproject.toml` | None for the ten Gaussian baselines. Re-scoring historical GMM predictions would remove the 43 T1.2.5 tolerance exceedances; the stored T1 files are not rewritten. |
| 3 | E1 visual training refuses to step when gradients are non-finite and GradScaler is disabled (CPU), instead of applying a NaN update. Time-only uses `clip_grad_norm_(..., error_if_nonfinite=True)`. | `training/e1_visual.py`, `training/e1_baselines.py` | None. Formal runs used CUDA with GradScaler; completed Time-only runs had finite gradients. |
| 4 | E1 scoring, calibration fitting and exported `target_force_N` use float64 labels (`ForecastFeatureDataset.targets_N`) in every trainer built on that dataset. Model-facing float32 targets and the Train standardizer are unchanged. | `training/forecast_data.py`, `training/e1_visual.py`, `training/e1_temporal.py`, `training/e1_gmm.py` | Re-running would change stored E1 scores by roughly 1e-7 N or less; checkpoint optimization is unchanged. |
| 5a | Source snapshot ignores private local configs (`configs/local/`, `*.local.yaml`, `*.local.yml`), which the README asks users to create. | `experiments/provenance.py` | None when no such files exist. |
| 5b | E2 worker moves an interrupted Run (no `run.json`) to `failed_runs/` and writes failure records to `failures/`, so a rerun no longer stops on `FileExistsError`. Partial artifacts are retained; complete Runs are never moved. A failed move is recorded rather than crashing the worker. Assumes one worker per model, as `run-all` launches. | `experiments/e2_benchmark.py` | None. |
| 5c | Energy Score generates the per-physical-cutoff random banks per evaluation batch instead of caching whole-split banks (about 3.3 GiB each, two cached) on the GPU. | `evaluation/trajectory.py` | None. All five scores are bitwise identical to the previous implementation. Cost: about 8 s of host time per 24k-row Validation pass. |

Regression tests: `tests/test_review_fixes.py`.

## Read-only diagnostic: head optimization budget and feature scale

`scripts/diagnose_head_budget.py` summarizes, from existing frozen Runs only:
per-model optimizer steps, batch size, learning rate, best-epoch-at-cap
fraction, final-epoch Validation improvement, median learning curves, and
Train-only statistics of the eight frozen feature caches (L2 norm, RMS,
per-dimension std spread). It writes only to a new `--output` directory and
refuses to reuse an existing one.

```bash
python scripts/diagnose_head_budget.py --project-root . \
    --output artifacts/review/head_budget_diagnostics_v1            # fold 00 features
python scripts/diagnose_head_budget.py --project-root . \
    --output artifacts/review/head_budget_diagnostics_v1_allfolds --feature-folds all
```

Missing Run records are listed in `missing_runs.json` instead of being skipped.
E1 Time-only did not record optimizer steps, so its steps are derived from the
Train row count that E2 recorded for the same fold.
