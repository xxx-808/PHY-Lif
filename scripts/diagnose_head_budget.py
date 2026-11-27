"""Read-only diagnostics for the head optimization budget and frozen-feature scale.

Answers three questions from existing frozen artifacts, without retraining:

1. Is the 25-epoch budget binding?  How often does the best checkpoint sit at the
   final epoch, per model, for E1 and E2?
2. Are Validation curves still improving at the end of training?
3. How different are the numerical scales of the eight frozen feature caches on
   the Train participants (per-dimension std, L2 norm, RMS)?  The shared head
   consumes raw features, so one learning rate means different effective step
   sizes for different backbones.

It never writes into an existing artifact tree.  All outputs go to a new
``--output`` directory, which must not exist yet.

    python scripts/diagnose_head_budget.py --project-root . \\
        --output artifacts/review/head_budget_diagnostics_v1
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REGISTRY = "configs/features/e2_frozen_e1_registry.yaml"
E1_TIME_ONLY_CONFIG = "configs/experiments/e1.yaml"
E2_CONFIG = "configs/experiments/e2_formal.yaml"
FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
IMAGE_MODELS = {"resnet50", "dinov2"}
LATE_WINDOW = 5


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested without torch or private data)
# --------------------------------------------------------------------------------------

def model_group(name: str) -> str:
    if name == "time_only":
        return "nonvisual"
    return "image" if name in IMAGE_MODELS else "video"


def curve_diagnostics(
    curve, best_epoch, max_epochs, *, window: int = LATE_WINDOW
) -> dict[str, Any]:
    """Summarize one Validation selection curve (lower is better)."""
    values = np.asarray(curve, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("selection curve must be a non-empty finite vector")
    best = float(values.min())
    output: dict[str, Any] = {
        "epochs_completed": int(values.size),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_at_cap": best_epoch is not None and int(best_epoch) == int(max_epochs),
        "ran_to_cap": int(values.size) >= int(max_epochs),
        "relative_gain_total": (float(values[0]) - best) / abs(float(values[0])),
        "relative_gain_last_window": math.nan,
        "final_window_relative_slope_per_epoch": math.nan,
    }
    if values.size > window:
        before = float(values[: values.size - window].min())
        # Positive: the final `window` epochs still lowered the best Validation score.
        output["relative_gain_last_window"] = (before - best) / abs(before)
        slope = float(np.polyfit(np.arange(window, dtype=np.float64), values[-window:], 1)[0])
        output["final_window_relative_slope_per_epoch"] = slope / abs(best)
    return output


@dataclass
class StreamingMoments:
    """Chunked per-dimension mean/variance (Chan merge) plus per-row L2 norms."""

    dimension: int
    rows: int = 0
    mean: np.ndarray = field(init=False)
    m2: np.ndarray = field(init=False)
    norms: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mean = np.zeros(self.dimension, dtype=np.float64)
        self.m2 = np.zeros(self.dimension, dtype=np.float64)

    def update(self, chunk) -> None:
        values = np.asarray(chunk, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.dimension or not len(values):
            raise ValueError("feature chunk must be non-empty [N,D]")
        if not np.isfinite(values).all():
            raise ValueError("feature chunk contains non-finite values")
        count = len(values)
        chunk_mean = values.mean(axis=0)
        chunk_m2 = np.square(values - chunk_mean).sum(axis=0)
        total = self.rows + count
        delta = chunk_mean - self.mean
        self.mean = self.mean + delta * count / total
        self.m2 = self.m2 + chunk_m2 + np.square(delta) * self.rows * count / total
        self.rows = total
        self.norms.append(np.linalg.norm(values, axis=1))

    def summary(self, *, degenerate_std: float = 1e-6) -> dict[str, Any]:
        if self.rows == 0:
            raise ValueError("no feature rows were accumulated")
        std = np.sqrt(self.m2 / self.rows)
        norms = np.concatenate(self.norms)
        active = std >= degenerate_std
        offset = np.abs(self.mean[active]) / std[active]
        return {
            "rows": int(self.rows),
            "dimension": int(self.dimension),
            "l2_norm_mean": float(norms.mean()),
            "l2_norm_median": float(np.median(norms)),
            "rms_value": float(np.sqrt(np.mean(np.square(std) + np.square(self.mean)))),
            "per_dim_std_median": float(np.median(std)),
            "per_dim_std_min": float(std.min()),
            "per_dim_std_max": float(std.max()),
            "per_dim_std_max_over_min_active": (
                float(std[active].max() / std[active].min()) if active.any() else math.nan
            ),
            "degenerate_dims": int((~active).sum()),
            "median_abs_mean_over_std": float(np.median(offset)) if offset.size else math.nan,
        }


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (experiment, model), frame in runs.groupby(["experiment", "model"], sort=True):
        capped = frame[frame.ran_to_cap]
        rows.append({
            "experiment": experiment,
            "model": model,
            "group": model_group(model),
            "runs": len(frame),
            "batch_size": int(frame.batch_size.iloc[0]),
            "learning_rate": float(frame.learning_rate.iloc[0]),
            "median_optimizer_steps": float(frame.optimizer_steps.median()),
            "median_lr_times_steps": float((frame.learning_rate * frame.optimizer_steps).median()),
            "median_best_epoch": float(frame.best_epoch.median()),
            "fraction_best_at_cap": float(frame.best_at_cap.mean()),
            "fraction_ran_to_cap": float(frame.ran_to_cap.mean()),
            "median_gain_last_window_if_ran_to_cap": (
                float(capped.relative_gain_last_window.median()) if len(capped) else math.nan
            ),
            "median_final_relative_slope": float(
                frame.final_window_relative_slope_per_epoch.median()
            ),
        })
    return pd.DataFrame(rows)


def median_normalized_curves(
    curves: dict[tuple[str, str], list[list[float]]], max_epochs: int
) -> pd.DataFrame:
    rows = []
    for (experiment, model), runs in sorted(curves.items()):
        matrix = np.full((len(runs), max_epochs), np.nan)
        for index, curve in enumerate(runs):
            values = np.asarray(curve, dtype=np.float64)[:max_epochs]
            matrix[index, : values.size] = values / values[0]
        for epoch in range(max_epochs):
            column = matrix[:, epoch]
            if np.isfinite(column).any():
                rows.append({"experiment": experiment, "model": model, "epoch": epoch + 1,
                             "median_relative_to_epoch1": float(np.nanmedian(column)),
                             "runs_still_training": int(np.isfinite(column).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Artifact discovery (read-only)
# --------------------------------------------------------------------------------------

def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _per_mode(value, mode: str):
    return value[mode] if isinstance(value, dict) else value


def e1_specs(root: Path) -> list[dict[str, Any]]:
    """E1 Run locations for the nine trained core baselines (Prior has no curve)."""
    registry = _yaml(root / REGISTRY)
    specs = []
    for name, entry in registry.items():
        config = _yaml(root / entry["e1_config"])
        mode = "static_rgb" if entry["reader"] == "frame" else "video_pooled"
        specs.append({"model": name, "config": config, "mode": mode,
                      "root": root / config["run"]["artifact_root"] / "models" / mode})
    config = _yaml(root / E1_TIME_ONLY_CONFIG)
    specs.append({"model": "time_only", "config": config, "mode": "time_only",
                  "root": root / config["run"]["artifact_root"] / "models" / "time_only"})
    return specs


def _selection_curve(history: list[dict[str, Any]]) -> list[float]:
    curve = []
    for entry in history:
        if "validation_episode_macro_energy_score" in entry:
            curve.append(float(entry["validation_episode_macro_energy_score"]))
        elif isinstance(entry.get("validation"), dict) and "crps" in entry["validation"]:
            curve.append(float(entry["validation"]["crps"]))
        elif "crps" in entry:
            curve.append(float(entry["crps"]))
        else:
            raise KeyError("history entry has no recognised Validation selection metric")
    return curve


def collect_runs(root: Path, experiments=("e1", "e2")):
    """Return (run table, curves, missing Run directories)."""
    rows, curves, missing = [], {}, []
    train_rows: dict[str, int] = {}

    def add(experiment, model, fold, seed, directory, batch_size, learning_rate, max_epochs,
            steps_per_epoch=None):
        required = ("result.json", "training_history.json")
        if not all((directory / file_name).is_file() for file_name in required):
            missing.append({"experiment": experiment, "model": model, "fold_id": fold, "seed": seed,
                            "directory": str(directory.relative_to(root))})
            return
        result = _json(directory / "result.json")
        curve = _selection_curve(_json(directory / "training_history.json")["epochs"])
        steps = result.get("optimizer_steps")
        if steps is None and steps_per_epoch is not None:
            steps = len(curve) * steps_per_epoch
        if "train_rows" in result:
            train_rows.setdefault(fold, int(result["train_rows"]))
        rows.append({"experiment": experiment, "model": model, "group": model_group(model),
                     "fold_id": fold, "seed": seed, "batch_size": int(batch_size),
                     "learning_rate": float(learning_rate), "max_epochs": int(max_epochs),
                     "optimizer_steps": math.nan if steps is None else int(steps),
                     "stop_reason": result.get("stop_reason"),
                     **curve_diagnostics(curve, result.get("best_epoch"), max_epochs)})
        curves.setdefault((experiment, model), []).append(curve)

    if "e2" in experiments:
        protocol = _yaml(root / E2_CONFIG)
        base = root / protocol["run"]["artifact_root"] / "models"
        names = list(_yaml(root / REGISTRY)) + ["time_only"]
        for name in names:
            for fold in FOLDS:
                for seed in protocol["run"]["seeds"]:
                    directory = base / name / fold / f"seed_{seed}"
                    frozen = directory / "frozen_protocol.json"
                    training = (
                        _json(frozen)["training"] if frozen.is_file() else protocol["training"]
                    )
                    add("e2", name, fold, seed, directory, training["batch_size"],
                        training["learning_rate"], training["max_epochs"])
    if "e1" in experiments:
        for spec in e1_specs(root):
            training = spec["config"]["training"]
            batch = int(_per_mode(training["batch_size"], spec["mode"]))
            rate = float(_per_mode(training["learning_rate"], spec["mode"]))
            for fold in FOLDS:
                # E1 Time-only did not record optimizer steps; derive them from the
                # identical Train population recorded by E2 when available.
                per_epoch = math.ceil(train_rows[fold] / batch) if fold in train_rows else None
                for seed in spec["config"]["run"]["seeds"]:
                    add("e1", spec["model"], fold, seed, spec["root"] / fold / f"seed_{seed}",
                        batch, rate, training["max_epochs"], per_epoch)
    return pd.DataFrame(rows), curves, missing


def feature_scale(root: Path, folds) -> pd.DataFrame:
    """Per-model Train-only feature statistics, streamed from the frozen caches."""
    from physbelief.data.dataset import Stage0Dataset
    from physbelief.training.forecast_data import CutoffClipFeatureStore, FrameFeatureStore

    registry = _yaml(root / REGISTRY)
    stage0 = Stage0Dataset(root, root)
    tables = {fold: stage0.for_fold(fold).forecast_samples("train").to_pydict() for fold in folds}
    rows = []
    for name, entry in registry.items():
        reader = FrameFeatureStore if entry["reader"] == "frame" else CutoffClipFeatureStore
        store = reader(root / entry["cache"])
        for fold, table in tables.items():
            moments = StreamingMoments(int(entry["dimension"]))
            chunk = []
            for participant, sequence, start, end in zip(
                table["participant"], table["sequence"], table["history_start_frame"],
                table["history_end_frame"], strict=True,
            ):
                history = store.history(participant, sequence, int(start), int(end))
                chunk.append(history[-1] if entry["reader"] == "frame" else history[0])
                if len(chunk) == 8192:
                    moments.update(np.stack(chunk))
                    chunk = []
            if chunk:
                moments.update(np.stack(chunk))
            rows.append({"model": name, "group": model_group(name), "fold_id": fold,
                         "reader": entry["reader"], **moments.summary()})
            print(json.dumps({"feature_scale": [name, fold]}), flush=True)
        del store
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

def _markdown(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame.empty:
        return "_(no rows)_\n"
    def cell(value):
        if isinstance(value, float):
            return "nan" if math.isnan(value) else f"{value:.{digits}g}"
        return str(value)
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body]) + "\n"


def _plot(curves: pd.DataFrame, output: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    experiments = sorted(curves.experiment.unique())
    figure, axes = plt.subplots(
        1, len(experiments), figsize=(6 * len(experiments), 4), squeeze=False
    )
    for axis, experiment in zip(axes[0], experiments, strict=True):
        for model, frame in curves[curves.experiment == experiment].groupby("model"):
            style = {"image": "--", "video": "-", "nonvisual": ":"}[model_group(model)]
            axis.plot(frame.epoch, frame.median_relative_to_epoch1, style, label=model)
        axis.set(title=f"{experiment.upper()} Validation selection score",
                 xlabel="epoch", ylabel="median score / epoch-1 score")
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = output / "learning_curves.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path.name


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="artifacts/review/head_budget_diagnostics_v1")
    parser.add_argument("--experiments", nargs="+", choices=("e1", "e2"), default=["e1", "e2"])
    parser.add_argument("--feature-folds", nargs="+", default=["dev_fold_00"],
                        help="Train folds for feature statistics, or 'all'")
    parser.add_argument("--skip-features", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.project_root).resolve()
    output = (root / args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to write into an existing directory: {output}")
    output.mkdir(parents=True)

    runs, curves, missing = collect_runs(root, tuple(args.experiments))
    if runs.empty:
        raise RuntimeError("no Run records found; check --project-root and artifact availability")
    max_epochs = int(runs.max_epochs.max())
    summary = summarize_runs(runs)
    curve_table = median_normalized_curves(curves, max_epochs)
    runs.to_csv(output / "run_budget.csv", index=False)
    summary.to_csv(output / "model_budget_summary.csv", index=False)
    curve_table.to_csv(output / "median_learning_curves.csv", index=False)
    (output / "missing_runs.json").write_text(
        json.dumps(missing, indent=2) + "\n", encoding="utf-8"
    )

    features = pd.DataFrame()
    if not args.skip_features:
        folds = FOLDS if args.feature_folds == ["all"] else tuple(args.feature_folds)
        features = feature_scale(root, folds)
        features.to_csv(output / "feature_scale.csv", index=False)
    plot = _plot(curve_table, output)

    group_columns = ["fraction_best_at_cap", "median_optimizer_steps"]
    groups = summary.groupby(["experiment", "group"])[group_columns].mean()
    report = [
        "# Head optimization budget and feature-scale diagnostics", "",
        "Read-only summary of frozen E1/E2 Runs; no model, cache or result was modified.",
        f"Runs found: {len(runs)}; missing Run records: {len(missing)}.", "",
        "## Per-model budget", "", _markdown(summary),
        "`fraction_best_at_cap`: best checkpoint at the final allowed epoch. "
        "`median_gain_last_window_if_ran_to_cap`: relative improvement of the best Validation "
        f"score during the final {LATE_WINDOW} epochs, among Runs that used the full budget "
        "(positive means still improving). "
        "E1 selects on window-micro CRPS; E2 on episode-macro ES.", "",
        "## Group means of the per-model values", "", _markdown(groups.reset_index()),
    ]
    if not features.empty:
        aggregated = features.groupby(["model", "group", "dimension"], as_index=False)[
            ["l2_norm_mean", "rms_value", "per_dim_std_median", "per_dim_std_max_over_min_active",
             "median_abs_mean_over_std", "degenerate_dims"]].mean()
        report += ["## Frozen feature scale on Train participants", "", _markdown(aggregated),
                   "A shared learning rate acts on raw features; large RMS/L2 differences between "
                   "backbones mean different effective first-layer step sizes.", ""]
    if plot:
        report += ["## Learning curves", "", f"![median curves]({plot})", ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "runs": len(runs), "missing": len(missing),
                      "feature_rows": len(features)}), flush=True)


if __name__ == "__main__":
    main()
