"""Build the frozen E1 development release from existing prediction artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief import __version__
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models import GaussianMixtureDistribution, NormalDistribution

from .prediction_index import sha256_file

MODEL_DISPLAY_NAMES = {
    "prior_gaussian": "Gaussian Prior",
    "causal_time_gaussian": "Causal Time-only Gaussian",
    "static_rgb_gaussian": "Static RGB Gaussian",
    "temporal_gru_gaussian": "Temporal GRU Gaussian",
    "temporal_gru_gmm_k3": "Temporal GRU GMM K=3",
    "adapted_gru_gaussian": "Adapted GRU Gaussian",
    "temporal_transformer_gaussian": "Temporal Transformer Gaussian",
    "visual_rkn_gaussian": "Diagonal Kalman-inspired Visual RKN Gaussian",
}

SUMMARY_METRICS = (
    "episode_macro_crps",
    "episode_macro_mae",
    "coverage_0_5",
    "coverage_0_8",
    "coverage_0_9",
    "width_0_8_N",
    "interval_score_0_8",
    "nll",
    "negative_mass",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _values(table: pa.Table, name: str) -> np.ndarray:
    return np.asarray(table[name], dtype=np.float64)


def participant_cluster_interval(
    values: np.ndarray,
    *,
    replicates: int,
    confidence: float,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap over participant-level values."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("participant bootstrap requires at least two finite values")
    if replicates <= 0 or not 0.0 < confidence < 1.0:
        raise ValueError("invalid bootstrap configuration")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(replicates, values.size))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def exact_two_sided_sign_pvalue(differences: np.ndarray) -> float:
    """Exact two-sided sign-test p-value, excluding exact ties."""
    differences = np.asarray(differences, dtype=np.float64)
    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        return 1.0
    wins = int(np.sum(nonzero < 0.0))
    smaller = min(wins, nonzero.size - wins)
    probability = sum(
        math.comb(nonzero.size, index) for index in range(smaller + 1)
    ) / (2**nonzero.size)
    return float(min(1.0, 2.0 * probability))


def _episode_rows(
    table: pa.Table,
    *,
    model_name: str,
    fold_id: str,
    participant: str,
    seed: int,
    variant: str,
) -> list[dict[str, Any]]:
    sequences = np.asarray(table["sequence"].to_pylist())
    output = []
    for sequence in sorted(set(sequences.tolist())):
        mask = sequences == sequence
        output.append(
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "participant": participant,
                "seed": seed,
                "variant": variant,
                "sequence": sequence,
                "sample_count": int(mask.sum()),
                "crps": float(_values(table, "crps")[mask].mean()),
                "mae": float(_values(table, "absolute_error")[mask].mean()),
                "nll": float(_values(table, "nll")[mask].mean()),
                "negative_mass": float(
                    _values(table, "negative_mass")[mask].mean()
                ),
            }
        )
    return output


def _distribution(
    table: pa.Table, distribution: str
) -> NormalDistribution | GaussianMixtureDistribution:
    if distribution == "gaussian":
        return NormalDistribution(
            _values(table, "location_N"), _values(table, "scale_N")
        )
    if distribution == "gaussian_mixture":
        return GaussianMixtureDistribution(
            np.asarray(table["component_weights"].to_pylist(), dtype=np.float64),
            np.asarray(
                table["component_locations_N"].to_pylist(), dtype=np.float64
            ),
            np.asarray(table["component_scales_N"].to_pylist(), dtype=np.float64),
        )
    raise ValueError(f"unsupported release distribution: {distribution}")


def _run_metrics(metrics: dict[str, Any], variant: str) -> dict[str, float]:
    key = "raw_validation" if variant == "raw" else "calibrated_validation"
    values = metrics[key]
    return {
        "coverage_0_5": float(values["coverage_0.5"]),
        "coverage_0_8": float(values["coverage_0.8"]),
        "coverage_0_9": float(values["coverage_0.9"]),
        "width_0_8_N": float(values["mean_interval_width_0.8"]),
        "interval_score_0_8": float(values["interval_score_0.8"]),
        "nll": float(values["mean_nll"]),
        "negative_mass": float(values["mean_negative_mass"]),
    }


def _sequence_length_thresholds(manifest: pa.Table) -> tuple[int, int, dict[str, int]]:
    sequences = np.asarray(manifest["sequence"].to_pylist())
    names, counts = np.unique(sequences, return_counts=True)
    lower, upper = np.quantile(counts, (1.0 / 3.0, 2.0 / 3.0), method="higher")
    return int(lower), int(upper), {
        str(name): int(count) for name, count in zip(names, counts, strict=True)
    }


def _stratified_rows(
    table: pa.Table,
    *,
    model_name: str,
    fold_id: str,
    participant: str,
    seed: int,
    predictive_std: np.ndarray,
    sequence_counts: dict[str, int],
    length_thresholds: tuple[int, int],
    uncertainty_bins: int,
) -> list[dict[str, Any]]:
    target = _values(table, "target_force_N")
    sequences = np.asarray(table["sequence"].to_pylist())
    lower_length, upper_length = length_thresholds
    load_group = np.where(
        target == 0.0,
        "exact_zero",
        np.where(target <= 1.0, "positive_le_1N", "above_1N"),
    )
    name_group = np.asarray(
        [
            "named_no_contact" if "no-contact" in value.lower() else "other_name"
            for value in sequences
        ]
    )
    length_group = np.asarray(
        [
            "short"
            if sequence_counts[value] <= lower_length
            else ("medium" if sequence_counts[value] <= upper_length else "long")
            for value in sequences
        ]
    )
    boundaries = np.quantile(
        predictive_std,
        np.arange(1, uncertainty_bins) / uncertainty_bins,
    )
    uncertainty_group = np.asarray(
        [f"bin_{index + 1}" for index in np.digitize(predictive_std, boundaries)]
    )
    output = []
    arrays = {
        "crps": _values(table, "crps"),
        "mae": _values(table, "absolute_error"),
        "nll": _values(table, "nll"),
        "negative_mass": _values(table, "negative_mass"),
    }
    for dimension, labels in (
        ("load", load_group),
        ("sequence_name", name_group),
        ("sequence_length", length_group),
        ("predictive_uncertainty", uncertainty_group),
    ):
        for group in sorted(set(labels.tolist())):
            mask = labels == group
            output.append(
                {
                    "model_name": model_name,
                    "fold_id": fold_id,
                    "participant": participant,
                    "seed": seed,
                    "dimension": dimension,
                    "group": group,
                    "sample_count": int(mask.sum()),
                    "fraction": float(mask.mean()),
                    **{
                        metric: float(values[mask].mean())
                        for metric, values in arrays.items()
                    },
                    "predictive_std_mean_N": float(predictive_std[mask].mean()),
                }
            )
    return output


def _fold_rows(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["model_name"], row["fold_id"], row["variant"])].append(row)
    output = []
    for (model_name, fold_id, variant), rows in sorted(grouped.items()):
        output.append(
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "participant": rows[0]["participant"],
                "variant": variant,
                "seed_count": len(rows),
                **{
                    metric: float(np.mean([row[metric] for row in rows]))
                    for metric in SUMMARY_METRICS
                },
            }
        )
    return output


def _stratified_summary(
    stratified_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Macro-average strata after averaging seeds within each participant fold."""
    fold_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in stratified_rows:
        fold_groups[
            (row["model_name"], row["fold_id"], row["dimension"], row["group"])
        ].append(row)
    fold_values = []
    for (model_name, fold_id, dimension, group), rows in sorted(fold_groups.items()):
        fold_values.append(
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "participant": rows[0]["participant"],
                "dimension": dimension,
                "group": group,
                "seed_count": len(rows),
                **{
                    field: float(np.mean([row[field] for row in rows]))
                    for field in (
                        "sample_count",
                        "fraction",
                        "crps",
                        "mae",
                        "nll",
                        "negative_mass",
                        "predictive_std_mean_N",
                    )
                },
            }
        )
    output = []
    summary_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_values:
        summary_groups[(row["model_name"], row["dimension"], row["group"])].append(row)
    for (model_name, dimension, group), rows in sorted(summary_groups.items()):
        output.append(
            {
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "dimension": dimension,
                "group": group,
                "fold_count": len(rows),
                **{
                    f"{field}_fold_macro_mean": float(
                        np.mean([row[field] for row in rows])
                    )
                    for field in (
                        "sample_count",
                        "fraction",
                        "crps",
                        "mae",
                        "nll",
                        "negative_mass",
                        "predictive_std_mean_N",
                    )
                },
            }
        )
    return output


def _model_summary(
    fold_rows: list[dict[str, Any]], protocol: ExperimentProtocol
) -> list[dict[str, Any]]:
    bootstrap = protocol.evaluation["participant_bootstrap"]
    output = []
    keys = sorted({(row["model_name"], row["variant"]) for row in fold_rows})
    for model_name, variant in keys:
        rows = [
            row
            for row in fold_rows
            if row["model_name"] == model_name and row["variant"] == variant
        ]
        values = np.asarray([row["episode_macro_crps"] for row in rows])
        low, high = participant_cluster_interval(
            values,
            replicates=int(bootstrap["replicates"]),
            confidence=float(bootstrap["confidence"]),
            seed=int(bootstrap["seed"])
            + sum(ord(value) for value in f"{model_name}:{variant}"),
        )
        output.append(
            {
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "variant": variant,
                "fold_count": len(rows),
                **{
                    f"{metric}_fold_macro_mean": float(
                        np.mean([row[metric] for row in rows])
                    )
                    for metric in SUMMARY_METRICS
                },
                "episode_macro_crps_fold_std": float(values.std(ddof=1)),
                "episode_macro_crps_participant_bootstrap_low": low,
                "episode_macro_crps_participant_bootstrap_high": high,
            }
        )
    return output


def _comparisons(
    fold_rows: list[dict[str, Any]], protocol: ExperimentProtocol
) -> list[dict[str, Any]]:
    bootstrap = protocol.evaluation["participant_bootstrap"]
    lookup = {
        (row["model_name"], row["fold_id"]): row
        for row in fold_rows
        if row["variant"] == "raw"
    }
    folds = sorted({row["fold_id"] for row in fold_rows})
    output = []
    for index, comparison in enumerate(protocol.evaluation["comparisons"]):
        left = comparison["left"]
        right = comparison["right"]
        for fold_id in folds:
            if (left, fold_id) not in lookup or (right, fold_id) not in lookup:
                raise RuntimeError(f"comparison lacks fold {fold_id}: {left}/{right}")
        differences = np.asarray(
            [
                lookup[(left, fold_id)]["episode_macro_crps"]
                - lookup[(right, fold_id)]["episode_macro_crps"]
                for fold_id in folds
            ]
        )
        low, high = participant_cluster_interval(
            differences,
            replicates=int(bootstrap["replicates"]),
            confidence=float(bootstrap["confidence"]),
            seed=int(bootstrap["seed"]) + 1000 + index,
        )
        for fold_id, difference in zip(folds, differences, strict=True):
            output.append(
                {
                    "left_model": left,
                    "right_model": right,
                    "comparison_kind": comparison["kind"],
                    "fold_id": fold_id,
                    "participant": lookup[(left, fold_id)]["participant"],
                    "left_crps": lookup[(left, fold_id)]["episode_macro_crps"],
                    "right_crps": lookup[(right, fold_id)]["episode_macro_crps"],
                    "left_minus_right_crps": float(difference),
                    "fold_macro_mean_difference": float(differences.mean()),
                    "participant_bootstrap_low": low,
                    "participant_bootstrap_high": high,
                    "left_winning_folds": int(np.sum(differences < 0.0)),
                    "exact_sign_pvalue": exact_two_sided_sign_pvalue(differences),
                }
            )
    return output


def _markdown_report(
    release_id: str,
    model_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    stratified_summary: list[dict[str, Any]],
    distribution_diagnostics: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> str:
    raw = sorted(
        [row for row in model_rows if row["variant"] == "raw"],
        key=lambda row: row["episode_macro_crps_fold_macro_mean"],
    )
    lines = [
        "# E1 Development Release",
        "",
        f"Release: `{release_id}`  ",
        "Scope: seven-participant development cross-validation; no held-out final test.",
        (
            "Primary aggregation gives equal weight to episodes, then averages seeds and "
            "validation participants. These values supersede earlier sample-weighted stage "
            "summaries without changing any saved prediction."
        ),
        "",
        "## Raw primary results",
        "",
        "| Model | CRPS | 95% participant bootstrap interval | MAE | 80% coverage | 80% width N | P(Y<0) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in raw:
        lines.append(
            "| {name} | {crps:.4f} | [{low:.4f}, {high:.4f}] | {mae:.4f} | "
            "{coverage:.4f} | {width:.4f} | {negative:.4f} |".format(
                name=row["display_name"],
                crps=row["episode_macro_crps_fold_macro_mean"],
                low=row["episode_macro_crps_participant_bootstrap_low"],
                high=row["episode_macro_crps_participant_bootstrap_high"],
                mae=row["episode_macro_mae_fold_macro_mean"],
                coverage=row["coverage_0_8_fold_macro_mean"],
                width=row["width_0_8_N_fold_macro_mean"],
                negative=row["negative_mass_fold_macro_mean"],
            )
        )
    calibrated = {
        row["model_name"]: row
        for row in model_rows
        if row["variant"] == "calibrated"
    }
    lines.extend(
        [
            "",
            "## Legacy calibration diagnostic",
            "",
            "The dispersion-scaled predictions remain a failed cross-participant diagnostic and are not release defaults.",
            "",
            "| Model | Raw CRPS | Calibrated CRPS | Difference |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in raw:
        if row["model_name"] not in calibrated:
            continue
        scaled = calibrated[row["model_name"]]
        raw_crps = row["episode_macro_crps_fold_macro_mean"]
        scaled_crps = scaled["episode_macro_crps_fold_macro_mean"]
        lines.append(
            f"| {row['display_name']} | {raw_crps:.4f} | {scaled_crps:.4f} | "
            f"{scaled_crps - raw_crps:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen paired comparisons",
            "",
            "| Left − right | Mean CRPS difference | 95% participant bootstrap interval | Left wins | Exact sign p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    seen = set()
    for row in comparison_rows:
        key = (row["left_model"], row["right_model"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            "| {left} − {right} | {difference:+.4f} | [{low:+.4f}, {high:+.4f}] | "
            "{wins}/7 | {p:.4f} |".format(
                left=MODEL_DISPLAY_NAMES[row["left_model"]],
                right=MODEL_DISPLAY_NAMES[row["right_model"]],
                difference=row["fold_macro_mean_difference"],
                low=row["participant_bootstrap_low"],
                high=row["participant_bootstrap_high"],
                wins=row["left_winning_folds"],
                p=row["exact_sign_pvalue"],
            )
        )
    high_load = {
        row["model_name"]: row
        for row in stratified_summary
        if row["dimension"] == "load" and row["group"] == "above_1N"
    }
    lines.extend(
        [
            "",
            "## High-load diagnostic",
            "",
            "This post-hoc slice is descriptive and was not used for model selection.",
            "",
            "| Model | >1 N CRPS | >1 N MAE | Predictive SD N |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in raw:
        diagnostic = high_load[row["model_name"]]
        lines.append(
            f"| {row['display_name']} | {diagnostic['crps_fold_macro_mean']:.4f} | "
            f"{diagnostic['mae_fold_macro_mean']:.4f} | "
            f"{diagnostic['predictive_std_mean_N_fold_macro_mean']:.4f} |"
        )
    gmm = next(
        row
        for row in distribution_diagnostics
        if row["model_name"] == "temporal_gru_gmm_k3"
    )
    lines.extend(
        [
            "",
            "## Distribution diagnostics",
            "",
            f"- GMM mean effective component count: {gmm['effective_components_mean']:.4f}",
            f"- GMM samples with maximum weight above 0.95: {gmm['dominant_weight_fraction']:.4%}",
            f"- GMM component scale range: {gmm['component_scale_min_N']:.4f}–{gmm['component_scale_max_N']:.4f} N",
            "- Gaussian and GMM negative-domain probability is reported in the primary table; no prediction was clipped at zero.",
        ]
    )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Indexed prediction files: {provenance['prediction_file_count']}",
            f"- Raw primary files: {provenance['raw_prediction_file_count']}",
            f"- Indexed rows: {provenance['prediction_row_count']}",
            f"- Provenance failures: {provenance['failure_count']}",
            "- Raw predictions are the release default. Legacy dispersion-scaled files are retained only as a failed calibration diagnostic.",
            "- E2/E6 can load distributions from `prediction_index.parquet` without RGB or checkpoints.",
            "",
        ]
    )
    return "\n".join(lines)


def build_e1_development_release(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Audit all E1 artifacts and build the E2/E6 prediction handoff."""
    project_root = Path(project_root).resolve()
    if protocol.status != "e1_6_development_release_v1_frozen":
        raise ValueError("E1 release requires the frozen E1.6 configuration")
    output_root = project_root / protocol.run["artifact_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    catalog = protocol.input["model_catalog"]
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    fold_specs = {row["fold_id"]: row for row in split_document["folds"]}
    manifest_path = project_root / "02_benchmark_samples/forecast_manifest.parquet"
    validation_manifest = pq.read_table(
        manifest_path, filters=[("split", "=", "validation")]
    )
    length_low, length_high, sequence_counts = _sequence_length_thresholds(
        validation_manifest
    )
    expected: dict[str, dict[str, dict[str, Any]]] = {}
    for fold_id in fold_specs:
        table = pq.read_table(
            manifest_path,
            filters=[("fold_id", "=", fold_id), ("split", "=", "validation")],
        )
        expected[fold_id] = {
            row["sample_id"]: row for row in table.to_pylist()
        }

    hash_cache: dict[Path, str] = {}

    def file_hash(path: Path) -> str:
        if path not in hash_cache:
            hash_cache[path] = sha256_file(path)
        return hash_cache[path]

    prediction_index = []
    run_rows = []
    episode_rows = []
    stratified_rows = []
    distribution_run_rows = []
    extreme_rows = []
    audit_rows = []
    validation_ids: dict[str, set[str]] = {name: set() for name in catalog}
    maximum_errors = defaultdict(float)
    target_tolerance = float(protocol.evaluation["target_tolerance_N"])

    for model_name, model_spec in catalog.items():
        model_root = project_root / model_spec["artifact_root"]
        distribution_name = str(model_spec["distribution"])
        for fold_id, fold_spec in fold_specs.items():
            expected_rows = expected[fold_id]
            expected_ids = set(expected_rows)
            for seed in model_spec["seeds"]:
                run_root = model_root / fold_id / f"seed_{int(seed)}"
                result = _read_json(run_root / "result.json")
                run_record = _read_json(run_root / "run.json")
                metrics_document = _read_json(run_root / "metrics.json")
                checkpoint = (
                    run_root / "best.pt"
                    if (run_root / "best.pt").is_file()
                    else run_root / "parameters.json"
                )
                variants = ["raw"]
                if bool(model_spec["calibrated_available"]):
                    variants.append("calibrated")
                for variant in variants:
                    filename = (
                        "validation_raw.parquet"
                        if variant == "raw"
                        else "validation_calibrated.parquet"
                    )
                    path = run_root / filename
                    table = pq.read_table(path)
                    failures = []
                    sample_ids = table["sample_id"].to_pylist()
                    if len(sample_ids) != len(set(sample_ids)):
                        failures.append("duplicate_sample_id")
                    if set(sample_ids) != expected_ids:
                        failures.append("validation_sample_set_mismatch")
                    expected_scalars = {
                        "fold_id": fold_id,
                        "model_fold_id": fold_id,
                        "participant": fold_spec["validation_participant"],
                        "split": "validation",
                        "calibrated": variant == "calibrated",
                        "distribution": distribution_name,
                    }
                    for field, value in expected_scalars.items():
                        if set(table[field].to_pylist()) != {value}:
                            failures.append(f"{field}_mismatch")
                    if sample_ids != table["source_id"].to_pylist():
                        failures.append("source_id_mismatch")
                    target = _values(table, "target_force_N")
                    target_delta = np.asarray(
                        [
                            abs(
                                float(target[index])
                                - float(expected_rows[sample_id]["target_force_N"])
                            )
                            for index, sample_id in enumerate(sample_ids)
                        ]
                    )
                    maximum_errors["target_delta_N"] = max(
                        maximum_errors["target_delta_N"], float(target_delta.max())
                    )
                    if np.any(target_delta > target_tolerance):
                        failures.append("target_mismatch")
                    cutoff = np.asarray(table["cutoff_frame"], dtype=np.int64)
                    start = np.asarray(table["target_start_frame"], dtype=np.int64)
                    end = np.asarray(table["target_end_frame"], dtype=np.int64)
                    if np.any(start != cutoff + 1) or np.any(end != cutoff + 9):
                        failures.append("target_horizon_mismatch")

                    prediction = _distribution(table, distribution_name)
                    recomputed = {
                        "crps": prediction.crps(target),
                        "nll": -prediction.log_prob(target),
                        "negative_mass": prediction.cdf(0.0),
                    }
                    for metric, values in recomputed.items():
                        error = float(
                            np.max(np.abs(values - _values(table, metric)))
                        )
                        maximum_errors[f"saved_{metric}_error"] = max(
                            maximum_errors[f"saved_{metric}_error"], error
                        )
                        if error > 1.0e-10:
                            failures.append(f"saved_{metric}_mismatch")
                    median_error = float(
                        np.max(
                            np.abs(
                                np.abs(_values(table, "median_N") - target)
                                - _values(table, "absolute_error")
                            )
                        )
                    )
                    maximum_errors["saved_absolute_error_error"] = max(
                        maximum_errors["saved_absolute_error_error"], median_error
                    )
                    if median_error > 1.0e-10:
                        failures.append("saved_absolute_error_mismatch")

                    episodes = _episode_rows(
                        table,
                        model_name=model_name,
                        fold_id=fold_id,
                        participant=fold_spec["validation_participant"],
                        seed=int(seed),
                        variant=variant,
                    )
                    episode_rows.extend(episodes)
                    aggregate = _run_metrics(metrics_document, variant)
                    run_rows.append(
                        {
                            "model_name": model_name,
                            "display_name": MODEL_DISPLAY_NAMES[model_name],
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": int(seed),
                            "variant": variant,
                            "sample_count": table.num_rows,
                            "episode_count": len(episodes),
                            "episode_macro_crps": float(
                                np.mean([row["crps"] for row in episodes])
                            ),
                            "episode_macro_mae": float(
                                np.mean([row["mae"] for row in episodes])
                            ),
                            **aggregate,
                        }
                    )

                    path_relative = path.relative_to(project_root).as_posix()
                    schema_text = str(table.schema)
                    prediction_index.append(
                        {
                            "release_id": protocol.run["release_id"],
                            "model_name": model_name,
                            "display_name": MODEL_DISPLAY_NAMES[model_name],
                            "model_role": model_spec["role"],
                            "source_protocol": model_spec["source_protocol"],
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": int(seed),
                            "variant": variant,
                            "distribution": distribution_name,
                            "path": path_relative,
                            "sha256": file_hash(path),
                            "bytes": path.stat().st_size,
                            "rows": table.num_rows,
                            "schema_sha256": hashlib.sha256(
                                schema_text.encode("utf-8")
                            ).hexdigest(),
                            "model_id": result["model_id"],
                            "run_id": run_record["run_id"],
                            "code_version": run_record["code_version"],
                            "dataset_version": run_record["dataset_version"],
                            "task_config_hash": run_record["task_config_hash"],
                            "run_record_path": (
                                run_root / "run.json"
                            ).relative_to(project_root).as_posix(),
                            "run_record_sha256": file_hash(run_root / "run.json"),
                            "checkpoint_path": checkpoint.relative_to(
                                project_root
                            ).as_posix(),
                            "checkpoint_sha256": file_hash(checkpoint),
                            "recommended_for_reuse": variant == "raw",
                            "calibration_status": (
                                "raw_primary"
                                if variant == "raw"
                                else "failed_cross_participant_diagnostic_only"
                            ),
                        }
                    )
                    audit_rows.append(
                        {
                            "model_name": model_name,
                            "fold_id": fold_id,
                            "seed": int(seed),
                            "variant": variant,
                            "path": path_relative,
                            "rows": table.num_rows,
                            "failure_codes": failures,
                        }
                    )
                    if failures:
                        continue
                    if variant == "raw":
                        if int(seed) == int(model_spec["seeds"][0]):
                            current = set(sample_ids)
                            if validation_ids[model_name] & current:
                                raise RuntimeError(
                                    f"validation samples repeat across folds: {model_name}"
                                )
                            validation_ids[model_name].update(current)
                        predictive_std = np.sqrt(prediction.variance)
                        diagnostic = {
                            "model_name": model_name,
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": int(seed),
                            "sample_count": table.num_rows,
                            "predictive_std_mean_N": float(predictive_std.mean()),
                            "predictive_std_min_N": float(predictive_std.min()),
                            "predictive_std_max_N": float(predictive_std.max()),
                        }
                        if distribution_name == "gaussian_mixture":
                            weights = np.asarray(
                                table["component_weights"].to_pylist(), dtype=np.float64
                            )
                            scales = np.asarray(
                                table["component_scales_N"].to_pylist(), dtype=np.float64
                            )
                            effective = np.exp(
                                -np.sum(
                                    weights
                                    * np.log(np.maximum(weights, 1.0e-300)),
                                    axis=1,
                                )
                            )
                            diagnostic.update(
                                {
                                    "effective_components_mean": float(effective.mean()),
                                    "dominant_weight_fraction": float(
                                        np.mean(np.max(weights, axis=1) > 0.95)
                                    ),
                                    "component_scale_min_N": float(scales.min()),
                                    "component_scale_max_N": float(scales.max()),
                                }
                            )
                        else:
                            diagnostic.update(
                                {
                                    "effective_components_mean": 1.0,
                                    "dominant_weight_fraction": 1.0,
                                    "component_scale_min_N": float(predictive_std.min()),
                                    "component_scale_max_N": float(predictive_std.max()),
                                }
                            )
                        distribution_run_rows.append(diagnostic)
                        stratified_rows.extend(
                            _stratified_rows(
                                table,
                                model_name=model_name,
                                fold_id=fold_id,
                                participant=fold_spec["validation_participant"],
                                seed=int(seed),
                                predictive_std=predictive_std,
                                sequence_counts=sequence_counts,
                                length_thresholds=(length_low, length_high),
                                uncertainty_bins=int(
                                    protocol.evaluation["uncertainty_bins"]
                                ),
                            )
                        )
                        extreme_count = int(
                            protocol.evaluation["extreme_predictions_per_run"]
                        )
                        indices = np.argsort(_values(table, "nll"))[-extreme_count:][
                            ::-1
                        ]
                        for rank, row_index in enumerate(indices, start=1):
                            extreme_rows.append(
                                {
                                    "model_name": model_name,
                                    "fold_id": fold_id,
                                    "participant": fold_spec[
                                        "validation_participant"
                                    ],
                                    "seed": int(seed),
                                    "rank": rank,
                                    "sample_id": sample_ids[int(row_index)],
                                    "sequence": table["sequence"][
                                        int(row_index)
                                    ].as_py(),
                                    "target_force_N": float(target[int(row_index)]),
                                    "median_N": float(
                                        _values(table, "median_N")[int(row_index)]
                                    ),
                                    "crps": float(
                                        _values(table, "crps")[int(row_index)]
                                    ),
                                    "nll": float(
                                        _values(table, "nll")[int(row_index)]
                                    ),
                                    "negative_mass": float(
                                        _values(table, "negative_mass")[int(row_index)]
                                    ),
                                }
                            )

    failure_count = sum(bool(row["failure_codes"]) for row in audit_rows)
    if failure_count:
        failure_path = output_root / "failure_audit.json"
        _write_json(
            failure_path,
            {"status": "failed", "failure_count": failure_count, "files": audit_rows},
        )
        raise RuntimeError(f"E1.6 provenance audit failed for {failure_count} files")

    fold_rows = _fold_rows(run_rows)
    model_rows = _model_summary(fold_rows, protocol)
    comparison_rows = _comparisons(fold_rows, protocol)
    strata_summary_rows = _stratified_summary(stratified_rows)
    distribution_diagnostics = []
    for model_name in sorted(catalog):
        rows = [row for row in distribution_run_rows if row["model_name"] == model_name]
        distribution_diagnostics.append(
            {
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "run_count": len(rows),
                "effective_components_mean": float(
                    np.mean([row["effective_components_mean"] for row in rows])
                ),
                "dominant_weight_fraction": float(
                    np.mean([row["dominant_weight_fraction"] for row in rows])
                ),
                "component_scale_min_N": float(
                    min(row["component_scale_min_N"] for row in rows)
                ),
                "component_scale_max_N": float(
                    max(row["component_scale_max_N"] for row in rows)
                ),
                "predictive_std_mean_N": float(
                    np.mean([row["predictive_std_mean_N"] for row in rows])
                ),
            }
        )
    provenance = {
        "status": "passed",
        "failure_count": 0,
        "model_count": len(catalog),
        "formal_raw_run_count": sum(
            len(spec["seeds"]) * len(fold_specs) for spec in catalog.values()
        ),
        "prediction_file_count": len(prediction_index),
        "raw_prediction_file_count": sum(
            row["variant"] == "raw" for row in prediction_index
        ),
        "calibrated_diagnostic_file_count": sum(
            row["variant"] == "calibrated" for row in prediction_index
        ),
        "prediction_row_count": int(sum(row["rows"] for row in prediction_index)),
        "unique_validation_samples_per_model": {
            model: len(values) for model, values in validation_ids.items()
        },
        "maximum_errors": dict(maximum_errors),
        "target_tolerance_N": target_tolerance,
        "files": audit_rows,
    }

    outputs = {
        "prediction_index.parquet": pa.Table.from_pylist(prediction_index),
        "run_metrics.parquet": pa.Table.from_pylist(run_rows),
        "episode_metrics.parquet": pa.Table.from_pylist(episode_rows),
        "participant_fold_metrics.parquet": pa.Table.from_pylist(fold_rows),
        "model_summary.parquet": pa.Table.from_pylist(model_rows),
        "paired_comparisons.parquet": pa.Table.from_pylist(comparison_rows),
        "stratified_metrics.parquet": pa.Table.from_pylist(stratified_rows),
        "stratified_summary.parquet": pa.Table.from_pylist(strata_summary_rows),
        "distribution_diagnostics.parquet": pa.Table.from_pylist(
            distribution_diagnostics
        ),
        "extreme_predictions.parquet": pa.Table.from_pylist(extreme_rows),
    }
    for filename, table in outputs.items():
        pq.write_table(table, output_root / filename, compression="zstd")
    _write_json(output_root / "provenance_audit.json", provenance)
    schema_document = {
        "schema_version": "physbelief-e1-prediction-index-v1",
        "columns": [
            {"name": field.name, "type": str(field.type)}
            for field in outputs["prediction_index.parquet"].schema
        ],
        "default_filter": {"variant": "raw", "recommended_for_reuse": True},
        "calibrated_status": "failed_cross_participant_diagnostic_only",
    }
    _write_json(output_root / "prediction_index_schema.json", schema_document)
    report = _markdown_report(
        str(protocol.run["release_id"]),
        model_rows,
        comparison_rows,
        strata_summary_rows,
        distribution_diagnostics,
        provenance,
    )
    reports_root = project_root / "artifacts/E1/e1-protocol-v1/reports"
    reports_root.mkdir(parents=True, exist_ok=True)
    report_path = reports_root / "e1_development_report.md"
    report_path.write_text(report, encoding="utf-8")

    generated = [
        *[output_root / filename for filename in outputs],
        output_root / "provenance_audit.json",
        output_root / "prediction_index_schema.json",
        report_path,
        protocol.config_path,
    ]
    hash_path = output_root / "release_files_sha256.csv"
    with hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "bytes", "sha256"))
        writer.writeheader()
        for path in generated:
            writer.writerow(
                {
                    "path": path.relative_to(project_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    release = {
        "status": "complete",
        "release_id": protocol.run["release_id"],
        "scope": "participant_independent_development_cross_validation",
        "final_test_claim": False,
        "package_version": __version__,
        "code_version_limitation": "git_unavailable_in_current_workspace",
        "dataset_version": protocol.dataset["version"],
        "task_config_hash": protocol.task_config_hash,
        "release_config_hash": protocol.config_hash,
        "primary_variant": "raw",
        "primary_aggregation": protocol.evaluation["primary_aggregation"],
        "models": list(catalog),
        "prediction_index": "prediction_index.parquet",
        "prediction_index_schema": "prediction_index_schema.json",
        "release_file_hashes": "release_files_sha256.csv",
        "development_report": report_path.relative_to(project_root).as_posix(),
        "provenance": {
            key: provenance[key]
            for key in (
                "status",
                "model_count",
                "formal_raw_run_count",
                "prediction_file_count",
                "prediction_row_count",
                "failure_count",
            )
        },
        "sequence_length_thresholds": {
            "short_max_samples": length_low,
            "medium_max_samples": length_high,
        },
    }
    _write_json(output_root / "release_manifest.json", release)
    return release
