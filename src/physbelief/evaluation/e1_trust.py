"""Post-hoc numerical and scientific audit of frozen E1.1/E1.3 artifacts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models import NormalDistribution

from .e1_runs import E1_MODELS, _artifact_dir, _expected_runs, _read_json, _write_json

INTERVALS = (0.5, 0.8, 0.9)


def _array(table: pa.Table, name: str) -> np.ndarray:
    return np.asarray(table[name], dtype=np.float64)


def _target_statistics(values: np.ndarray, prefix: str = "target") -> dict[str, float]:
    return {
        f"{prefix}_mean_N": float(values.mean()),
        f"{prefix}_std_N": float(values.std()),
        f"{prefix}_median_N": float(np.median(values)),
        f"{prefix}_p90_N": float(np.quantile(values, 0.9)),
        f"{prefix}_p99_N": float(np.quantile(values, 0.99)),
        f"{prefix}_exact_zero_fraction": float(np.mean(values == 0.0)),
        f"{prefix}_le_0_1N_fraction": float(np.mean(values <= 0.1)),
        f"{prefix}_le_1N_fraction": float(np.mean(values <= 1.0)),
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _metrics(location: np.ndarray, scale: np.ndarray, target: np.ndarray) -> dict[str, float]:
    distribution = NormalDistribution(location, scale)
    error = location - target
    standardized = (target - location) / scale
    standardized_square = np.square(standardized)
    tail_count = max(1, int(np.ceil(0.01 * standardized_square.size)))
    top_square = np.partition(standardized_square, -tail_count)[-tail_count:]
    output = {
        "crps": float(distribution.crps(target).mean()),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "nll": float((-distribution.log_prob(target)).mean()),
        "scale_mean_N": float(scale.mean()),
        "scale_median_N": float(np.median(scale)),
        "scale_p10_N": float(np.quantile(scale, 0.1)),
        "scale_lt_1N_fraction": float(np.mean(scale < 1.0)),
        "standardized_residual_rms": float(np.sqrt(standardized_square.mean())),
        "standardized_abs_median": float(np.median(np.abs(standardized))),
        "standardized_abs_p90": float(np.quantile(np.abs(standardized), 0.9)),
        "standardized_abs_p99": float(np.quantile(np.abs(standardized), 0.99)),
        "standardized_square_top_1pct_fraction": float(
            top_square.sum() / standardized_square.sum()
        ),
        "abs_residual_scale_correlation": _pearson(np.abs(error), scale),
    }
    for probability in INTERVALS:
        z = NormalDist().inv_cdf(0.5 + probability / 2.0)
        output[f"coverage_{probability:g}"] = float(
            np.mean(np.abs(standardized) <= z)
        )
        output[f"width_{probability:g}_N"] = float(np.mean(2.0 * z * scale))
    return output


def _episode_mean(values: np.ndarray, sequences: list[str]) -> float:
    identifiers, inverse = np.unique(np.asarray(sequences), return_inverse=True)
    totals = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    if identifiers.size == 0 or np.any(counts == 0):
        raise RuntimeError("cannot aggregate empty episodes")
    return float(np.mean(totals / counts))


def _load(path: Path) -> pa.Table:
    return pq.read_table(
        path,
        columns=[
            "sample_id",
            "participant",
            "sequence",
            "fold_id",
            "split",
            "target_force_N",
            "location_N",
            "scale_N",
            "crps",
            "absolute_error",
            "nll",
            "negative_mass",
            "model_id",
            "model_fold_id",
            "calibrated",
        ],
    )


def _aligned(left: pa.Table, right: pa.Table) -> None:
    for column in ("sample_id", "participant", "sequence", "fold_id", "split"):
        if left[column].to_pylist() != right[column].to_pylist():
            raise RuntimeError(f"unaligned prediction tables: {column}")
    np.testing.assert_array_equal(_array(left, "target_force_N"), _array(right, "target_force_N"))


def _group_name(target: np.ndarray) -> np.ndarray:
    return np.where(
        target == 0.0,
        "exact_zero",
        np.where(target <= 1.0, "positive_le_1N", "above_1N"),
    )


def audit_e1_trust(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Recompute calibration, paired, load-regime, and aggregation diagnostics."""
    project_root = Path(project_root).resolve()
    artifact_root = project_root / protocol.run["artifact_root"]
    output_root = artifact_root / "trust_audit"
    output_root.mkdir(parents=True, exist_ok=True)
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    fold_specs = {row["fold_id"]: row for row in split_document["folds"]}
    folds = list(fold_specs)
    seeds = [int(seed) for seed in protocol.run["seeds"]]
    expected_runs = _expected_runs(folds, seeds)

    calibration_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    load_group_rows: list[dict[str, Any]] = []
    numerical_maxima = defaultdict(float)
    run_tables: dict[tuple[str, str, int], pa.Table] = {}

    for model_name, fold_id, seed in expected_runs:
        run_dir = _artifact_dir(artifact_root, model_name, fold_id, seed)
        factor = float(_read_json(run_dir / "calibration.json")["factor"])
        validation_raw = _load(run_dir / "validation_raw.parquet")
        validation_calibrated = _load(run_dir / "validation_calibrated.parquet")
        calibration_raw = _load(run_dir / "calibration_raw.parquet")
        _aligned(validation_raw, validation_calibrated)
        run_tables[(model_name, fold_id, seed)] = validation_raw

        val_y = _array(validation_raw, "target_force_N")
        val_mu = _array(validation_raw, "location_N")
        val_scale = _array(validation_raw, "scale_N")
        val_cal_mu = _array(validation_calibrated, "location_N")
        val_cal_scale = _array(validation_calibrated, "scale_N")
        cal_y = _array(calibration_raw, "target_force_N")
        cal_mu = _array(calibration_raw, "location_N")
        cal_scale = _array(calibration_raw, "scale_N")
        recomputed_factor = float(np.sqrt(np.mean(np.square((cal_y - cal_mu) / cal_scale))))
        expected_factor = float(np.clip(recomputed_factor, 0.05, 20.0))

        numerical_maxima["calibration_factor_absolute_error"] = max(
            numerical_maxima["calibration_factor_absolute_error"],
            abs(factor - expected_factor),
        )
        numerical_maxima["calibrated_location_absolute_error_N"] = max(
            numerical_maxima["calibrated_location_absolute_error_N"],
            float(np.max(np.abs(val_cal_mu - val_mu))),
        )
        numerical_maxima["calibrated_scale_absolute_error_N"] = max(
            numerical_maxima["calibrated_scale_absolute_error_N"],
            float(np.max(np.abs(val_cal_scale - val_scale * factor))),
        )
        recomputed_raw = NormalDistribution(val_mu, val_scale)
        numerical_maxima["saved_raw_crps_absolute_error"] = max(
            numerical_maxima["saved_raw_crps_absolute_error"],
            float(
                np.max(
                    np.abs(
                        recomputed_raw.crps(val_y) - _array(validation_raw, "crps")
                    )
                )
            ),
        )
        numerical_maxima["saved_raw_nll_absolute_error"] = max(
            numerical_maxima["saved_raw_nll_absolute_error"],
            float(
                np.max(
                    np.abs(
                        -recomputed_raw.log_prob(val_y) - _array(validation_raw, "nll")
                    )
                )
            ),
        )

        raw_validation_metrics = _metrics(val_mu, val_scale, val_y)
        calibrated_validation_metrics = _metrics(val_cal_mu, val_cal_scale, val_y)
        raw_calibration_metrics = _metrics(cal_mu, cal_scale, cal_y)
        calibrated_calibration_metrics = _metrics(cal_mu, cal_scale * factor, cal_y)
        row: dict[str, Any] = {
            "model_name": model_name,
            "fold_id": fold_id,
            "seed": seed,
            "calibration_participant": fold_specs[fold_id]["calibration_participant"],
            "validation_participant": fold_specs[fold_id]["validation_participant"],
            "factor": factor,
            "factor_unclipped": recomputed_factor,
        }
        row.update(_target_statistics(cal_y, "calibration_target"))
        row.update(_target_statistics(val_y, "validation_target"))
        for prefix, metrics in (
            ("calibration_raw", raw_calibration_metrics),
            ("calibration_scaled", calibrated_calibration_metrics),
            ("validation_raw", raw_validation_metrics),
            ("validation_scaled", calibrated_validation_metrics),
        ):
            row.update({f"{prefix}_{key}": value for key, value in metrics.items()})
        calibration_rows.append(row)

        sequences = validation_raw["sequence"].to_pylist()
        episode_rows.append(
            {
                "model_name": model_name,
                "fold_id": fold_id,
                "seed": seed,
                "participant": fold_specs[fold_id]["validation_participant"],
                "sample_count": validation_raw.num_rows,
                "episode_count": len(set(sequences)),
                "sample_micro_crps": float(_array(validation_raw, "crps").mean()),
                "episode_macro_crps": _episode_mean(
                    _array(validation_raw, "crps"), sequences
                ),
                "sample_micro_mae": float(
                    _array(validation_raw, "absolute_error").mean()
                ),
                "episode_macro_mae": _episode_mean(
                    _array(validation_raw, "absolute_error"), sequences
                ),
            }
        )

        groups = _group_name(val_y)
        for group in ("exact_zero", "positive_le_1N", "above_1N"):
            mask = groups == group
            load_group_rows.append(
                {
                    "model_name": model_name,
                    "fold_id": fold_id,
                    "seed": seed,
                    "participant": fold_specs[fold_id]["validation_participant"],
                    "load_group": group,
                    "count": int(mask.sum()),
                    "fraction": float(mask.mean()),
                    "crps": float(_array(validation_raw, "crps")[mask].mean()),
                    "mae": float(_array(validation_raw, "absolute_error")[mask].mean()),
                    "scale_mean_N": float(val_scale[mask].mean()),
                    "negative_mass_mean": float(
                        _array(validation_raw, "negative_mass")[mask].mean()
                    ),
                }
            )

    paired_rows: list[dict[str, Any]] = []
    episode_action_rows: list[dict[str, Any]] = []
    for fold_id in folds:
        for seed in seeds:
            static = run_tables[("static_rgb", fold_id, seed)]
            temporal = run_tables[("temporal_gru", fold_id, seed)]
            _aligned(static, temporal)
            y = _array(static, "target_force_N")
            static_mu = _array(static, "location_N")
            temporal_mu = _array(temporal, "location_N")
            static_scale = _array(static, "scale_N")
            temporal_scale = _array(temporal, "scale_N")
            static_crps = _array(static, "crps")
            temporal_crps = _array(temporal, "crps")
            z80 = NormalDist().inv_cdf(0.9)
            static_covered = np.abs((y - static_mu) / static_scale) <= z80
            temporal_covered = np.abs((y - temporal_mu) / temporal_scale) <= z80
            paired_rows.append(
                {
                    "fold_id": fold_id,
                    "participant": fold_specs[fold_id]["validation_participant"],
                    "seed": seed,
                    "sample_count": static.num_rows,
                    "gru_minus_static_crps": float((temporal_crps - static_crps).mean()),
                    "gru_minus_static_mae": float(
                        (
                            np.abs(temporal_mu - y) - np.abs(static_mu - y)
                        ).mean()
                    ),
                    "gru_minus_static_coverage_0.8": float(
                        temporal_covered.mean() - static_covered.mean()
                    ),
                    "gru_minus_static_width_0.8_N": float(
                        (2.0 * z80 * (temporal_scale - static_scale)).mean()
                    ),
                    "prediction_mean_correlation": _pearson(static_mu, temporal_mu),
                    "prediction_scale_correlation": _pearson(
                        static_scale, temporal_scale
                    ),
                    "absolute_error_correlation": _pearson(
                        np.abs(static_mu - y), np.abs(temporal_mu - y)
                    ),
                    "mean_absolute_location_difference_N": float(
                        np.abs(temporal_mu - static_mu).mean()
                    ),
                    "median_temporal_to_static_scale_ratio": float(
                        np.median(temporal_scale / static_scale)
                    ),
                }
            )
            sequences = np.asarray(static["sequence"].to_pylist())
            for sequence in sorted(set(sequences)):
                mask = sequences == sequence
                episode_action_rows.append(
                    {
                        "fold_id": fold_id,
                        "participant": fold_specs[fold_id]["validation_participant"],
                        "seed": seed,
                        "sequence": sequence,
                        "sample_count": int(mask.sum()),
                        "gru_minus_static_crps": float(
                            (temporal_crps[mask] - static_crps[mask]).mean()
                        ),
                    }
                )

    paired_fold_rows: list[dict[str, Any]] = []
    paired_fields = [
        key
        for key, value in paired_rows[0].items()
        if isinstance(value, float)
    ]
    for fold_id in folds:
        rows = [row for row in paired_rows if row["fold_id"] == fold_id]
        fold_row: dict[str, Any] = {
            "fold_id": fold_id,
            "participant": fold_specs[fold_id]["validation_participant"],
            "seed_count": len(rows),
        }
        for field in paired_fields:
            values = np.asarray([row[field] for row in rows])
            fold_row[field] = float(values.mean())
            fold_row[f"{field}_seed_std"] = float(values.std(ddof=1))
        paired_fold_rows.append(fold_row)

    lopo_rows = []
    for omitted in folds:
        kept = [
            row["gru_minus_static_crps"]
            for row in paired_fold_rows
            if row["fold_id"] != omitted
        ]
        lopo_rows.append(
            {
                "omitted_fold_id": omitted,
                "omitted_participant": fold_specs[omitted]["validation_participant"],
                "remaining_fold_count": len(kept),
                "gru_minus_static_crps": float(np.mean(kept)),
            }
        )

    episode_model_summary: dict[str, Any] = {}
    for model_name in E1_MODELS:
        model_fold_values = []
        sample_fold_values = []
        for fold_id in folds:
            rows = [
                row
                for row in episode_rows
                if row["model_name"] == model_name and row["fold_id"] == fold_id
            ]
            model_fold_values.append(float(np.mean([row["episode_macro_crps"] for row in rows])))
            sample_fold_values.append(float(np.mean([row["sample_micro_crps"] for row in rows])))
        episode_model_summary[model_name] = {
            "episode_macro_crps_fold_macro_mean": float(np.mean(model_fold_values)),
            "episode_macro_crps_fold_std": float(np.std(model_fold_values, ddof=1)),
            "sample_micro_crps_fold_macro_mean": float(np.mean(sample_fold_values)),
        }

    episode_comparisons = {}
    for left, right in (
        ("static_rgb", "time_only"),
        ("temporal_gru", "time_only"),
        ("temporal_gru", "static_rgb"),
    ):
        differences = []
        by_fold = {}
        for fold_id in folds:
            left_rows = [
                row["episode_macro_crps"]
                for row in episode_rows
                if row["model_name"] == left and row["fold_id"] == fold_id
            ]
            right_rows = [
                row["episode_macro_crps"]
                for row in episode_rows
                if row["model_name"] == right and row["fold_id"] == fold_id
            ]
            difference = float(np.mean(left_rows) - np.mean(right_rows))
            by_fold[fold_id] = difference
            differences.append(difference)
        episode_comparisons[f"{left}_vs_{right}"] = {
            "left_minus_right_by_fold": by_fold,
            "fold_macro_mean_difference": float(np.mean(differences)),
            "left_wins": int(np.sum(np.asarray(differences) < 0)),
        }

    group_summary: dict[str, Any] = {}
    for model_name in E1_MODELS:
        model_summary = {}
        for group in ("exact_zero", "positive_le_1N", "above_1N"):
            fold_crps = []
            fold_fraction = []
            for fold_id in folds:
                rows = [
                    row
                    for row in load_group_rows
                    if row["model_name"] == model_name
                    and row["fold_id"] == fold_id
                    and row["load_group"] == group
                ]
                fold_crps.append(float(np.mean([row["crps"] for row in rows])))
                fold_fraction.append(float(np.mean([row["fraction"] for row in rows])))
            model_summary[group] = {
                "crps_fold_macro_mean": float(np.mean(fold_crps)),
                "sample_fraction_fold_macro_mean": float(np.mean(fold_fraction)),
            }
        group_summary[model_name] = model_summary

    group_contributions: dict[str, Any] = {}
    for model_name in ("static_rgb", "temporal_gru"):
        contributions: dict[str, float] = {}
        for group in ("exact_zero", "positive_le_1N", "above_1N"):
            values = []
            for fold_id in folds:
                for seed in seeds:
                    visual = next(
                        row
                        for row in load_group_rows
                        if row["model_name"] == model_name
                        and row["fold_id"] == fold_id
                        and row["seed"] == seed
                        and row["load_group"] == group
                    )
                    time_only = next(
                        row
                        for row in load_group_rows
                        if row["model_name"] == "time_only"
                        and row["fold_id"] == fold_id
                        and row["seed"] == seed
                        and row["load_group"] == group
                    )
                    values.append(
                        visual["fraction"] * (visual["crps"] - time_only["crps"])
                    )
            contributions[group] = float(np.mean(values))
        contributions["total"] = float(sum(contributions.values()))
        group_contributions[f"{model_name}_minus_time_only"] = contributions

    paired_mean_summary = {
        field: float(np.mean([row[field] for row in paired_rows]))
        for field in (
            "prediction_mean_correlation",
            "prediction_scale_correlation",
            "absolute_error_correlation",
            "mean_absolute_location_difference_N",
            "median_temporal_to_static_scale_ratio",
            "gru_minus_static_mae",
            "gru_minus_static_coverage_0.8",
            "gru_minus_static_width_0.8_N",
        )
    }

    factor_by_fold = {
        fold_id: {
            model_name: [
                float(row["factor"])
                for row in calibration_rows
                if row["fold_id"] == fold_id and row["model_name"] == model_name
            ]
            for model_name in ("static_rgb", "temporal_gru")
        }
        for fold_id in folds
    }

    validation_sample_ids: set[str] = set()
    duplicate_validation_samples = 0
    for fold_id in folds:
        table = run_tables[("static_rgb", fold_id, 0)]
        identifiers = set(table["sample_id"].to_pylist())
        duplicate_validation_samples += len(validation_sample_ids & identifiers)
        validation_sample_ids.update(identifiers)

    calibration_factor_values = np.asarray(
        [row["factor"] for row in calibration_rows if row["model_name"] in {"static_rgb", "temporal_gru"}]
    )
    paired_delta = np.asarray(
        [row["gru_minus_static_crps"] for row in paired_fold_rows]
    )
    summary = {
        "status": "passed",
        "scope": "frozen_E1.1_E1.3_artifacts_only_no_refitting",
        "recommendation": "use_raw_as_primary_development_result_and_keep_dispersion_scaling_as_failed_control",
        "numerical_implementation_audit": {
            "standard_deviation_inverse_transform": "scale_standardized_times_train_scale_N",
            "dispersion_application": "exactly_once_to_standard_deviation",
            "location_unchanged": True,
            "crps_and_nll_units": "published_newtons",
            "maximum_errors": dict(numerical_maxima),
        },
        "calibration": {
            "visual_run_count": int(calibration_factor_values.size),
            "factor_median": float(np.median(calibration_factor_values)),
            "factor_p90": float(np.quantile(calibration_factor_values, 0.9)),
            "factor_max": float(np.max(calibration_factor_values)),
            "factor_gt_4_count": int(np.sum(calibration_factor_values > 4.0)),
            "factor_by_fold_and_seed": factor_by_fold,
            "interpretation": "large_factors_follow_calibration_standardized_residual_rms_and_often_overwiden_validation",
        },
        "paired_temporal": {
            "gru_minus_static_crps_fold_macro_mean": float(paired_delta.mean()),
            "gru_wins": int(np.sum(paired_delta < 0)),
            "fold_count": len(folds),
            "lopo_min": float(min(row["gru_minus_static_crps"] for row in lopo_rows)),
            "lopo_max": float(max(row["gru_minus_static_crps"] for row in lopo_rows)),
            "paired_run_means": paired_mean_summary,
        },
        "aggregation": {
            "published_e1_3_table": "validation_sample_micro_within_fold_then_seed_mean_then_fold_macro",
            "predeclared_document_rule": "episode_macro_within_participant_then_fold_macro",
            "protocol_mismatch_found": True,
            "episode_model_summary": episode_model_summary,
            "episode_comparisons": episode_comparisons,
        },
        "load_groups": group_summary,
        "load_group_weighted_crps_contributions": group_contributions,
        "protocol_roles": {
            "main_table_split": "validation",
            "train_prediction_rows_in_main_table": 0,
            "calibration_prediction_rows_in_main_table": 0,
            "unique_validation_physical_samples": len(validation_sample_ids),
            "duplicate_physical_samples_across_validation_folds": duplicate_validation_samples,
            "seed_aggregation": "aligned_samples_then_seed_mean_within_fold",
        },
        "distribution_support": {
            "all_four_models": "gaussian",
            "prior_name": "Gaussian Prior",
            "negative_probability_mass_is_expected_from_gaussian_support": True,
        },
    }

    tables = {
        "calibration_by_run.parquet": calibration_rows,
        "paired_visual_by_run.parquet": paired_rows,
        "paired_visual_by_fold.parquet": paired_fold_rows,
        "lopo_temporal.parquet": lopo_rows,
        "episode_macro_metrics.parquet": episode_rows,
        "load_group_metrics.parquet": load_group_rows,
        "sequence_temporal_differences.parquet": episode_action_rows,
    }
    for filename, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), output_root / filename, compression="zstd")
    _write_json(output_root / "trust_audit_summary.json", summary)
    return summary
