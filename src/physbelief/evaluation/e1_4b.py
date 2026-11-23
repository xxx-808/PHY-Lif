"""Matched evaluation for E1.4b Temporal GRU Gaussian and K=3 GMM runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models import GaussianMixtureDistribution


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


def _episode_mean(values: np.ndarray, sequences: list[str]) -> float:
    _, inverse = np.unique(np.asarray(sequences), return_inverse=True)
    counts = np.bincount(inverse)
    return float(np.mean(np.bincount(inverse, weights=values) / counts))


def _load_group(target: np.ndarray) -> np.ndarray:
    return np.where(
        target == 0.0,
        "exact_zero",
        np.where(target <= 1.0, "positive_le_1N", "above_1N"),
    )


def _assert_aligned(gmm: pa.Table, gaussian: pa.Table) -> None:
    for column in (
        "sample_id",
        "participant",
        "sequence",
        "fold_id",
        "split",
        "history_start_frame",
        "history_end_frame",
        "cutoff_frame",
        "target_start_frame",
        "target_end_frame",
    ):
        if gmm[column].to_pylist() != gaussian[column].to_pylist():
            raise RuntimeError(f"GMM/Gaussian prediction alignment failed: {column}")
    np.testing.assert_array_equal(
        _values(gmm, "target_force_N"), _values(gaussian, "target_force_N")
    )


def _identity_failures(
    table: pa.Table,
    *,
    fold_id: str,
    participant: str,
    split: str,
    model_id: str,
) -> list[str]:
    failures: list[str] = []
    sample_ids = table["sample_id"].to_pylist()
    if len(sample_ids) != len(set(sample_ids)):
        failures.append("duplicate_sample_id")
    if sample_ids != table["source_id"].to_pylist():
        failures.append("source_id_mismatch")
    expected = {
        "fold_id": fold_id,
        "model_fold_id": fold_id,
        "participant": participant,
        "split": split,
        "model_id": model_id,
        "distribution": "gaussian_mixture",
        "components": 3,
        "calibrated": False,
    }
    for field, value in expected.items():
        if set(table[field].to_pylist()) != {value}:
            failures.append(f"{field}_mismatch")
    return failures


def _gmm_distribution(table: pa.Table) -> GaussianMixtureDistribution:
    return GaussianMixtureDistribution(
        np.asarray(table["component_weights"].to_pylist(), dtype=np.float64),
        np.asarray(table["component_locations_N"].to_pylist(), dtype=np.float64),
        np.asarray(table["component_scales_N"].to_pylist(), dtype=np.float64),
    )


def summarize_e1_4b(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Audit and compare all matched E1.4b GMM and E1.3 Gaussian predictions."""
    project_root = Path(project_root).resolve()
    if protocol.status != "e1_4b_gmm_protocol_v1_frozen":
        raise ValueError("E1.4b summary requires its frozen protocol")
    artifact_root = project_root / protocol.run["artifact_root"]
    gaussian_root = project_root / protocol.input["gaussian_reference_root"]
    summary_root = artifact_root / "summary"
    summary_root.mkdir(parents=True, exist_ok=True)
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    fold_specs = {row["fold_id"]: row for row in split_document["folds"]}
    seeds = [int(seed) for seed in protocol.run["seeds"]]

    run_rows: list[dict[str, Any]] = []
    load_rows: list[dict[str, Any]] = []
    audit_files: list[dict[str, Any]] = []
    validation_ids: set[str] = set()
    max_crps_error = 0.0
    max_nll_error = 0.0
    max_negative_mass_error = 0.0
    model_name = "temporal_gru_gmm_k3"

    for fold_id, fold_spec in fold_specs.items():
        for seed in seeds:
            run_dir = artifact_root / "models" / model_name / fold_id / f"seed_{seed}"
            reference_dir = gaussian_root / fold_id / f"seed_{seed}"
            result = _read_json(run_dir / "result.json")
            metrics = _read_json(run_dir / "metrics.json")
            reference_metrics = _read_json(reference_dir / "metrics.json")[
                "raw_validation"
            ]
            run_record = _read_json(run_dir / "run.json")
            if (
                result["fold_id"] != fold_id
                or int(result["seed"]) != seed
                or run_record["participant_fold"] != fold_id
                or int(run_record["seed"]) != seed
                or run_record["task_config_hash"] != protocol.task_config_hash
                or run_record["model_configuration"]["sample_limit"] is not None
            ):
                raise RuntimeError(f"formal run identity mismatch: {run_dir}")
            if not metrics["diagnostics"].get("checkpoint_restore_exact", False):
                raise RuntimeError(f"checkpoint restore audit failed: {run_dir}")

            tables: dict[str, pa.Table] = {}
            for split, participant in (
                ("validation", fold_spec["validation_participant"]),
                ("calibration", fold_spec["calibration_participant"]),
            ):
                table = pq.read_table(run_dir / f"{split}_raw.parquet")
                failures = _identity_failures(
                    table,
                    fold_id=fold_id,
                    participant=participant,
                    split=split,
                    model_id=result["model_id"],
                )
                audit_files.append(
                    {
                        "path": str(run_dir / f"{split}_raw.parquet"),
                        "fold_id": fold_id,
                        "seed": seed,
                        "split": split,
                        "rows": table.num_rows,
                        "failure_codes": failures,
                    }
                )
                tables[split] = table

            gmm = tables["validation"]
            gaussian = pq.read_table(reference_dir / "validation_raw.parquet")
            _assert_aligned(gmm, gaussian)
            target = _values(gmm, "target_force_N")
            predictions = _gmm_distribution(gmm)
            max_crps_error = max(
                max_crps_error,
                float(np.max(np.abs(predictions.crps(target) - _values(gmm, "crps")))),
            )
            max_nll_error = max(
                max_nll_error,
                float(np.max(np.abs(-predictions.log_prob(target) - _values(gmm, "nll")))),
            )
            max_negative_mass_error = max(
                max_negative_mass_error,
                float(
                    np.max(
                        np.abs(predictions.cdf(0.0) - _values(gmm, "negative_mass"))
                    )
                ),
            )
            sequences = gmm["sequence"].to_pylist()
            gmm_crps = _values(gmm, "crps")
            gaussian_crps = _values(gaussian, "crps")
            gmm_mae = _values(gmm, "absolute_error")
            gaussian_mae = _values(gaussian, "absolute_error")
            gmm_episode_crps = _episode_mean(gmm_crps, sequences)
            gaussian_episode_crps = _episode_mean(gaussian_crps, sequences)
            raw_metrics = metrics["raw_validation"]
            diagnostics = metrics["diagnostics"]
            run_rows.append(
                {
                    "fold_id": fold_id,
                    "participant": fold_spec["validation_participant"],
                    "seed": seed,
                    "sample_count": gmm.num_rows,
                    "episode_count": len(set(sequences)),
                    "best_epoch": int(result["best_epoch"]),
                    "elapsed_seconds": float(result["elapsed_seconds"]),
                    "gmm_sample_micro_crps": float(gmm_crps.mean()),
                    "gaussian_sample_micro_crps": float(gaussian_crps.mean()),
                    "gmm_episode_macro_crps": gmm_episode_crps,
                    "gaussian_episode_macro_crps": gaussian_episode_crps,
                    "gmm_minus_gaussian_episode_crps": (
                        gmm_episode_crps - gaussian_episode_crps
                    ),
                    "gmm_episode_macro_mae": _episode_mean(gmm_mae, sequences),
                    "gaussian_episode_macro_mae": _episode_mean(gaussian_mae, sequences),
                    "gmm_negative_mass": float(_values(gmm, "negative_mass").mean()),
                    "gaussian_negative_mass": float(
                        _values(gaussian, "negative_mass").mean()
                    ),
                    "gmm_coverage_0_5": float(raw_metrics["coverage_0.5"]),
                    "gmm_coverage_0_8": float(raw_metrics["coverage_0.8"]),
                    "gmm_coverage_0_9": float(raw_metrics["coverage_0.9"]),
                    "gmm_width_0_8_N": float(raw_metrics["mean_interval_width_0.8"]),
                    "gmm_nll": float(raw_metrics["mean_nll"]),
                    "gaussian_coverage_0_5": float(reference_metrics["coverage_0.5"]),
                    "gaussian_coverage_0_8": float(reference_metrics["coverage_0.8"]),
                    "gaussian_coverage_0_9": float(reference_metrics["coverage_0.9"]),
                    "gaussian_width_0_8_N": float(
                        reference_metrics["mean_interval_width_0.8"]
                    ),
                    "gaussian_nll": float(reference_metrics["mean_nll"]),
                    "mean_effective_components": float(
                        diagnostics["mean_effective_components"]
                    ),
                    "dominant_weight_gt_0_95_fraction": float(
                        diagnostics["dominant_weight_gt_0_95_fraction"]
                    ),
                    "component_scale_min_N": float(diagnostics["component_scale_min_N"]),
                    "component_scale_max_N": float(diagnostics["component_scale_max_N"]),
                }
            )
            groups = _load_group(target)
            for group in ("exact_zero", "positive_le_1N", "above_1N"):
                mask = groups == group
                for family, scores, errors, negative_mass in (
                    (
                        "temporal_gru_gmm_k3",
                        gmm_crps,
                        gmm_mae,
                        _values(gmm, "negative_mass"),
                    ),
                    (
                        "temporal_gru_gaussian",
                        gaussian_crps,
                        gaussian_mae,
                        _values(gaussian, "negative_mass"),
                    ),
                ):
                    load_rows.append(
                        {
                            "model_name": family,
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": seed,
                            "load_group": group,
                            "count": int(mask.sum()),
                            "fraction": float(mask.mean()),
                            "crps": float(scores[mask].mean()),
                            "mae": float(errors[mask].mean()),
                            "negative_mass": float(negative_mass[mask].mean()),
                        }
                    )

            current_ids = set(gmm["sample_id"].to_pylist())
            if seed == seeds[0]:
                if validation_ids & current_ids:
                    raise RuntimeError("physical validation samples repeat across folds")
                validation_ids.update(current_ids)

    failures = sum(bool(row["failure_codes"]) for row in audit_files)
    if failures:
        raise RuntimeError(f"E1.4b provenance audit failed for {failures} files")

    fold_rows: list[dict[str, Any]] = []
    for fold_id, fold_spec in fold_specs.items():
        rows = [row for row in run_rows if row["fold_id"] == fold_id]
        fold_row: dict[str, Any] = {
            "fold_id": fold_id,
            "participant": fold_spec["validation_participant"],
            "seed_count": len(rows),
        }
        numeric_fields = [
            key for key, value in rows[0].items() if isinstance(value, (float, int))
        ]
        for field in numeric_fields:
            if field in {"seed", "sample_count", "episode_count"}:
                continue
            values = np.asarray([row[field] for row in rows], dtype=np.float64)
            fold_row[field] = float(values.mean())
            fold_row[f"{field}_seed_std"] = float(values.std(ddof=1))
        fold_rows.append(fold_row)

    comparison = np.asarray(
        [row["gmm_minus_gaussian_episode_crps"] for row in fold_rows],
        dtype=np.float64,
    )
    lopo_rows = []
    for omitted in fold_rows:
        kept = [
            row["gmm_minus_gaussian_episode_crps"]
            for row in fold_rows
            if row["fold_id"] != omitted["fold_id"]
        ]
        lopo_rows.append(
            {
                "omitted_fold_id": omitted["fold_id"],
                "omitted_participant": omitted["participant"],
                "remaining_fold_mean_gmm_minus_gaussian_episode_crps": float(
                    np.mean(kept)
                ),
            }
        )

    load_summary: dict[str, Any] = {}
    for group in ("exact_zero", "positive_le_1N", "above_1N"):
        family_values: dict[str, list[float]] = {}
        for family in ("temporal_gru_gaussian", "temporal_gru_gmm_k3"):
            by_fold = []
            for fold_id in fold_specs:
                values = [
                    row["crps"]
                    for row in load_rows
                    if row["fold_id"] == fold_id
                    and row["load_group"] == group
                    and row["model_name"] == family
                ]
                by_fold.append(float(np.mean(values)))
            family_values[family] = by_fold
        difference = np.asarray(family_values["temporal_gru_gmm_k3"]) - np.asarray(
            family_values["temporal_gru_gaussian"]
        )
        load_summary[group] = {
            "gaussian_crps_fold_macro_mean": float(
                np.mean(family_values["temporal_gru_gaussian"])
            ),
            "gmm_crps_fold_macro_mean": float(
                np.mean(family_values["temporal_gru_gmm_k3"])
            ),
            "gmm_minus_gaussian_crps_fold_macro_mean": float(difference.mean()),
            "gmm_wins": int(np.sum(difference < 0.0)),
        }

    gmm_fold_scores = np.asarray(
        [row["gmm_episode_macro_crps"] for row in fold_rows], dtype=np.float64
    )
    gaussian_fold_scores = np.asarray(
        [row["gaussian_episode_macro_crps"] for row in fold_rows], dtype=np.float64
    )
    provenance = {
        "status": "passed",
        "formal_run_count": len(run_rows),
        "prediction_file_count": len(audit_files),
        "prediction_row_count": int(sum(row["rows"] for row in audit_files)),
        "unique_validation_sample_count": len(validation_ids),
        "failure_count": failures,
        "maximum_saved_crps_absolute_error": max_crps_error,
        "maximum_saved_nll_absolute_error": max_nll_error,
        "maximum_saved_negative_mass_absolute_error": max_negative_mass_error,
        "files": audit_files,
    }
    pq.write_table(pa.Table.from_pylist(run_rows), summary_root / "run_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(fold_rows), summary_root / "fold_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(load_rows), summary_root / "load_group_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(lopo_rows), summary_root / "lopo_comparison.parquet")
    _write_json(summary_root / "provenance_audit.json", provenance)
    summary = {
        "status": "complete",
        "scope": "E1.4b_matched_development_cross_validation",
        "final_test_claim": False,
        "primary_aggregation": "episode_macro_then_seed_mean_then_participant_fold_macro",
        "calibration": "none_raw_primary",
        "formal_run_count": len(run_rows),
        "gaussian_reference": {
            "episode_macro_crps_fold_macro_mean": float(gaussian_fold_scores.mean()),
            "episode_macro_crps_fold_std": float(gaussian_fold_scores.std(ddof=1)),
        },
        "gmm_k3": {
            "episode_macro_crps_fold_macro_mean": float(gmm_fold_scores.mean()),
            "episode_macro_crps_fold_std": float(gmm_fold_scores.std(ddof=1)),
            "mean_negative_mass": float(
                np.mean([row["gmm_negative_mass"] for row in fold_rows])
            ),
            "coverage_0_5_fold_macro_mean": float(
                np.mean([row["gmm_coverage_0_5"] for row in fold_rows])
            ),
            "coverage_0_8_fold_macro_mean": float(
                np.mean([row["gmm_coverage_0_8"] for row in fold_rows])
            ),
            "coverage_0_9_fold_macro_mean": float(
                np.mean([row["gmm_coverage_0_9"] for row in fold_rows])
            ),
            "width_0_8_N_fold_macro_mean": float(
                np.mean([row["gmm_width_0_8_N"] for row in fold_rows])
            ),
            "nll_fold_macro_mean": float(
                np.mean([row["gmm_nll"] for row in fold_rows])
            ),
            "mean_effective_components": float(
                np.mean([row["mean_effective_components"] for row in run_rows])
            ),
            "maximum_dominant_weight_gt_0_95_fraction": float(
                np.max(
                    [row["dominant_weight_gt_0_95_fraction"] for row in run_rows]
                )
            ),
            "runs_with_gt_5pct_dominant_weight": int(
                np.sum(
                    np.asarray(
                        [
                            row["dominant_weight_gt_0_95_fraction"]
                            for row in run_rows
                        ]
                    )
                    > 0.05
                )
            ),
            "minimum_component_scale_N": float(
                np.min([row["component_scale_min_N"] for row in run_rows])
            ),
            "maximum_component_scale_N": float(
                np.max([row["component_scale_max_N"] for row in run_rows])
            ),
        },
        "gaussian_diagnostics": {
            "mean_negative_mass": float(
                np.mean([row["gaussian_negative_mass"] for row in fold_rows])
            ),
            "coverage_0_5_fold_macro_mean": float(
                np.mean([row["gaussian_coverage_0_5"] for row in fold_rows])
            ),
            "coverage_0_8_fold_macro_mean": float(
                np.mean([row["gaussian_coverage_0_8"] for row in fold_rows])
            ),
            "coverage_0_9_fold_macro_mean": float(
                np.mean([row["gaussian_coverage_0_9"] for row in fold_rows])
            ),
            "width_0_8_N_fold_macro_mean": float(
                np.mean([row["gaussian_width_0_8_N"] for row in fold_rows])
            ),
            "nll_fold_macro_mean": float(
                np.mean([row["gaussian_nll"] for row in fold_rows])
            ),
        },
        "matched_comparison": {
            "gmm_minus_gaussian_episode_crps_by_fold": {
                row["fold_id"]: row["gmm_minus_gaussian_episode_crps"]
                for row in fold_rows
            },
            "fold_macro_mean_difference": float(comparison.mean()),
            "fold_std_difference": float(comparison.std(ddof=1)),
            "gmm_wins": int(np.sum(comparison < 0.0)),
            "fold_count": len(comparison),
            "lopo_minimum_difference": float(
                min(
                    row["remaining_fold_mean_gmm_minus_gaussian_episode_crps"]
                    for row in lopo_rows
                )
            ),
            "lopo_maximum_difference": float(
                max(
                    row["remaining_fold_mean_gmm_minus_gaussian_episode_crps"]
                    for row in lopo_rows
                )
            ),
        },
        "load_groups": load_summary,
        "provenance_audit": {
            key: provenance[key]
            for key in (
                "status",
                "prediction_file_count",
                "prediction_row_count",
                "unique_validation_sample_count",
                "failure_count",
                "maximum_saved_crps_absolute_error",
                "maximum_saved_nll_absolute_error",
                "maximum_saved_negative_mass_absolute_error",
            )
        },
    }
    _write_json(summary_root / "e1_4b_summary.json", summary)
    return summary
