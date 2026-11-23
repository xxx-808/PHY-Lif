"""Unified provenance audit and paired evaluation for the three E1.5 models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models import NormalDistribution

NEW_MODELS = (
    "adapted_temporal_gru_gaussian",
    "temporal_transformer",
    "visual_rkn",
)
REFERENCE_KEYS = (
    "static_gaussian",
    "gru_gaussian",
    "gru_gmm_k3",
    "time_only",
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


def _episode_mean(values: np.ndarray, sequences: list[str]) -> float:
    _, inverse = np.unique(np.asarray(sequences), return_inverse=True)
    counts = np.bincount(inverse)
    return float(np.mean(np.bincount(inverse, weights=values) / counts))


def _assert_aligned(left: pa.Table, right: pa.Table) -> float:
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
        if left[column].to_pylist() != right[column].to_pylist():
            raise RuntimeError(f"E1.5 paired prediction alignment failed: {column}")
    target_delta = np.abs(
        _values(left, "target_force_N") - _values(right, "target_force_N")
    )
    maximum = float(target_delta.max())
    if maximum > 1.0e-5:
        raise RuntimeError(
            f"E1.5 paired target alignment exceeds precision tolerance: {maximum}"
        )
    return maximum


def _group(target: np.ndarray) -> np.ndarray:
    return np.where(
        target == 0.0,
        "exact_zero",
        np.where(target <= 1.0, "positive_le_1N", "above_1N"),
    )


def normalize_adapted_prediction_targets(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Normalize an early E1.5a target-column precision mismatch, atomically."""
    project_root = Path(project_root).resolve()
    artifact_root = project_root / protocol.run["artifact_root"]
    reference_root = project_root / protocol.input["references"]["gru_gaussian"]
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    max_target_delta = 0.0
    max_score_error = 0.0
    changed_rows = 0
    files = []
    for fold in split_document["folds"]:
        fold_id = fold["fold_id"]
        for seed in protocol.run["seeds"]:
            for split in ("validation", "calibration"):
                path = (
                    artifact_root
                    / "models/adapted_temporal_gru_gaussian"
                    / fold_id
                    / f"seed_{seed}"
                    / f"{split}_raw.parquet"
                )
                reference_path = (
                    reference_root
                    / fold_id
                    / f"seed_{seed}"
                    / f"{split}_raw.parquet"
                )
                table = pq.read_table(path)
                reference = pq.read_table(reference_path)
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
                    if table[column].to_pylist() != reference[column].to_pylist():
                        raise RuntimeError(f"cannot normalize misaligned file: {path}")
                target = _values(table, "target_force_N")
                normalized = _values(reference, "target_force_N")
                delta = np.abs(target - normalized)
                maximum = float(delta.max())
                if maximum > 1.0e-5:
                    raise RuntimeError(
                        f"target precision delta exceeds safe bound: {path}: {maximum}"
                    )
                prediction = NormalDistribution(
                    _values(table, "location_N"), _values(table, "scale_N")
                )
                score_error = max(
                    float(np.max(np.abs(prediction.crps(normalized) - _values(table, "crps")))),
                    float(
                        np.max(
                            np.abs(-prediction.log_prob(normalized) - _values(table, "nll"))
                        )
                    ),
                )
                if score_error > 1.0e-10:
                    raise RuntimeError(f"saved scores do not use normalized targets: {path}")
                changed = int(np.sum(delta != 0.0))
                if changed:
                    target_index = table.schema.get_field_index("target_force_N")
                    table = table.set_column(
                        target_index,
                        "target_force_N",
                        reference["target_force_N"],
                    )
                    temporary = path.with_suffix(path.suffix + ".precision.tmp")
                    pq.write_table(table, temporary, compression="zstd")
                    temporary.replace(path)
                max_target_delta = max(max_target_delta, maximum)
                max_score_error = max(max_score_error, score_error)
                changed_rows += changed
                files.append(
                    {
                        "path": str(path),
                        "rows": table.num_rows,
                        "changed_rows": changed,
                        "maximum_target_delta_N": maximum,
                        "maximum_score_error": score_error,
                    }
                )
    result = {
        "status": "complete",
        "reason": "normalize_manifest_float64_metadata_to_float32_training_target",
        "model_scores_changed": False,
        "file_count": len(files),
        "changed_rows": changed_rows,
        "maximum_target_delta_N": max_target_delta,
        "maximum_score_error_before_rewrite": max_score_error,
        "files": files,
    }
    output = artifact_root / "summary/e1_5a/target_precision_normalization.json"
    _write_json(output, result)
    return result


def summarize_e1_5(
    project_root: str | Path,
    protocol: ExperimentProtocol,
    *,
    models: tuple[str, ...] = NEW_MODELS,
    summary_id: str = "e1_5",
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    if protocol.status != "e1_5_protocol_v1_frozen":
        raise ValueError("E1.5 summary requires the frozen protocol")
    artifact_root = project_root / protocol.run["artifact_root"]
    summary_root = artifact_root / "summary"
    if summary_id != "e1_5":
        summary_root = summary_root / summary_id
    summary_root.mkdir(parents=True, exist_ok=True)
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    fold_specs = {row["fold_id"]: row for row in split_document["folds"]}
    seeds = [int(seed) for seed in protocol.run["seeds"]]
    references = {
        name: project_root / protocol.input["references"][name]
        for name in REFERENCE_KEYS
    }

    run_rows: list[dict[str, Any]] = []
    load_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    audit_files: list[dict[str, Any]] = []
    if not models or not set(models).issubset(NEW_MODELS):
        raise ValueError(f"invalid E1.5 model selection: {models}")
    validation_ids: dict[str, set[str]] = {model: set() for model in models}
    max_crps_error = 0.0
    max_nll_error = 0.0
    max_negative_mass_error = 0.0
    max_reference_target_delta = 0.0
    for model_name in models:
        for fold_id, fold_spec in fold_specs.items():
            for seed in seeds:
                run_dir = (
                    artifact_root / "models" / model_name / fold_id / f"seed_{seed}"
                )
                result = _read_json(run_dir / "result.json")
                metrics = _read_json(run_dir / "metrics.json")
                record = _read_json(run_dir / "run.json")
                if (
                    result["model_name"] != model_name
                    or result["fold_id"] != fold_id
                    or int(result["seed"]) != seed
                    or record["participant_fold"] != fold_id
                    or int(record["seed"]) != seed
                    or record["task_config_hash"] != protocol.task_config_hash
                    or record["model_configuration"]["sample_limit"] is not None
                    or not metrics["diagnostics"]["checkpoint_restore_exact"]
                ):
                    raise RuntimeError(f"E1.5 formal run identity failed: {run_dir}")
                tables: dict[str, pa.Table] = {}
                for split, participant in (
                    ("validation", fold_spec["validation_participant"]),
                    ("calibration", fold_spec["calibration_participant"]),
                ):
                    path = run_dir / f"{split}_raw.parquet"
                    table = pq.read_table(path)
                    failures = []
                    expected = {
                        "participant": participant,
                        "fold_id": fold_id,
                        "model_fold_id": fold_id,
                        "split": split,
                        "model_id": result["model_id"],
                        "distribution": "gaussian",
                        "calibrated": False,
                    }
                    for field, value in expected.items():
                        if set(table[field].to_pylist()) != {value}:
                            failures.append(f"{field}_mismatch")
                    sample_ids = table["sample_id"].to_pylist()
                    if len(sample_ids) != len(set(sample_ids)):
                        failures.append("duplicate_sample_id")
                    if sample_ids != table["source_id"].to_pylist():
                        failures.append("source_id_mismatch")
                    audit_files.append(
                        {
                            "path": str(path),
                            "model_name": model_name,
                            "fold_id": fold_id,
                            "seed": seed,
                            "split": split,
                            "rows": table.num_rows,
                            "failure_codes": failures,
                        }
                    )
                    tables[split] = table
                table = tables["validation"]
                target = _values(table, "target_force_N")
                prediction = NormalDistribution(
                    _values(table, "location_N"), _values(table, "scale_N")
                )
                max_crps_error = max(
                    max_crps_error,
                    float(np.max(np.abs(prediction.crps(target) - _values(table, "crps")))),
                )
                max_nll_error = max(
                    max_nll_error,
                    float(np.max(np.abs(-prediction.log_prob(target) - _values(table, "nll")))),
                )
                max_negative_mass_error = max(
                    max_negative_mass_error,
                    float(
                        np.max(
                            np.abs(prediction.cdf(0.0) - _values(table, "negative_mass"))
                        )
                    ),
                )
                sequences = table["sequence"].to_pylist()
                raw = metrics["raw_validation"]
                row = {
                    "model_name": model_name,
                    "fold_id": fold_id,
                    "participant": fold_spec["validation_participant"],
                    "seed": seed,
                    "sample_count": table.num_rows,
                    "episode_count": len(set(sequences)),
                    "best_epoch": int(result["best_epoch"]),
                    "elapsed_seconds": float(result["elapsed_seconds"]),
                    "peak_cuda_allocated_bytes": int(result["peak_cuda_allocated_bytes"]),
                    "peak_cuda_reserved_bytes": int(result["peak_cuda_reserved_bytes"]),
                    "episode_macro_crps": _episode_mean(_values(table, "crps"), sequences),
                    "episode_macro_mae": _episode_mean(
                        _values(table, "absolute_error"), sequences
                    ),
                    "sample_micro_crps": float(_values(table, "crps").mean()),
                    "negative_mass": float(_values(table, "negative_mass").mean()),
                    "coverage_0_5": float(raw["coverage_0.5"]),
                    "coverage_0_8": float(raw["coverage_0.8"]),
                    "coverage_0_9": float(raw["coverage_0.9"]),
                    "width_0_8_N": float(raw["mean_interval_width_0.8"]),
                    "interval_score_0_8": float(raw["interval_score_0.8"]),
                    "nll": float(raw["mean_nll"]),
                }
                if model_name == "adapted_temporal_gru_gaussian":
                    row["encoded_frame_count"] = int(result["encoded_frame_count"])
                    row["optimizer_steps"] = int(result["optimizer_steps"])
                run_rows.append(row)
                groups = _group(target)
                for group in ("exact_zero", "positive_le_1N", "above_1N"):
                    mask = groups == group
                    load_rows.append(
                        {
                            "model_name": model_name,
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": seed,
                            "load_group": group,
                            "count": int(mask.sum()),
                            "fraction": float(mask.mean()),
                            "crps": float(_values(table, "crps")[mask].mean()),
                            "mae": float(_values(table, "absolute_error")[mask].mean()),
                            "negative_mass": float(
                                _values(table, "negative_mass")[mask].mean()
                            ),
                        }
                    )
                if seed == seeds[0]:
                    current = set(table["sample_id"].to_pylist())
                    if validation_ids[model_name] & current:
                        raise RuntimeError("validation samples repeat across E1.5 folds")
                    validation_ids[model_name].update(current)
                for reference_name, reference_root in references.items():
                    reference = pq.read_table(
                        reference_root / fold_id / f"seed_{seed}" / "validation_raw.parquet"
                    )
                    max_reference_target_delta = max(
                        max_reference_target_delta,
                        _assert_aligned(table, reference),
                    )
                    paired_rows.append(
                        {
                            "model_name": model_name,
                            "reference_name": reference_name,
                            "fold_id": fold_id,
                            "participant": fold_spec["validation_participant"],
                            "seed": seed,
                            "new_episode_macro_crps": row["episode_macro_crps"],
                            "reference_episode_macro_crps": _episode_mean(
                                _values(reference, "crps"), sequences
                            ),
                            "new_minus_reference_episode_crps": (
                                row["episode_macro_crps"]
                                - _episode_mean(_values(reference, "crps"), sequences)
                            ),
                        }
                    )

    failure_count = sum(bool(row["failure_codes"]) for row in audit_files)
    if failure_count:
        raise RuntimeError(f"E1.5 provenance audit failed for {failure_count} files")
    fold_rows: list[dict[str, Any]] = []
    for model_name in models:
        for fold_id, fold_spec in fold_specs.items():
            selected = [
                row
                for row in run_rows
                if row["model_name"] == model_name and row["fold_id"] == fold_id
            ]
            fold_rows.append(
                {
                    "model_name": model_name,
                    "fold_id": fold_id,
                    "participant": fold_spec["validation_participant"],
                    "seed_count": len(selected),
                    **{
                        key: float(np.mean([row[key] for row in selected]))
                        for key in (
                            "episode_macro_crps",
                            "episode_macro_mae",
                            "negative_mass",
                            "coverage_0_5",
                            "coverage_0_8",
                            "coverage_0_9",
                            "width_0_8_N",
                            "interval_score_0_8",
                            "nll",
                            "elapsed_seconds",
                            "peak_cuda_allocated_bytes",
                            "peak_cuda_reserved_bytes",
                        )
                    },
                }
            )
    paired_fold_rows = []
    for model_name in models:
        for reference_name in REFERENCE_KEYS:
            for fold_id, fold_spec in fold_specs.items():
                selected = [
                    row
                    for row in paired_rows
                    if row["model_name"] == model_name
                    and row["reference_name"] == reference_name
                    and row["fold_id"] == fold_id
                ]
                differences = np.asarray(
                    [row["new_minus_reference_episode_crps"] for row in selected]
                )
                paired_fold_rows.append(
                    {
                        "model_name": model_name,
                        "reference_name": reference_name,
                        "fold_id": fold_id,
                        "participant": fold_spec["validation_participant"],
                        "seed_count": differences.size,
                        "new_episode_macro_crps": float(
                            np.mean([row["new_episode_macro_crps"] for row in selected])
                        ),
                        "reference_episode_macro_crps": float(
                            np.mean(
                                [row["reference_episode_macro_crps"] for row in selected]
                            )
                        ),
                        "new_minus_reference_episode_crps": float(differences.mean()),
                        "difference_seed_std": float(differences.std(ddof=1)),
                    }
                )
    lopo_rows = []
    for model_name in models:
        for reference_name in REFERENCE_KEYS:
            relevant = [
                row
                for row in paired_fold_rows
                if row["model_name"] == model_name
                and row["reference_name"] == reference_name
            ]
            for omitted in relevant:
                kept = [
                    row["new_minus_reference_episode_crps"]
                    for row in relevant
                    if row["fold_id"] != omitted["fold_id"]
                ]
                lopo_rows.append(
                    {
                        "model_name": model_name,
                        "reference_name": reference_name,
                        "omitted_fold_id": omitted["fold_id"],
                        "omitted_participant": omitted["participant"],
                        "remaining_fold_mean_difference": float(np.mean(kept)),
                    }
                )

    provenance = {
        "status": "passed",
        "formal_run_count": len(run_rows),
        "prediction_file_count": len(audit_files),
        "prediction_row_count": int(sum(row["rows"] for row in audit_files)),
        "unique_validation_sample_count_per_model": {
            key: len(value) for key, value in validation_ids.items()
        },
        "failure_count": failure_count,
        "maximum_saved_crps_absolute_error": max_crps_error,
        "maximum_saved_nll_absolute_error": max_nll_error,
        "maximum_saved_negative_mass_absolute_error": max_negative_mass_error,
        "maximum_paired_reference_target_delta_N": max_reference_target_delta,
        "files": audit_files,
    }
    pq.write_table(pa.Table.from_pylist(run_rows), summary_root / "run_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(fold_rows), summary_root / "fold_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(load_rows), summary_root / "load_group_metrics.parquet")
    pq.write_table(
        pa.Table.from_pylist(paired_fold_rows), summary_root / "paired_fold_metrics.parquet"
    )
    pq.write_table(pa.Table.from_pylist(lopo_rows), summary_root / "lopo_comparison.parquet")
    _write_json(summary_root / "provenance_audit.json", provenance)

    model_summary = {}
    for model_name in models:
        folds = [row for row in fold_rows if row["model_name"] == model_name]
        load_summary = {}
        for group in ("exact_zero", "positive_le_1N", "above_1N"):
            by_fold = []
            for fold_id in fold_specs:
                by_fold.append(
                    float(
                        np.mean(
                            [
                                row["crps"]
                                for row in load_rows
                                if row["model_name"] == model_name
                                and row["fold_id"] == fold_id
                                and row["load_group"] == group
                            ]
                        )
                    )
                )
            load_summary[group] = float(np.mean(by_fold))
        comparisons = {}
        for reference_name in REFERENCE_KEYS:
            selected = [
                row
                for row in paired_fold_rows
                if row["model_name"] == model_name
                and row["reference_name"] == reference_name
            ]
            differences = np.asarray(
                [row["new_minus_reference_episode_crps"] for row in selected]
            )
            lopo = [
                row["remaining_fold_mean_difference"]
                for row in lopo_rows
                if row["model_name"] == model_name
                and row["reference_name"] == reference_name
            ]
            comparisons[reference_name] = {
                "fold_macro_mean_difference": float(differences.mean()),
                "fold_std_difference": float(differences.std(ddof=1)),
                "new_model_wins": int(np.sum(differences < 0.0)),
                "fold_count": differences.size,
                "lopo_minimum_difference": float(min(lopo)),
                "lopo_maximum_difference": float(max(lopo)),
            }
        model_summary[model_name] = {
            "episode_macro_crps_fold_macro_mean": float(
                np.mean([row["episode_macro_crps"] for row in folds])
            ),
            "episode_macro_crps_fold_std": float(
                np.std([row["episode_macro_crps"] for row in folds], ddof=1)
            ),
            "episode_macro_mae_fold_macro_mean": float(
                np.mean([row["episode_macro_mae"] for row in folds])
            ),
            "coverage_0_5_fold_macro_mean": float(
                np.mean([row["coverage_0_5"] for row in folds])
            ),
            "coverage_0_8_fold_macro_mean": float(
                np.mean([row["coverage_0_8"] for row in folds])
            ),
            "coverage_0_9_fold_macro_mean": float(
                np.mean([row["coverage_0_9"] for row in folds])
            ),
            "width_0_8_N_fold_macro_mean": float(
                np.mean([row["width_0_8_N"] for row in folds])
            ),
            "interval_score_0_8_fold_macro_mean": float(
                np.mean([row["interval_score_0_8"] for row in folds])
            ),
            "negative_mass_fold_macro_mean": float(
                np.mean([row["negative_mass"] for row in folds])
            ),
            "nll_fold_macro_mean": float(np.mean([row["nll"] for row in folds])),
            "total_gpu_hours": float(
                np.sum(
                    [
                        row["elapsed_seconds"]
                        for row in run_rows
                        if row["model_name"] == model_name
                    ]
                )
                / 3600.0
            ),
            "maximum_peak_cuda_reserved_bytes": int(
                max(
                    row["peak_cuda_reserved_bytes"]
                    for row in run_rows
                    if row["model_name"] == model_name
                )
            ),
            "load_group_crps": load_summary,
            "paired_comparisons": comparisons,
        }
    summary = {
        "status": "complete",
        "scope": "E1.5_development_cross_validation",
        "final_test_claim": False,
        "protocol_status": protocol.status,
        "primary_aggregation": protocol.evaluation["aggregation"],
        "calibration": "none_raw_primary",
        "formal_run_count": len(run_rows),
        "models": model_summary,
        "provenance_audit": {
            key: provenance[key]
            for key in (
                "status",
                "prediction_file_count",
                "prediction_row_count",
                "unique_validation_sample_count_per_model",
                "failure_count",
                "maximum_saved_crps_absolute_error",
                "maximum_saved_nll_absolute_error",
                "maximum_saved_negative_mass_absolute_error",
                "maximum_paired_reference_target_delta_N",
            )
        },
    }
    _write_json(summary_root / f"{summary_id}_summary.json", summary)
    return summary


def audit_e1_5a_results(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Audit frozen E1.5a predictions, paired references, and run stability."""
    project_root = Path(project_root).resolve()
    artifact_root = project_root / protocol.run["artifact_root"]
    summary_root = artifact_root / "summary/e1_5a"
    summary = summarize_e1_5(
        project_root,
        protocol,
        models=("adapted_temporal_gru_gaussian",),
        summary_id="e1_5a",
    )
    fold_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    folds = {row["fold_id"]: row for row in fold_document["folds"]}
    seeds = [int(seed) for seed in protocol.run["seeds"]]
    references = {
        name: project_root / protocol.input["references"][name]
        for name in REFERENCE_KEYS
    }
    model_root = artifact_root / "models/adapted_temporal_gru_gaussian"

    run_diagnostics = []
    for fold_id in folds:
        for seed in seeds:
            run_root = model_root / fold_id / f"seed_{seed}"
            metrics = _read_json(run_root / "metrics.json")
            result = _read_json(run_root / "result.json")
            history = _read_json(run_root / "training_history.json")["epochs"]
            best_epoch = int(metrics["best_epoch"])
            best_history = next(row for row in history if int(row["epoch"]) == best_epoch)
            diagnostics = metrics["diagnostics"]
            finite_history = all(
                np.isfinite(float(row[key]))
                for row in history
                for key in (
                    "train_standardized_constant_free_nll",
                    "train_standardized_nll",
                    "validation_crps",
                )
            )
            run_diagnostics.append(
                {
                    "fold_id": fold_id,
                    "participant": folds[fold_id]["validation_participant"],
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "epochs_executed": len(history),
                    "stop_reason": (
                        "early_stopping"
                        if len(history) < int(protocol.training["max_epochs"])
                        else "maximum_epoch_budget"
                    ),
                    "best_history_validation_crps": float(
                        best_history["validation_crps"]
                    ),
                    "restored_validation_crps": float(result["validation_crps_raw"]),
                    "history_finite": finite_history,
                    "backbone_gradient_norm": float(
                        diagnostics["first_backbone_gradient_norm"]
                    ),
                    "predictor_gradient_norm": float(
                        diagnostics["first_predictor_gradient_norm"]
                    ),
                    "trainable_backbone_parameter_count": int(
                        diagnostics["trainable_backbone_parameter_count"]
                    ),
                    "checkpoint_restore_exact": bool(
                        diagnostics["checkpoint_restore_exact"]
                    ),
                    "prediction_finite": bool(diagnostics["finite"]),
                    "calibration_used_for_selection": bool(
                        metrics["calibration_was_used_for_selection"]
                    ),
                }
            )

    comparisons: dict[str, Any] = {}
    for reference_name, reference_root in references.items():
        fold_rows = []
        for fold_id, fold_spec in folds.items():
            seed_rows = []
            for seed in seeds:
                adapted = pq.read_table(
                    model_root / fold_id / f"seed_{seed}" / "validation_raw.parquet"
                )
                reference = pq.read_table(
                    reference_root / fold_id / f"seed_{seed}" / "validation_raw.parquet"
                )
                _assert_aligned(adapted, reference)
                sequences = adapted["sequence"].to_pylist()
                target = _values(adapted, "target_force_N")
                high = target > 1.0
                seed_rows.append(
                    {
                        "adapted_crps": _episode_mean(
                            _values(adapted, "crps"), sequences
                        ),
                        "reference_crps": _episode_mean(
                            _values(reference, "crps"), sequences
                        ),
                        "adapted_mae": _episode_mean(
                            _values(adapted, "absolute_error"), sequences
                        ),
                        "reference_mae": _episode_mean(
                            _values(reference, "absolute_error"), sequences
                        ),
                        "adapted_high_load_crps": float(
                            _values(adapted, "crps")[high].mean()
                        ),
                        "reference_high_load_crps": float(
                            _values(reference, "crps")[high].mean()
                        ),
                    }
                )
            adapted_crps = float(np.mean([row["adapted_crps"] for row in seed_rows]))
            reference_crps = float(
                np.mean([row["reference_crps"] for row in seed_rows])
            )
            differences = np.asarray(
                [
                    row["adapted_crps"] - row["reference_crps"]
                    for row in seed_rows
                ]
            )
            adapted_high = float(
                np.mean([row["adapted_high_load_crps"] for row in seed_rows])
            )
            reference_high = float(
                np.mean([row["reference_high_load_crps"] for row in seed_rows])
            )
            fold_rows.append(
                {
                    "fold_id": fold_id,
                    "participant": fold_spec["validation_participant"],
                    "adapted_crps": adapted_crps,
                    "reference_crps": reference_crps,
                    "crps_difference": adapted_crps - reference_crps,
                    "crps_difference_seed_sd": float(differences.std(ddof=1)),
                    "adapted_mae": float(
                        np.mean([row["adapted_mae"] for row in seed_rows])
                    ),
                    "reference_mae": float(
                        np.mean([row["reference_mae"] for row in seed_rows])
                    ),
                    "mae_difference": float(
                        np.mean(
                            [
                                row["adapted_mae"] - row["reference_mae"]
                                for row in seed_rows
                            ]
                        )
                    ),
                    "adapted_high_load_crps": adapted_high,
                    "reference_high_load_crps": reference_high,
                    "high_load_crps_difference": adapted_high - reference_high,
                }
            )
        crps_differences = np.asarray(
            [row["crps_difference"] for row in fold_rows]
        )
        high_differences = np.asarray(
            [row["high_load_crps_difference"] for row in fold_rows]
        )
        lopo = [
            float(
                np.mean(
                    [
                        row["crps_difference"]
                        for row in fold_rows
                        if row["fold_id"] != omitted["fold_id"]
                    ]
                )
            )
            for omitted in fold_rows
        ]
        comparisons[reference_name] = {
            "mechanism_comparison": reference_name == "gru_gaussian",
            "participant_rows": fold_rows,
            "fold_macro_crps_difference": float(crps_differences.mean()),
            "crps_winning_folds": int(np.sum(crps_differences < 0.0)),
            "lopo_minimum_crps_difference": min(lopo),
            "lopo_maximum_crps_difference": max(lopo),
            "fold_macro_mae_difference": float(
                np.mean([row["mae_difference"] for row in fold_rows])
            ),
            "fold_macro_high_load_crps_difference": float(
                high_differences.mean()
            ),
            "high_load_winning_folds": int(np.sum(high_differences < 0.0)),
        }

    best_epochs = np.asarray([row["best_epoch"] for row in run_diagnostics])
    executed_epochs = np.asarray(
        [row["epochs_executed"] for row in run_diagnostics]
    )
    backbone_gradients = np.asarray(
        [row["backbone_gradient_norm"] for row in run_diagnostics]
    )
    predictor_gradients = np.asarray(
        [row["predictor_gradient_norm"] for row in run_diagnostics]
    )
    checkpoint_selection_errors = np.asarray(
        [
            abs(
                row["best_history_validation_crps"]
                - row["restored_validation_crps"]
            )
            for row in run_diagnostics
        ]
    )
    direct = comparisons["gru_gaussian"]
    scenario = (
        "A_overall_and_high_load_stable_improvement"
        if direct["crps_winning_folds"] == len(folds)
        and direct["high_load_winning_folds"] == len(folds)
        else (
            "B_overall_only_improvement"
            if direct["crps_winning_folds"] == len(folds)
            else "C_no_stable_overall_improvement"
        )
    )
    checks = {
        "all_21_runs_present": len(run_diagnostics) == len(folds) * len(seeds),
        "all_histories_finite": all(row["history_finite"] for row in run_diagnostics),
        "all_backbone_gradients_positive": bool(np.all(backbone_gradients > 0.0)),
        "all_predictor_gradients_positive": bool(np.all(predictor_gradients > 0.0)),
        "all_checkpoints_restore_exact": all(
            row["checkpoint_restore_exact"] for row in run_diagnostics
        ),
        "all_predictions_finite": all(
            row["prediction_finite"] for row in run_diagnostics
        ),
        "calibration_never_selected_model": not any(
            row["calibration_used_for_selection"] for row in run_diagnostics
        ),
        "trainable_backbone_count_constant": len(
            {row["trainable_backbone_parameter_count"] for row in run_diagnostics}
        )
        == 1,
        "selected_checkpoint_matches_history": bool(
            np.all(checkpoint_selection_errors <= 1.0e-10)
        ),
        "early_stopping_patience_respected": all(
            row["stop_reason"] != "early_stopping"
            or row["epochs_executed"] - row["best_epoch"]
            >= int(protocol.training["early_stopping_patience"])
            for row in run_diagnostics
        ),
    }
    result = {
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "frozen_E1_5a_validation_prediction_evaluation",
        "retraining_performed": False,
        "final_test_claim": False,
        "outcome_scenario": scenario,
        "primary_metrics": summary["models"]["adapted_temporal_gru_gaussian"],
        "comparisons": comparisons,
        "run_stability": {
            "run_count": len(run_diagnostics),
            "best_epoch_minimum": int(best_epochs.min()),
            "best_epoch_median": float(np.median(best_epochs)),
            "best_epoch_maximum": int(best_epochs.max()),
            "best_epoch_at_maximum_budget_count": int(
                np.sum(best_epochs == int(protocol.training["max_epochs"]))
            ),
            "early_stopping_run_count": int(
                np.sum(executed_epochs < int(protocol.training["max_epochs"]))
            ),
            "maximum_budget_run_count": int(
                np.sum(executed_epochs == int(protocol.training["max_epochs"]))
            ),
            "maximum_checkpoint_selection_crps_error": float(
                checkpoint_selection_errors.max()
            ),
            "backbone_gradient_norm": {
                "minimum": float(backbone_gradients.min()),
                "median": float(np.median(backbone_gradients)),
                "maximum": float(backbone_gradients.max()),
            },
            "predictor_gradient_norm": {
                "minimum": float(predictor_gradients.min()),
                "median": float(np.median(predictor_gradients)),
                "maximum": float(predictor_gradients.max()),
            },
            "runs": run_diagnostics,
        },
        "checks": checks,
    }
    _write_json(summary_root / "e1_5a_result_audit.json", result)
    return result
