"""Audit and aggregate frozen E1 baseline and visual prediction artifacts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.experiments.protocols import ExperimentProtocol

E1_MODELS = ("prior", "time_only", "static_rgb", "temporal_gru")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _expected_runs(
    folds: list[str], seeds: list[int]
) -> list[tuple[str, str, int]]:
    runs: list[tuple[str, str, int]] = []
    for fold_id in folds:
        runs.append(("prior", fold_id, 0))
        for model_name in E1_MODELS[1:]:
            runs.extend((model_name, fold_id, seed) for seed in seeds)
    return runs


def _artifact_dir(
    artifact_root: Path, model_name: str, fold_id: str, seed: int
) -> Path:
    return artifact_root / "models" / model_name / fold_id / f"seed_{seed}"


def _prediction_identity_audit(
    path: Path,
    *,
    expected_ids: set[str],
    expected_fold: str,
    expected_participant: str,
    expected_model_id: str,
    expected_calibrated: bool,
) -> dict[str, Any]:
    columns = [
        "sample_id",
        "source_id",
        "fold_id",
        "split",
        "participant",
        "model_fold_id",
        "model_id",
        "calibrated",
        "location_N",
        "scale_N",
        "cutoff_frame",
        "target_start_frame",
        "target_end_frame",
    ]
    table = pq.read_table(path, columns=columns)
    sample_ids = table["sample_id"].to_pylist()
    actual_ids = set(sample_ids)
    failures: list[str] = []
    if len(actual_ids) != table.num_rows:
        failures.append("duplicate_sample_id")
    if actual_ids != expected_ids:
        failures.append("sample_set_mismatch")
    if sample_ids != table["source_id"].to_pylist():
        failures.append("source_id_mismatch")
    expected_scalar_fields = {
        "fold_id": expected_fold,
        "split": "validation" if "validation" in path.name else "calibration",
        "participant": expected_participant,
        "model_fold_id": expected_fold,
        "model_id": expected_model_id,
        "calibrated": expected_calibrated,
    }
    for column, expected in expected_scalar_fields.items():
        if set(table[column].to_pylist()) != {expected}:
            failures.append(f"{column}_mismatch")
    location = np.asarray(table["location_N"], dtype=np.float64)
    scale = np.asarray(table["scale_N"], dtype=np.float64)
    if not np.isfinite(location).all():
        failures.append("nonfinite_location")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        failures.append("invalid_scale")
    cutoff = np.asarray(table["cutoff_frame"], dtype=np.int64)
    target_start = np.asarray(table["target_start_frame"], dtype=np.int64)
    target_end = np.asarray(table["target_end_frame"], dtype=np.int64)
    if np.any(target_start != cutoff + 1) or np.any(target_end != cutoff + 9):
        failures.append("target_horizon_mismatch")
    return {
        "path": str(path),
        "rows": table.num_rows,
        "failure_codes": failures,
    }


def summarize_e1_runs(
    project_root: str | Path, protocol: ExperimentProtocol
) -> dict[str, Any]:
    """Validate all formal E1.1/E1.3 runs and write fold-macro summaries."""
    project_root = Path(project_root).resolve()
    artifact_root = project_root / protocol.run["artifact_root"]
    summary_root = artifact_root / "summary"
    summary_root.mkdir(parents=True, exist_ok=True)
    split_document = _read_json(project_root / "02_benchmark_samples/splits.json")
    fold_specs = {row["fold_id"]: row for row in split_document["folds"]}
    folds = list(fold_specs)
    seeds = [int(value) for value in protocol.run["seeds"]]
    expected = _expected_runs(folds, seeds)

    manifest_path = project_root / "02_benchmark_samples/forecast_manifest.parquet"
    expected_samples: dict[tuple[str, str], set[str]] = {}
    for fold_id in folds:
        for split in ("validation", "calibration"):
            table = pq.read_table(
                manifest_path,
                columns=["sample_id"],
                filters=[("fold_id", "=", fold_id), ("split", "=", split)],
            )
            expected_samples[(fold_id, split)] = set(table["sample_id"].to_pylist())

    run_rows: list[dict[str, Any]] = []
    audit_entries: list[dict[str, Any]] = []
    for model_name, fold_id, seed in expected:
        run_dir = _artifact_dir(artifact_root, model_name, fold_id, seed)
        result = _read_json(run_dir / "result.json")
        metrics = _read_json(run_dir / "metrics.json")
        calibration = _read_json(run_dir / "calibration.json")
        run_record = _read_json(run_dir / "run.json")
        model_id = result["model_id"]
        if (
            result["model_name"] != model_name
            or result["fold_id"] != fold_id
            or int(result["seed"]) != seed
            or run_record["participant_fold"] != fold_id
            or int(run_record["seed"]) != seed
        ):
            raise RuntimeError(f"run identity mismatch: {run_dir}")
        row: dict[str, Any] = {
            "model_name": model_name,
            "model_id": model_id,
            "fold_id": fold_id,
            "seed": seed,
            "best_epoch": result["best_epoch"],
            "calibration_factor": float(calibration["factor"]),
            "elapsed_seconds": float(result["elapsed_seconds"]),
        }
        for prefix, values in (
            ("raw", metrics["raw_validation"]),
            ("calibrated", metrics["calibrated_validation"]),
        ):
            row.update({f"{prefix}_{key}": float(value) for key, value in values.items()})
        diagnostics = metrics.get("diagnostics", {})
        if model_name in {"static_rgb", "temporal_gru"}:
            if not diagnostics.get("checkpoint_restore_exact", False):
                raise RuntimeError(f"checkpoint restore audit failed: {run_dir}")
            if not diagnostics.get("finite", False):
                raise RuntimeError(f"non-finite visual prediction: {run_dir}")
            if float(diagnostics["raw_scale_N"]["std"]) <= 0:
                raise RuntimeError(f"input-independent visual scale: {run_dir}")
        row["repeat_last_crps"] = diagnostics.get("temporal_repeat_last", {}).get("crps")
        row["reverse_crps"] = diagnostics.get("temporal_reverse", {}).get("crps")
        run_rows.append(row)

        fold_spec = fold_specs[fold_id]
        file_specs = (
            (
                "validation_raw.parquet",
                "validation",
                fold_spec["validation_participant"],
                False,
            ),
            (
                "validation_calibrated.parquet",
                "validation",
                fold_spec["validation_participant"],
                True,
            ),
            (
                "calibration_raw.parquet",
                "calibration",
                fold_spec["calibration_participant"],
                False,
            ),
        )
        for filename, split, participant, calibrated in file_specs:
            audit_entries.append(
                _prediction_identity_audit(
                    run_dir / filename,
                    expected_ids=expected_samples[(fold_id, split)],
                    expected_fold=fold_id,
                    expected_participant=participant,
                    expected_model_id=model_id,
                    expected_calibrated=calibrated,
                )
            )

    failure_count = sum(bool(entry["failure_codes"]) for entry in audit_entries)
    if failure_count:
        raise RuntimeError(f"E1 prediction provenance audit failed for {failure_count} files")

    numeric_metrics = sorted(
        key
        for key, value in run_rows[0].items()
        if key.startswith(("raw_", "calibrated_")) and isinstance(value, float)
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["model_name"], row["fold_id"])].append(row)
    fold_rows: list[dict[str, Any]] = []
    for (model_name, fold_id), rows in sorted(grouped.items()):
        fold_row: dict[str, Any] = {
            "model_name": model_name,
            "fold_id": fold_id,
            "seed_count": len(rows),
        }
        for metric in numeric_metrics:
            fold_row[metric] = float(np.mean([row[metric] for row in rows]))
        fold_rows.append(fold_row)

    macro: dict[str, Any] = {}
    for model_name in E1_MODELS:
        rows = [row for row in fold_rows if row["model_name"] == model_name]
        model_summary: dict[str, Any] = {"fold_count": len(rows)}
        for metric in numeric_metrics:
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            model_summary[f"{metric}_fold_macro_mean"] = float(values.mean())
            model_summary[f"{metric}_fold_std"] = float(values.std(ddof=1))
        macro[model_name] = model_summary

    fold_lookup = {
        (row["model_name"], row["fold_id"]): row for row in fold_rows
    }
    comparisons: dict[str, Any] = {}
    for left, right in (
        ("static_rgb", "prior"),
        ("static_rgb", "time_only"),
        ("temporal_gru", "static_rgb"),
        ("temporal_gru", "time_only"),
    ):
        comparison: dict[str, Any] = {}
        for variant in ("raw", "calibrated"):
            differences = {
                fold_id: float(
                    fold_lookup[(left, fold_id)][f"{variant}_crps"]
                    - fold_lookup[(right, fold_id)][f"{variant}_crps"]
                )
                for fold_id in folds
            }
            values = np.asarray(list(differences.values()), dtype=np.float64)
            comparison[variant] = {
                "left_minus_right_crps_by_fold": differences,
                "fold_macro_mean_difference": float(values.mean()),
                "fold_std_difference": float(values.std(ddof=1)),
                "left_wins": int(np.sum(values < 0)),
                "fold_count": len(folds),
            }
        comparisons[f"{left}_vs_{right}"] = comparison

    temporal_diagnostics: dict[str, Any] = {}
    temporal_rows = [row for row in run_rows if row["model_name"] == "temporal_gru"]
    for name, key in (("repeat_last", "repeat_last_crps"), ("reverse", "reverse_crps")):
        by_fold = {
            fold_id: float(
                np.mean([float(row[key]) for row in temporal_rows if row["fold_id"] == fold_id])
            )
            for fold_id in folds
        }
        raw_by_fold = {
            fold_id: fold_lookup[("temporal_gru", fold_id)]["raw_crps"]
            for fold_id in folds
        }
        differences = {
            fold_id: by_fold[fold_id] - raw_by_fold[fold_id] for fold_id in folds
        }
        temporal_diagnostics[name] = {
            "crps_fold_macro_mean": float(np.mean(list(by_fold.values()))),
            "minus_ordered_crps_fold_macro_mean": float(
                np.mean(list(differences.values()))
            ),
            "worse_fold_count": int(sum(value > 0 for value in differences.values())),
            "difference_by_fold": differences,
        }

    pq.write_table(pa.Table.from_pylist(run_rows), summary_root / "run_metrics.parquet")
    pq.write_table(pa.Table.from_pylist(fold_rows), summary_root / "fold_metrics.parquet")
    audit = {
        "status": "passed",
        "formal_run_count": len(run_rows),
        "prediction_file_count": len(audit_entries),
        "prediction_row_count": sum(entry["rows"] for entry in audit_entries),
        "failure_count": failure_count,
        "files": audit_entries,
    }
    _write_json(summary_root / "provenance_audit.json", audit)
    summary = {
        "status": "complete",
        "scope": "E1.1_and_E1.3_development_cross_validation",
        "final_test_claim": False,
        "aggregation": "mean_seeds_within_fold_then_macro_mean_across_participant_folds",
        "formal_run_count": len(run_rows),
        "macro": macro,
        "comparisons": comparisons,
        "temporal_diagnostics": temporal_diagnostics,
        "provenance_audit": {
            key: audit[key]
            for key in ("status", "prediction_file_count", "prediction_row_count", "failure_count")
        },
    }
    _write_json(summary_root / "e1_3_summary.json", summary)
    return summary
