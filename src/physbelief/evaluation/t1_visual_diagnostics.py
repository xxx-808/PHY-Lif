"""Read-only NLL-tail and mixed-precision audit for frozen T1.2.1-C runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief import __version__
from physbelief.experiments.provenance import sha256_file

RELEASE_ID = "t1-2-1c-diagnostics-v1"
SOURCE_RELEASE_ID = "t1-2-1c-visual-v1"
TASKS = ("h18_w09", "h30_w09", "h09_w01", "h09_w03")
MODELS = ("static_rgb", "temporal_gru")
SEEDS = (0, 1, 2)
FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _tail_statistics(nll: np.ndarray, scale: np.ndarray, error: np.ndarray) -> dict[str, Any]:
    nll = np.asarray(nll, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    if nll.size == 0 or nll.shape != scale.shape or nll.shape != error.shape:
        raise ValueError("NLL, scale, and error must be non-empty arrays with matching shape")
    if not (np.isfinite(nll).all() and np.isfinite(scale).all() and np.isfinite(error).all()):
        raise ValueError("diagnostic inputs must be finite")
    if np.any(scale <= 0) or np.any(error < 0):
        raise ValueError("scale must be positive and error must be non-negative")

    ordered = np.sort(nll)
    count = ordered.size
    top_1_count = max(1, math.ceil(count * 0.01))
    top_01_count = max(1, math.ceil(count * 0.001))
    median = float(np.quantile(nll, 0.5))
    total = float(np.sum(nll))
    excess = np.maximum(nll - median, 0.0)
    top_1_threshold = ordered[-top_1_count]
    top_1_excess = float(np.sum(np.maximum(nll[nll >= top_1_threshold] - median, 0.0)))
    total_excess = float(np.sum(excess))
    standardized_error = error / scale
    return {
        "rows": int(count),
        "sample_mean_nll": float(np.mean(nll)),
        "nll_q50": median,
        "nll_q90": float(np.quantile(nll, 0.9)),
        "nll_q95": float(np.quantile(nll, 0.95)),
        "nll_q99": float(np.quantile(nll, 0.99)),
        "nll_q999": float(np.quantile(nll, 0.999)),
        "nll_max": float(ordered[-1]),
        "nll_top_1pct_sum_fraction": (
            float(np.sum(ordered[-top_1_count:]) / total) if total > 0 else float("nan")
        ),
        "nll_top_0_1pct_sum_fraction": (
            float(np.sum(ordered[-top_01_count:]) / total) if total > 0 else float("nan")
        ),
        "nll_top_1pct_tail_excess_fraction": (
            top_1_excess / total_excess if total_excess > 0 else float("nan")
        ),
        "nll_mean_without_top_1pct": float(np.mean(ordered[:-top_1_count])),
        "nll_fraction_gt_10": float(np.mean(nll > 10.0)),
        "nll_fraction_gt_50": float(np.mean(nll > 50.0)),
        "nll_fraction_gt_100": float(np.mean(nll > 100.0)),
        "scale_q01_N": float(np.quantile(scale, 0.01)),
        "scale_q10_N": float(np.quantile(scale, 0.1)),
        "scale_q50_N": float(np.quantile(scale, 0.5)),
        "scale_q90_N": float(np.quantile(scale, 0.9)),
        "scale_q99_N": float(np.quantile(scale, 0.99)),
        "scale_min_N": float(np.min(scale)),
        "standardized_error_q50": float(np.quantile(standardized_error, 0.5)),
        "standardized_error_q90": float(np.quantile(standardized_error, 0.9)),
        "standardized_error_q95": float(np.quantile(standardized_error, 0.95)),
        "standardized_error_q99": float(np.quantile(standardized_error, 0.99)),
        "standardized_error_q999": float(np.quantile(standardized_error, 0.999)),
        "standardized_error_max": float(np.max(standardized_error)),
        "pearson_log_scale_log1p_error": _correlation(
            np.log(scale), np.log1p(error)
        ),
    }


def _scale_deciles(
    scale: np.ndarray, error: np.ndarray, nll: np.ndarray
) -> list[dict[str, Any]]:
    order = np.argsort(np.asarray(scale, dtype=np.float64), kind="stable")
    scale = np.asarray(scale, dtype=np.float64)[order]
    error = np.asarray(error, dtype=np.float64)[order]
    nll = np.asarray(nll, dtype=np.float64)[order]
    output = []
    for index, positions in enumerate(np.array_split(np.arange(order.size), 10), start=1):
        current_scale = scale[positions]
        current_error = error[positions]
        current_nll = nll[positions]
        output.append(
            {
                "scale_decile": index,
                "rows": int(positions.size),
                "scale_min_N": float(np.min(current_scale)),
                "scale_mean_N": float(np.mean(current_scale)),
                "scale_max_N": float(np.max(current_scale)),
                "mae_N": float(np.mean(current_error)),
                "rmse_N": float(np.sqrt(np.mean(np.square(current_error)))),
                "mean_nll": float(np.mean(current_nll)),
                "coverage_80": float(np.mean(current_error <= 1.2815515655446004 * current_scale)),
                "mean_standardized_error": float(np.mean(current_error / current_scale)),
            }
        )
    return output


def _run_dir(root: Path, task: str, model: str, fold: str, seed: int) -> Path:
    return root / "artifacts/T1/t1-2-1" / task / "models" / model / fold / f"seed_{seed}"


def _release_fingerprint(root: Path) -> dict[str, Any]:
    release = root / "artifacts/T1" / SOURCE_RELEASE_ID
    entries = []
    with (release / "release_files_sha256.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            path = release / row["path"]
            actual = sha256_file(path)
            entries.append((row["path"], path.stat().st_size, actual))
            if actual != row["sha256"] or path.stat().st_size != int(row["bytes"]):
                raise RuntimeError(f"source release verification failed: {row['path']}")
    digest = sha256_file(release / "release_files_sha256.csv")
    return {"checked_files": len(entries), "hash_manifest_sha256": digest, "status": "passed"}


def _reported_nll(root: Path) -> dict[tuple[str, str], float]:
    table = pq.read_table(
        root / "artifacts/T1" / SOURCE_RELEASE_ID / "model_task_summary.parquet"
    )
    output = {}
    for row in table.to_pylist():
        if row["support"] == "natural" and row["task_id"] in TASKS:
            output[(row["task_id"], row["model_name"])] = float(row["nll"])
    return output


def build_release(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    output.mkdir(parents=True, exist_ok=True)
    before = _release_fingerprint(root)
    reported = _reported_nll(root)

    pooled: dict[tuple[str, str], dict[str, list[np.ndarray]]] = defaultdict(
        lambda: {"nll": [], "scale": [], "error": []}
    )
    run_nll = []
    scaler_runs = []
    extreme_candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    recomputation_max_error = 0.0
    empty_precision_records = 0
    cuda_run_count = 0
    source_snapshots = set()
    recorded_trainer_hashes = set()

    for task in TASKS:
        for model in MODELS:
            for fold in FOLDS:
                for seed in SEEDS:
                    run_dir = _run_dir(root, task, model, fold, seed)
                    table = pq.read_table(run_dir / "validation_raw.parquet")
                    nll = np.asarray(table["nll"], dtype=np.float64)
                    scale = np.asarray(table["scale_N"], dtype=np.float64)
                    error = np.asarray(table["absolute_error"], dtype=np.float64)
                    reconstructed = np.log(scale * math.sqrt(2.0 * math.pi)) + 0.5 * np.square(
                        error / scale
                    )
                    recomputation_max_error = max(
                        recomputation_max_error,
                        float(np.max(np.abs(reconstructed - nll))),
                    )
                    pooled[(task, model)]["nll"].append(nll)
                    pooled[(task, model)]["scale"].append(scale)
                    pooled[(task, model)]["error"].append(error)

                    stats = _tail_statistics(nll, scale, error)
                    metrics = json.loads((run_dir / "metrics.json").read_text())
                    result = json.loads((run_dir / "result.json").read_text())
                    record = json.loads((run_dir / "run.json").read_text())
                    run_raw_nll = float(metrics["raw_validation"]["mean_nll"])
                    stats.update(
                        {
                            "task_id": task,
                            "model_name": model,
                            "fold_id": fold,
                            "seed": seed,
                            "participant_id": table["participant"][0].as_py(),
                            "recorded_sample_mean_nll": run_raw_nll,
                            "sample_mean_nll_difference": stats["sample_mean_nll"] - run_raw_nll,
                        }
                    )
                    run_nll.append(stats)

                    numerics = metrics["diagnostics"]["training_numerics"]
                    skipped = int(numerics["skipped_nonfinite_gradient_steps"])
                    optimizer_steps = int(numerics["optimizer_steps"])
                    attempts = skipped + optimizer_steps
                    scaler_runs.append(
                        {
                            "task_id": task,
                            "model_name": model,
                            "fold_id": fold,
                            "seed": seed,
                            "participant_id": table["participant"][0].as_py(),
                            "epochs_completed": int(result["epochs_completed"]),
                            "optimizer_steps": optimizer_steps,
                            "skipped_nonfinite_gradient_steps": skipped,
                            "attempted_steps": attempts,
                            "skip_fraction": skipped / attempts,
                            "nonfinite_gradient_count": int(numerics["nonfinite_gradient_count"]),
                            "nonfinite_loss_count": int(numerics["nonfinite_loss_count"]),
                            "nonfinite_prediction_count": int(numerics["nonfinite_prediction_count"]),
                            "maximum_preclip_gradient_norm": float(
                                numerics["maximum_preclip_gradient_norm"]
                            ),
                            "skip_count_matches_nonfinite_gradient_count": skipped
                            == int(numerics["nonfinite_gradient_count"]),
                        }
                    )
                    precision = record["reproducibility"]["randomness_and_precision"]["precision"]
                    empty_precision_records += int(not precision)
                    cuda_run_count += int(
                        bool(
                            record["reproducibility"]["randomness_and_precision"][
                                "deterministic_settings"
                            ]["cuda_available"]
                        )
                    )
                    source_snapshots.add(
                        record["reproducibility"]["source"]["snapshot_hash"]
                    )
                    for source_file in record["reproducibility"]["source"]["files"]:
                        if source_file["path"] == "src/physbelief/training/e1_visual.py":
                            recorded_trainer_hashes.add(source_file["sha256"])

                    local_count = min(30, nll.size)
                    indices = np.argpartition(nll, -local_count)[-local_count:]
                    columns = {
                        name: table[name].to_pylist()
                        for name in (
                            "sample_id",
                            "physical_cutoff_id",
                            "participant",
                            "sequence",
                            "target_force_N",
                            "location_N",
                            "scale_N",
                            "absolute_error",
                            "nll",
                        )
                    }
                    for position in indices:
                        extreme_candidates[(task, model)].append(
                            {
                                "task_id": task,
                                "model_name": model,
                                "fold_id": fold,
                                "seed": seed,
                                **{name: values[int(position)] for name, values in columns.items()},
                                "standardized_error": float(error[position] / scale[position]),
                            }
                        )

    pooled_summary = []
    deciles = []
    extremes = []
    for (task, model), arrays in sorted(pooled.items()):
        nll = np.concatenate(arrays["nll"])
        scale = np.concatenate(arrays["scale"])
        error = np.concatenate(arrays["error"])
        summary = _tail_statistics(nll, scale, error)
        summary.update(
            {
                "task_id": task,
                "model_name": model,
                "reported_episode_macro_nll": reported[(task, model)],
                "diagnostic_unit": "prediction_row_including_three_seeds",
            }
        )
        pooled_summary.append(summary)
        for row in _scale_deciles(scale, error, nll):
            row.update({"task_id": task, "model_name": model})
            deciles.append(row)
        extremes.extend(
            sorted(
                extreme_candidates[(task, model)],
                key=lambda row: float(row["nll"]),
                reverse=True,
            )[:100]
        )

    scaler_summary = []
    for task in TASKS:
        for model in MODELS:
            rows = [
                row
                for row in scaler_runs
                if row["task_id"] == task and row["model_name"] == model
            ]
            ratios = np.asarray([row["skip_fraction"] for row in rows], dtype=np.float64)
            skipped = sum(int(row["skipped_nonfinite_gradient_steps"]) for row in rows)
            attempts = sum(int(row["attempted_steps"]) for row in rows)
            scaler_summary.append(
                {
                    "task_id": task,
                    "model_name": model,
                    "runs": len(rows),
                    "runs_with_skips": sum(
                        int(row["skipped_nonfinite_gradient_steps"] > 0) for row in rows
                    ),
                    "skipped_steps": skipped,
                    "optimizer_steps": sum(int(row["optimizer_steps"]) for row in rows),
                    "attempted_steps": attempts,
                    "aggregate_skip_fraction": skipped / attempts,
                    "run_skip_fraction_mean": float(np.mean(ratios)),
                    "run_skip_fraction_q50": float(np.quantile(ratios, 0.5)),
                    "run_skip_fraction_q90": float(np.quantile(ratios, 0.9)),
                    "run_skip_fraction_max": float(np.max(ratios)),
                }
            )

    config_values = {}
    for task in TASKS:
        text = (root / "configs/experiments/t1_2_1" / f"{task}.yaml").read_text()
        config_values[task] = "float16_autocast" if "cuda_features: float16_autocast" in text else None
    trainer_path = root / "src/physbelief/training/e1_visual.py"
    trainer_text = trainer_path.read_text()
    precision_audit = {
        "status": "passed",
        "actual_training_autocast_dtype": "torch.float16",
        "configured_cuda_feature_precision": config_values,
        "grad_scaler_constructor": "torch.amp.GradScaler(device_type, enabled=device_is_cuda)",
        "cuda_formal_run_count": cuda_run_count,
        "all_formal_runs_used_cuda": cuda_run_count == len(scaler_runs),
        "trainer_uses_float16_autocast": "dtype=torch.float16" in trainer_text,
        "trainer_checks_gradients_after_unscale": (
            "scaler.unscale_(optimizer)" in trainer_text
            and "torch.isfinite(gradient).all()" in trainer_text
        ),
        "skip_counter_increment_condition": "explicit non-finite unscaled gradient",
        "skip_counter_is_not_scale_update_counter": True,
        "frozen_run_precision_records_empty": empty_precision_records,
        "frozen_run_count": len(scaler_runs),
        "source_snapshot_count": len(source_snapshots),
        "source_snapshot_hashes": sorted(source_snapshots),
        "trainer_sha256": sha256_file(trainer_path),
        "recorded_trainer_sha256": sorted(recorded_trainer_hashes),
        "recorded_trainer_matches_audited_source": recorded_trainer_hashes
        == {sha256_file(trainer_path)},
        "limitation": (
            "Per-step GradScaler scale values were not logged, so scale trajectories cannot "
            "be reconstructed. The aggregate counters do distinguish explicit non-finite "
            "gradients from ordinary scaler.update calls."
        ),
        "documentation_correction": (
            "The T1.2.1-C report previously called these BF16 skips; the formal runs used "
            "FP16 autocast with CUDA GradScaler."
        ),
    }

    checks = {
        "status": "passed",
        "formal_runs": len(scaler_runs),
        "total_skipped_steps": sum(
            int(row["skipped_nonfinite_gradient_steps"]) for row in scaler_runs
        ),
        "all_skip_counts_match_nonfinite_gradients": all(
            row["skip_count_matches_nonfinite_gradient_count"] for row in scaler_runs
        ),
        "nonfinite_loss_total": sum(int(row["nonfinite_loss_count"]) for row in scaler_runs),
        "nonfinite_prediction_total": sum(
            int(row["nonfinite_prediction_count"]) for row in scaler_runs
        ),
        "nll_recomputation_max_abs_error": recomputation_max_error,
        "source_release_before": before,
    }
    if (
        checks["formal_runs"] != 168
        or checks["total_skipped_steps"] != 964
        or not checks["all_skip_counts_match_nonfinite_gradients"]
        or checks["nonfinite_loss_total"] != 0
        or checks["nonfinite_prediction_total"] != 0
        or recomputation_max_error > 1e-10
        or empty_precision_records != 168
        or cuda_run_count != 168
        or len(source_snapshots) != 1
        or recorded_trainer_hashes != {sha256_file(trainer_path)}
        or not precision_audit["trainer_uses_float16_autocast"]
        or not precision_audit["trainer_checks_gradients_after_unscale"]
    ):
        checks["status"] = "failed"

    tables = {
        "nll_pooled_summary.parquet": pooled_summary,
        "nll_run_diagnostics.parquet": run_nll,
        "scale_error_deciles.parquet": deciles,
        "extreme_nll_predictions.parquet": extremes,
        "grad_scaler_run_audit.parquet": scaler_runs,
        "grad_scaler_summary.parquet": scaler_summary,
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), output / name, compression="zstd")
    _write_json(output / "precision_audit.json", precision_audit)
    _write_json(output / "audit_checks.json", checks)

    after = _release_fingerprint(root)
    nonmutation = {
        "status": "passed" if before == after else "failed",
        "source_release_before": before,
        "source_release_after": after,
    }
    _write_json(output / "non_mutation_verification.json", nonmutation)
    manifest = {
        "schema_version": "physbelief-t1-2-1c-diagnostics-v1",
        "release_id": RELEASE_ID,
        "source_release": SOURCE_RELEASE_ID,
        "package_version": __version__,
        "status": "complete"
        if checks["status"] == "passed" and nonmutation["status"] == "passed"
        else "failed",
        "scope": "read-only frozen Validation predictions and training logs",
        "formal_training_runs": 168,
        "training_or_rescoring_performed": False,
        "content": sorted(tables)
        + ["precision_audit.json", "audit_checks.json", "non_mutation_verification.json"],
    }
    _write_json(output / "release_manifest.json", manifest)
    release_files = sorted(
        path for path in output.iterdir() if path.is_file() and path.name != "release_files_sha256.csv"
    )
    with (output / "release_files_sha256.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in release_files:
            writer.writerow(
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return manifest


def verify_release(project_root: str | Path) -> dict[str, Any]:
    output = Path(project_root).resolve() / "artifacts/T1" / RELEASE_ID
    failures = []
    checked = 0
    with (output / "release_files_sha256.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            checked += 1
            path = output / row["path"]
            if (
                not path.is_file()
                or path.stat().st_size != int(row["bytes"])
                or sha256_file(path) != row["sha256"]
            ):
                failures.append(row["path"])
    manifest = json.loads((output / "release_manifest.json").read_text())
    if manifest["status"] != "complete":
        failures.append("release_manifest.json:status")
    return {
        "status": "passed" if not failures else "failed",
        "release_id": RELEASE_ID,
        "checked_files": checked,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    result = (
        build_release(args.project_root)
        if args.command == "build"
        else verify_release(args.project_root)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") in {"failed", "error"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
