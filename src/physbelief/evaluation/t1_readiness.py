"""Build the isolated T1.2.1-A training-readiness release without training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from physbelief.data.t1_protocol import EXPECTED_COMMON_COUNT, EXPECTED_TASK_COUNTS
from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.evaluation.remediation import (
    _snapshot_after,
    _verify_checkpoints,
    _verify_t1_release,
)
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models import NormalDistribution
from physbelief.models.baselines import TimeOnlyGaussian
from physbelief.models.visual import StaticRGBGaussian, TemporalGRUGaussian, gaussian_nll
from physbelief.training.batches import TargetStandardizer
from physbelief.training.e1_baselines import E1BaselineTrainer
from physbelief.vision import FeatureCache

READINESS_ID = "t1-2-1a-training-readiness-v1"
TASK_IDS = tuple(EXPECTED_TASK_COUNTS)
MODEL_IDS = ("prior", "time_only", "static_rgb", "temporal_gru")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _config_path(root: Path, task_id: str) -> Path:
    return root / "configs/experiments/t1_2_1" / f"{task_id}.yaml"


def _recompute_targets(root: Path, table: pa.Table) -> float:
    participants = table["participant_id"].to_pylist()
    sequences = table["sequence_id"].to_pylist()
    starts = np.asarray(table["target_start_frame"], dtype=np.int64)
    ends = np.asarray(table["target_end_frame"], dtype=np.int64)
    observed = np.asarray(table["target_value_N"], dtype=np.float64)
    maximum = 0.0
    left = 0
    while left < table.num_rows:
        key = (participants[left], sequences[left])
        right = left + 1
        while right < table.num_rows and (participants[right], sequences[right]) == key:
            right += 1
        labels = pq.read_table(
            root / "01_preprocessed/labels" / key[0] / f"{key[1]}.parquet",
            columns=["frame", "force_N", "force_valid"],
        )
        frames = np.asarray(labels["frame"], dtype=np.int64)
        force = np.asarray(labels["force_N"], dtype=np.float64)
        valid = np.asarray(labels["force_valid"], dtype=bool)
        begin = np.searchsorted(frames, starts[left:right])
        finish = np.searchsorted(frames, ends[left:right])
        if (
            np.any(begin >= frames.size)
            or np.any(finish >= frames.size)
            or not np.array_equal(frames[begin], starts[left:right])
            or not np.array_equal(frames[finish], ends[left:right])
        ):
            raise RuntimeError(f"target frame is absent from Stage 0 labels: {key}")
        invalid_prefix = np.concatenate(([0], np.cumsum(~valid, dtype=np.int64)))
        if np.any(invalid_prefix[finish + 1] - invalid_prefix[begin]):
            raise RuntimeError(f"T1 target includes an invalid force frame: {key}")
        cumulative = np.concatenate(([0.0], np.cumsum(force, dtype=np.float64)))
        expected = (cumulative[finish + 1] - cumulative[begin]) / (finish - begin + 1)
        maximum = max(maximum, float(np.max(np.abs(expected - observed[left:right]))))
        left = right
    return maximum


def _data_audit(root: Path) -> dict[str, Any]:
    source = T1TrainingDataSource(root, TASK_IDS[0])
    fold_rows = source.dataset.fold_roles["folds"]
    task_rows = []
    role_checks = []
    common_reference: set[str] | None = None
    for task_id in TASK_IDS:
        natural_path = source.dataset.release_root / "manifests/natural" / f"{task_id}.parquet"
        common_path = source.dataset.release_root / "manifests/common" / f"{task_id}.parquet"
        natural = pq.read_table(natural_path).combine_chunks()
        common = pq.read_table(common_path, columns=["physical_cutoff_id"]).combine_chunks()
        physical = natural["physical_cutoff_id"].to_pylist()
        samples = natural["sample_id"].to_pylist()
        common_ids = set(common["physical_cutoff_id"].to_pylist())
        natural_ids = set(physical)
        if common_reference is None:
            common_reference = common_ids
        starts = np.asarray(natural["history_start_frame"], dtype=np.int64)
        ends = np.asarray(natural["history_end_frame"], dtype=np.int64)
        cutoffs = np.asarray(natural["cutoff_frame"], dtype=np.int64)
        target_starts = np.asarray(natural["target_start_frame"], dtype=np.int64)
        target_ends = np.asarray(natural["target_end_frame"], dtype=np.int64)
        horizon = np.asarray(natural["horizon_frames"], dtype=np.int64)
        aggregation = np.asarray(natural["aggregation_frames"], dtype=np.int64)
        target_error = _recompute_targets(root, natural)
        checks = {
            "single_task": set(natural["task_id"].to_pylist()) == {task_id},
            "natural_count": natural.num_rows == EXPECTED_TASK_COUNTS[task_id],
            "common_count": common.num_rows == EXPECTED_COMMON_COUNT,
            "unique_sample_id": len(set(samples)) == natural.num_rows,
            "unique_physical_cutoff": len(natural_ids) == natural.num_rows,
            "common_is_natural_subset": common_ids.issubset(natural_ids),
            "common_identity_matches": common_ids == common_reference,
            "history_is_16": bool(np.all(ends - starts + 1 == 16)),
            "history_ends_at_cutoff": bool(np.all(ends == cutoffs)),
            "target_is_future": bool(np.all(target_starts > cutoffs)),
            "target_window_matches_W": bool(np.all(target_ends - target_starts + 1 == aggregation)),
            "target_end_matches_H": bool(np.all(target_ends - cutoffs == horizon)),
            "target_recomputed_from_stage0": target_error <= 1.0e-10,
        }
        for fold in fold_rows:
            fold_id = fold["fold_id"]
            fold_source = T1TrainingDataSource(root, task_id).for_fold(fold_id)
            seen: set[str] = set()
            for role in ("train", "validation", "calibration"):
                role_table = fold_source.forecast_samples(role)
                expected_participants = {
                    participant
                    for participant, assigned in fold["assignments"].items()
                    if assigned == role
                }
                role_ids = set(role_table["sample_id"].to_pylist())
                passed = (
                    set(role_table["participant_id"].to_pylist()) == expected_participants
                    and len(role_ids) == role_table.num_rows
                    and not (seen & role_ids)
                    and set(role_table["task_id"].to_pylist()) == {task_id}
                )
                seen.update(role_ids)
                role_checks.append(
                    {
                        "task_id": task_id,
                        "fold_id": fold_id,
                        "role": role,
                        "rows": role_table.num_rows,
                        "participants": sorted(expected_participants),
                        "passed": passed,
                    }
                )
        task_rows.append(
            {
                "task_id": task_id,
                "natural_rows": natural.num_rows,
                "common_rows": common.num_rows,
                "participants": len(set(natural["participant_id"].to_pylist())),
                "episodes": len(
                    set(zip(natural["participant_id"].to_pylist(), natural["sequence_id"].to_pylist()))
                ),
                "target_recomputation_max_abs_error_N": target_error,
                "checks": checks,
                "status": "passed" if all(checks.values()) else "failed",
            }
        )
    return {
        "status": (
            "passed"
            if all(row["status"] == "passed" for row in task_rows)
            and all(row["passed"] for row in role_checks)
            else "failed"
        ),
        "tasks": task_rows,
        "fold_role_checks": role_checks,
    }


def _reference_compatibility(root: Path) -> dict[str, Any]:
    t1 = pq.read_table(
        root / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet"
    ).to_pylist()
    columns = [
        "participant",
        "sequence",
        "cutoff_frame",
        "history_start_frame",
        "history_end_frame",
        "target_start_frame",
        "target_end_frame",
        "target_force_N",
    ]
    reference: dict[tuple[str, str, int], dict[str, Any]] = {}
    file = pq.ParquetFile(root / "02_benchmark_samples/forecast_manifest.parquet")
    for batch in file.iter_batches(batch_size=100_000, columns=columns):
        for row in batch.to_pylist():
            key = (row["participant"], row["sequence"], int(row["cutoff_frame"]))
            existing = reference.setdefault(key, row)
            if any(existing[name] != row[name] for name in columns[3:]):
                raise RuntimeError("fold-expanded Stage 0 reference rows disagree")
    maximum = 0.0
    boundary_mismatches = 0
    for row in t1:
        key = (row["participant_id"], row["sequence_id"], int(row["cutoff_frame"]))
        original = reference.get(key)
        if original is None:
            boundary_mismatches += 1
            continue
        if any(
            row[t1_name] != original[e1_name]
            for t1_name, e1_name in (
                ("history_start_frame", "history_start_frame"),
                ("history_end_frame", "history_end_frame"),
                ("target_start_frame", "target_start_frame"),
                ("target_end_frame", "target_end_frame"),
            )
        ):
            boundary_mismatches += 1
        maximum = max(maximum, abs(float(row["target_value_N"]) - original["target_force_N"]))
    passed = len(reference) == len(t1) and boundary_mismatches == 0 and maximum <= 1.0e-10
    return {
        "status": "passed" if passed else "failed",
        "physical_cutoffs": len(t1),
        "stage0_unique_cutoffs": len(reference),
        "boundary_mismatches": boundary_mismatches,
        "target_max_abs_error_N": maximum,
        "fold_roles_source": "unchanged 02_benchmark_samples/splits.json",
        "historical_predictions_policy": (
            "reuse e1-development-v1; filter by physical cutoff identity for common support"
        ),
    }


def _normalization_audit(root: Path) -> dict[str, Any]:
    records = []
    for task_id in TASK_IDS:
        source = T1TrainingDataSource(root, task_id)
        for fold in source.dataset.fold_roles["folds"]:
            view = source.for_fold(fold["fold_id"])
            train = np.asarray(view.forecast_samples("train")["target_force_N"], dtype=np.float64)
            validation = np.asarray(
                view.forecast_samples("validation")["target_force_N"], dtype=np.float64
            )
            calibration = np.asarray(
                view.forecast_samples("calibration")["target_force_N"], dtype=np.float64
            )
            standardizer = TargetStandardizer.fit(train)
            manual_mean = float(np.sum(train, dtype=np.float64) / train.size)
            manual_scale = float(np.sqrt(np.mean(np.square(train - manual_mean))))
            location_z = np.asarray([-1.25, 0.0, 2.5])
            scale_z = np.asarray([0.2, 1.0, 1.7])
            location_N, scale_N = standardizer.inverse_distribution(location_z, scale_z)
            inverse_ok = np.allclose(location_N, location_z * manual_scale + manual_mean) and np.allclose(
                scale_N, scale_z * manual_scale
            )
            records.append(
                {
                    "task_id": task_id,
                    "fold_id": fold["fold_id"],
                    "train_rows": train.size,
                    "validation_rows_excluded": validation.size,
                    "calibration_rows_excluded": calibration.size,
                    "mean_N": standardizer.mean_N,
                    "scale_N": standardizer.scale_N,
                    "manual_error": max(
                        abs(standardizer.mean_N - manual_mean),
                        abs(standardizer.scale_N - manual_scale),
                    ),
                    "inverse_location_and_scale_N": bool(inverse_ok),
                }
            )
    passed = all(row["manual_error"] <= 1.0e-12 and row["inverse_location_and_scale_N"] for row in records)
    return {
        "status": "passed" if passed else "failed",
        "policy": "fit independently from each task/fold Train role only",
        "evaluation_nll": "fully normalized density in newtons",
        "training_loss": "constant-free Gaussian NLL in standardized space",
        "records": records,
    }


def _config_matrix(root: Path) -> dict[str, Any]:
    e1 = yaml.safe_load((root / "configs/experiments/e1.yaml").read_text(encoding="utf-8"))
    rows = []
    compatibility = []
    for task_id in TASK_IDS:
        protocol = load_experiment_protocol(_config_path(root, task_id))
        for model_id in MODEL_IDS:
            section = (
                protocol.model["baselines"][model_id]
                if model_id in {"prior", "time_only"}
                else protocol.model["visual"][model_id]
            )
            rows.append(
                {
                    "task_id": task_id,
                    "model_id": model_id,
                    "architecture_version": section["architecture_version"],
                    "config": str(protocol.config_path.relative_to(root)),
                    "config_sha256": sha256_file(protocol.config_path),
                    "canonical_config_hash": protocol.config_hash,
                    "formal_training_allowed": bool(protocol.run["formal_training_allowed"]),
                }
            )
        compatibility.append(
            {
                "task_id": task_id,
                "same_time_only_hyperparameters": (
                    protocol.model["baselines"]["time_only"]["hidden_dimensions"]
                    == e1["model"]["baselines"]["time_only"]["hidden_dimensions"]
                ),
                "same_static_hyperparameters": (
                    protocol.model["visual"]["static_rgb"]["hidden_dimensions"]
                    == e1["model"]["visual"]["static_rgb"]["hidden_dimensions"]
                ),
                "same_gru_hyperparameters": (
                    protocol.model["visual"]["temporal_gru"]
                    | {"architecture_version": None}
                )["hidden_dimension"]
                    == e1["model"]["visual"]["temporal_gru"]["hidden_dimension"],
                "same_optimizer_rules": all(
                    protocol.training[key] == e1["training"][key]
                    for key in (
                        "optimizer",
                        "batch_size",
                        "learning_rate",
                        "weight_decay",
                        "max_epochs",
                        "early_stopping_patience",
                        "early_stopping_min_delta",
                        "gradient_clip_norm",
                    )
                ),
            }
        )
    return {
        "status": "passed" if all(all(value for key, value in row.items() if key.startswith("same_")) for row in compatibility) else "failed",
        "rows": rows,
        "historical_compatibility": compatibility,
        "separate_task_tuning": False,
    }


def _feature_and_smoke_audit(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cache_root = root / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"
    cache = FeatureCache(cache_root)
    validation = json.loads((cache_root / "validation_report.json").read_text(encoding="utf-8"))
    metadata = cache.metadata
    source = T1TrainingDataSource(root, "h18_w09")
    fold = source.for_fold("dev_fold_00")
    train = fold.forecast_samples("train")
    sample = train.slice(0, 1).to_pylist()[0]
    history = cache.load_history(sample)
    standardizer = TargetStandardizer.fit(
        np.asarray(train["target_force_N"], dtype=np.float64)
    )
    target_N = torch.tensor([float(sample["target_force_N"])], dtype=torch.float32)
    target_z = (target_N - standardizer.mean_N) / standardizer.scale_N
    values = torch.from_numpy(history.features).unsqueeze(0)
    checks = {}
    outputs = {}

    prior_values = np.asarray(train["target_force_N"], dtype=np.float64)
    prior = NormalDistribution(
        np.asarray([float(np.mean(prior_values))]),
        np.asarray([float(np.std(prior_values))]),
    )
    checks["prior"] = bool(np.isfinite(prior.log_prob(np.asarray([target_N.item()]))).all())
    outputs["prior"] = {"location_N": float(prior.location[0]), "scale_N": float(prior.scale[0])}

    protocol = load_experiment_protocol(_config_path(root, "h18_w09"))
    baseline = E1BaselineTrainer(
        root,
        root.parent / "Phy-data",
        protocol,
        device="cpu",
        data_source=source,
    )
    time_features, _ = baseline._time_features(train.slice(0, 8))
    time_model = TimeOnlyGaussian(
        8,
        protocol.model["baselines"]["time_only"]["hidden_dimensions"],
        minimum_scale=float(protocol.model["minimum_standardized_scale"]),
    )
    time_location, time_scale = time_model(torch.from_numpy(time_features))
    time_loss = gaussian_nll(time_location[:1], time_scale[:1], target_z)
    time_loss.backward()
    checks["time_only"] = bool(torch.isfinite(time_loss) and torch.all(time_scale > 0))
    outputs["time_only"] = {"shape": list(time_location.shape), "loss": float(time_loss.detach())}

    static = StaticRGBGaussian(
        cache.feature_dim,
        protocol.model["visual"]["static_rgb"]["hidden_dimensions"],
        dropout=0.0,
        minimum_scale=float(protocol.model["minimum_standardized_scale"]),
    )
    static_values = values[:, -1:]
    static_location, static_scale = static(
        static_values, torch.ones((1, 1), dtype=torch.bool)
    )
    static_loss = gaussian_nll(static_location, static_scale, target_z)
    static_loss.backward()
    checks["static_rgb"] = bool(torch.isfinite(static_loss) and torch.all(static_scale > 0))
    outputs["static_rgb"] = {"input_shape": list(static_values.shape), "loss": float(static_loss.detach())}

    temporal = TemporalGRUGaussian(
        cache.feature_dim,
        int(protocol.model["visual"]["temporal_gru"]["hidden_dimension"]),
        int(protocol.model["visual"]["temporal_gru"]["layers"]),
        dropout=0.0,
        head_hidden_dimension=int(
            protocol.model["visual"]["temporal_gru"]["head_hidden_dimension"]
        ),
        minimum_scale=float(protocol.model["minimum_standardized_scale"]),
    )
    temporal_location, temporal_scale = temporal(
        values, torch.ones((1, 16), dtype=torch.bool)
    )
    temporal_loss = gaussian_nll(temporal_location, temporal_scale, target_z)
    temporal_loss.backward()
    checks["temporal_gru"] = bool(
        torch.isfinite(temporal_loss) and torch.all(temporal_scale > 0)
    )
    outputs["temporal_gru"] = {"input_shape": list(values.shape), "loss": float(temporal_loss.detach())}

    provenance_rows = []
    with tempfile.TemporaryDirectory(prefix="physbelief-t1-readiness-") as directory:
        temporary = Path(directory)
        for model_id in MODEL_IDS:
            run_dir = temporary / model_id
            run_dir.mkdir()
            if model_id == "prior":
                _write_json(run_dir / "parameters.json", outputs[model_id])
            else:
                torch.save({"smoke_only": True}, run_dir / "best.pt")
            pq.write_table(
                pa.table({"sample_id": [sample["sample_id"]], "location_N": [0.0], "scale_N": [1.0]}),
                run_dir / "validation_raw.parquet",
            )
            record = build_run_record(
                protocol,
                project_root=root,
                fold_id="dev_fold_00",
                model_configuration={"family": model_id, "smoke_only": True},
                seed=0,
                run_id=f"t1-readiness-{model_id}",
            )
            write_run_record(run_dir / "run.json", record)
            payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            names = {Path(row["path"]).name for row in payload["reproducibility"]["artifacts"]["files"]}
            provenance_rows.append(
                {
                    "model_id": model_id,
                    "schema": payload["reproducibility"]["schema_version"],
                    "task_id": payload["task_configuration"]["task_id"],
                    "fold_id": payload["participant_fold"],
                    "seed": payload["seed"],
                    "artifact_names": sorted(names),
                    "output_hashing_passed": "validation_raw.parquet" in names
                    and ("parameters.json" in names or "best.pt" in names),
                }
            )
    feature = {
        "status": "passed" if validation["failure_count"] == 0 and history.frames == tuple(range(sample["history_start_frame"], sample["history_end_frame"] + 1)) else "failed",
        "cache_root": str(cache_root.relative_to(root)),
        "cache_version": metadata["cache_version"],
        "encoder": metadata["encoder"],
        "encoder_fingerprint": metadata["encoder_fingerprint"],
        "feature_dtype_stored": metadata["feature_dtype"],
        "feature_dim": cache.feature_dim,
        "validation_failure_count": validation["failure_count"],
        "checked_features": validation["checked_features"],
        "sample_authorized_frames": list(history.frames),
        "static_frame": history.frames[-1],
        "gru_frames": list(history.frames),
        "future_frame_accessed": False,
        "cache_regenerated": False,
    }
    smoke = {
        "status": "passed" if all(checks.values()) and all(row["output_hashing_passed"] for row in provenance_rows) else "failed",
        "task_id": "h18_w09",
        "fold_id": "dev_fold_00",
        "formal_training": False,
        "optimizer_steps": 0,
        "checks": checks,
        "outputs": outputs,
        "provenance": provenance_rows,
    }
    return feature, smoke


def _support_policy(root: Path) -> dict[str, Any]:
    rows = []
    common_sets = []
    for task_id in TASK_IDS:
        protocol = load_experiment_protocol(_config_path(root, task_id))
        natural = pq.read_table(
            root / protocol.input["task_manifest"], columns=["physical_cutoff_id"]
        )
        common = pq.read_table(
            root / protocol.input["common_support"], columns=["physical_cutoff_id"]
        )
        natural_ids = set(natural["physical_cutoff_id"].to_pylist())
        common_ids = set(common["physical_cutoff_id"].to_pylist())
        common_sets.append(common_ids)
        rows.append(
            {
                "task_id": task_id,
                "train_support": protocol.input["support_policy"]["train"],
                "within_task_validation_support": protocol.input["support_policy"]["validation"],
                "cross_task_support": protocol.input["support_policy"]["cross_task_evaluation"],
                "natural_rows": natural.num_rows,
                "common_rows": common.num_rows,
                "common_is_natural_subset": common_ids.issubset(natural_ids),
            }
        )
    passed = (
        all(row["train_support"] == "natural" for row in rows)
        and all(row["within_task_validation_support"] == "natural" for row in rows)
        and all(row["cross_task_support"] == "common" for row in rows)
        and all(row["common_is_natural_subset"] for row in rows)
        and all(values == common_sets[0] for values in common_sets[1:])
    )
    return {
        "status": "passed" if passed else "failed",
        "rows": rows,
        "common_physical_cutoffs": len(common_sets[0]),
        "metric_label_rule": "never compare natural-support and common-support metrics without an explicit support label",
    }


def build_readiness(
    project_root: str | Path,
    *,
    before_snapshot_path: str | Path,
    test_result_path: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / READINESS_ID
    output.mkdir(parents=True, exist_ok=True)
    data = _data_audit(root)
    reference = _reference_compatibility(root)
    normalization = _normalization_audit(root)
    matrix = _config_matrix(root)
    feature, smoke = _feature_and_smoke_audit(root)
    support = _support_policy(root)
    tests = json.loads(Path(test_result_path).read_text(encoding="utf-8"))

    before = json.loads(Path(before_snapshot_path).read_text(encoding="utf-8"))
    after = _snapshot_after(root)
    snapshots = {
        key: {
            "before_fingerprint": before[key]["fingerprint"],
            "after_fingerprint": after[key]["fingerprint"],
            "before_file_count": before[key]["file_count"],
            "after_file_count": after[key]["file_count"],
            "unchanged": before[key]["fingerprint"] == after[key]["fingerprint"],
        }
        for key in before
    }
    non_mutation = {
        "status": "pending",
        "snapshots": snapshots,
        "e1_release_and_predictions": verify_e1_release(
            root, root / "artifacts/E1/e1-development-v1"
        ),
        "e1_checkpoints": _verify_checkpoints(root),
        "t1_protocol_release": _verify_t1_release(root),
        "training_executed": False,
        "cache_regenerated": False,
    }
    non_mutation["status"] = (
        "passed"
        if all(value["unchanged"] for value in snapshots.values())
        and non_mutation["e1_release_and_predictions"]["status"] == "passed"
        and non_mutation["e1_checkpoints"]["status"] == "passed"
        and non_mutation["t1_protocol_release"]["status"] == "passed"
        else "failed"
    )

    _write_json(output / "model_task_configuration_matrix.json", matrix)
    _write_json(output / "data_manifest_compatibility.json", data)
    _write_json(output / "reference_task_compatibility.json", reference)
    _write_json(output / "normalization_and_units.json", normalization)
    _write_json(output / "frozen_feature_cache_compatibility.json", feature)
    _write_json(output / "support_policy_verification.json", support)
    _write_json(output / "provenance_and_model_smoke.json", smoke)
    _write_json(output / "automated_test_results.json", tests)
    _write_json(output / "non_mutation_verification.json", non_mutation)
    blockers = {
        "critical_blockers": [],
        "limitations": [
            "No independent final-test participants are available.",
            "Historical E1 source revision and global-cache fused backend remain partially unverifiable.",
            "T1.2.1-A contains no formal training or scientific performance result.",
            "Common-support metrics require post-training identity filtering; they are not interchangeable with natural-support metrics.",
        ],
    }
    _write_json(output / "remaining_blockers_and_limitations.json", blockers)

    gates = [
        ("All five T1 tasks can be accessed correctly", data["status"] == "passed"),
        ("Four baseline families consume new-task inputs and targets", smoke["status"] == "passed"),
        ("Label normalization and newton units are correct", normalization["status"] == "passed"),
        ("Fold isolation and causal input permissions remain enforced", data["status"] == "passed" and feature["status"] == "passed"),
        ("Natural/Common Support semantics are correct", support["status"] == "passed"),
        ("Reference H9/W9 remains backward-compatible", reference["status"] == "passed"),
        ("Future configs and provenance are complete", matrix["status"] == "passed" and smoke["status"] == "passed"),
        ("Relevant regression tests pass", tests.get("status") == "passed"),
        ("All frozen artifacts remain unchanged", non_mutation["status"] == "passed"),
    ]
    gate = {
        "status": "passed" if all(passed for _, passed in gates) else "failed",
        "checks": [
            {"id": index, "requirement": requirement, "status": "PASS" if passed else "FAIL"}
            for index, (requirement, passed) in enumerate(gates, start=1)
        ],
        "formal_training_started": False,
    }
    _write_json(output / "completion_gate.json", gate)
    manifest = {
        "schema_version": "physbelief-t1-training-readiness-v1",
        "release_id": READINESS_ID,
        "status": "complete" if gate["status"] == "passed" else "failed",
        "package_version": "0.2.1",
        "t1_protocol_version": "t1-temporal-protocol-v2",
        "models": list(MODEL_IDS),
        "tasks": list(TASK_IDS),
        "formal_training": False,
        "completion_gate": gate["status"],
    }
    _write_json(output / "readiness_manifest.json", manifest)
    release_files = sorted(path for path in output.glob("*.json"))
    with (output / "release_files_sha256.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in release_files:
            writer.writerow(
                {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot", required=True)
    parser.add_argument("--test-result", required=True)
    args = parser.parse_args()
    result = build_readiness(
        args.project_root,
        before_snapshot_path=args.before_snapshot,
        test_result_path=args.test_result,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
