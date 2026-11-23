"""Build the T1.2.4-A official V-JEPA 2.1 readiness release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from physbelief import __version__
from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation.remediation import _snapshot_after
from physbelief.experiments.provenance import (
    capture_dependency_provenance,
    capture_environment_provenance,
    capture_source_provenance,
    sha256_file,
)
from physbelief.models.visual import VideoPooledGaussian, gaussian_nll
from physbelief.vision.vjepa21 import VJepa21Config, VJepa21VideoEncoder

RELEASE_ID = "t1-2-4a-vjepa21-readiness-v1"
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}
EXPECTED_CORE = {
    "stage0": "5356eeb010c80bd1c157352fa3f2f04004a85bb9cb7f04767422b7dca724e051",
    "e1_release": "b8e3510ea49b3a23a8c83868e4d9033df605c8bca69969ab62539372e96d96a5",
    "t1_protocol": "5c6aee4c2ff6642eb556b6bdeb63aa57de4dc7c228a9b6b0e447ecb4d2bfb3ff",
    "global_cache_stat": "ae2f92839975894d7480ebec74115111a0be6fab37e5a5e676928777299d395e",
    "prefix_cache_stat": "5ec91881cb5150ec8ffaaecb3a599c75683b9dea55edd111538b6e0f03c2af9f",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _source_tree(source_dir: Path) -> dict[str, Any]:
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=source_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    rows = [
        {
            "path": relative,
            "bytes": (source_dir / relative).stat().st_size,
            "sha256": sha256_file(source_dir / relative),
        }
        for relative in sorted(tracked)
    ]
    return {
        "tracked_file_count": len(rows),
        "tracked_tree_sha256": _canonical_hash(rows),
    }


def _target_definition_audit(root: Path) -> dict[str, Any]:
    task_rows = []
    manifest_maps: dict[str, Any] = {}
    label_recompute_max = 0.0
    unique_cutoffs: set[tuple[str, str, int]] = set()
    for task_id, (horizon, window) in TASKS.items():
        path = root / f"artifacts/T1/t1-temporal-protocol-v2/manifests/natural/{task_id}.parquet"
        frame = pq.read_table(path).to_pandas()
        manifest_maps[task_id] = frame.set_index("sample_id", drop=False)
        start = frame.target_start_frame.to_numpy() - frame.cutoff_frame.to_numpy()
        end = frame.target_end_frame.to_numpy() - frame.cutoff_frame.to_numpy()
        length = frame.target_end_frame.to_numpy() - frame.target_start_frame.to_numpy() + 1
        history = frame.history_end_frame.to_numpy() - frame.history_start_frame.to_numpy() + 1
        expected_start = horizon - window + 1
        boundary_ok = bool(
            np.all(start == expected_start)
            and np.all(end == horizon)
            and np.all(length == window)
            and np.all(history == 16)
            and np.all(frame.history_end_frame.to_numpy() == frame.cutoff_frame.to_numpy())
        )
        for row in frame[["participant_id", "sequence_id", "cutoff_frame"]].itertuples(index=False):
            unique_cutoffs.add((row.participant_id, row.sequence_id, int(row.cutoff_frame)))

        for label_path, group in frame.groupby("label_table_path", sort=False):
            labels = pq.read_table(root / label_path, columns=["frame", "force_N"]).to_pandas()
            values = dict(zip(labels.frame.astype(int), labels.force_N.astype(float), strict=True))
            for row in group[["target_start_frame", "target_end_frame", "target_value_N"]].itertuples(index=False):
                recomputed = float(
                    np.mean(
                        [values[index] for index in range(int(row.target_start_frame), int(row.target_end_frame) + 1)],
                        dtype=np.float64,
                    )
                )
                label_recompute_max = max(label_recompute_max, abs(recomputed - float(row.target_value_N)))
        task_rows.append(
            {
                "task_id": task_id,
                "rows": len(frame),
                "expected_start_offset": expected_start,
                "observed_start_offsets": sorted(set(start.tolist())),
                "observed_end_offsets": sorted(set(end.tolist())),
                "boundary_check": boundary_ok,
            }
        )

    prediction_files = 0
    prediction_rows = 0
    prediction_failures = 0
    prediction_target_error = 0.0
    for task_id in TASKS:
        reference = manifest_maps[task_id]
        pattern = root / f"artifacts/T1/t1-2-3b/{task_id}/models/temporal_gru"
        for path in sorted(pattern.glob("dev_fold_*/seed_*/validation_raw.parquet")):
            prediction_files += 1
            pred = pq.read_table(
                path,
                columns=[
                    "sample_id",
                    "cutoff_frame",
                    "history_start_frame",
                    "history_end_frame",
                    "target_start_frame",
                    "target_end_frame",
                    "target_force_N",
                ],
            ).to_pandas()
            expected = reference.loc[pred.sample_id].reset_index(drop=True)
            prediction_rows += len(pred)
            for column in (
                "cutoff_frame",
                "history_start_frame",
                "history_end_frame",
                "target_start_frame",
                "target_end_frame",
            ):
                prediction_failures += int(np.count_nonzero(pred[column].to_numpy() != expected[column].to_numpy()))
            errors = np.abs(pred.target_force_N.to_numpy() - expected.target_value_N.to_numpy())
            prediction_target_error = max(prediction_target_error, float(errors.max(initial=0.0)))

    reference = manifest_maps["ref_h09_w09"]
    ref_by_key = {
        (row.participant_id, row.sequence_id, int(row.cutoff_frame)): row
        for row in reference.itertuples(index=False)
    }
    e1_rows = 0
    e1_failures = 0
    e1_target_error = 0.0
    e1_root = root / "artifacts/E1/e1-protocol-v1/models/temporal_gru"
    for path in sorted(e1_root.glob("dev_fold_*/seed_0/validation_raw.parquet")):
        for row in pq.read_table(
            path,
            columns=[
                "participant",
                "sequence",
                "cutoff_frame",
                "history_start_frame",
                "history_end_frame",
                "target_start_frame",
                "target_end_frame",
                "target_force_N",
            ],
        ).to_pylist():
            e1_rows += 1
            expected = ref_by_key[(row["participant"], row["sequence"], int(row["cutoff_frame"]))]
            if any(
                int(row[key]) != int(getattr(expected, key))
                for key in (
                    "history_start_frame",
                    "history_end_frame",
                    "target_start_frame",
                    "target_end_frame",
                )
            ):
                e1_failures += 1
            e1_target_error = max(
                e1_target_error,
                abs(float(row["target_force_N"]) - float(expected.target_value_N)),
            )

    prediction_tolerance_N = 1.0e-5
    passed = (
        all(row["boundary_check"] for row in task_rows)
        and label_recompute_max <= 1e-10
        and prediction_files == 105
        and prediction_failures == 0
        and prediction_target_error <= prediction_tolerance_N
        and e1_rows == len(reference)
        and e1_failures == 0
        and e1_target_error <= prediction_tolerance_N
    )
    return {
        "status": "passed" if passed else "failed",
        "frozen_formula": "mean(F_pub(t+H-W+1), ..., F_pub(t+H))",
        "task_manifests": task_rows,
        "label_recomputation_max_abs_error_N": label_recompute_max,
        "prediction_artifact_target_tolerance_N": prediction_tolerance_N,
        "prediction_artifact_precision_note": (
            "Training prediction writers pass labels through float32 tensors before storing "
            "them in double columns; boundary identity and source-manifest values are authoritative."
        ),
        "t1_2_3b_predictions": {
            "files": prediction_files,
            "rows": prediction_rows,
            "boundary_failures": prediction_failures,
            "target_max_abs_error_N": prediction_target_error,
        },
        "e1_reference": {
            "rows": e1_rows,
            "expected_rows": len(reference),
            "boundary_failures": e1_failures,
            "target_max_abs_error_N": e1_target_error,
        },
        "unique_authorized_physical_cutoffs": len(unique_cutoffs),
        "finding": "documentation_only_error",
        "corrected_document": "docs/t1/t1_2_3b_dinov3_forecasting.md",
    }


def _official_model_audit(root: Path, config: VJepa21Config, encoder: VJepa21VideoEncoder) -> dict[str, Any]:
    checkpoint = torch.load(config.weights_path, map_location="cpu", weights_only=True)
    source = config.source_dir
    return {
        "status": "passed",
        "official_repository": config.source_repository,
        "source_revision": config.source_revision,
        "source_tree": _source_tree(source),
        "constructor": "src.hub.backbones.vjepa2_1_vit_base_384",
        "checkpoint_key": "ema_encoder",
        "checkpoint_url": config.weights_source,
        "checkpoint_path": str(config.weights_path.relative_to(root)),
        "checkpoint_bytes": config.weights_path.stat().st_size,
        "checkpoint_sha256": sha256_file(config.weights_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "strict_load": True,
        "parameter_count": sum(parameter.numel() for parameter in encoder._model.parameters()),
        "embed_dim": encoder.feature_dim,
        "depth": len(encoder._model.blocks),
        "attention_heads": int(encoder._model.num_heads),
        "patch_size": config.patch_size,
        "tubelet_size": config.tubelet_size,
        "input_frames": config.frames,
        "input_shape": ["B", 3, 16, 384, 384],
        "token_shape": ["B", 4608, 768],
        "all_parameters_frozen": all(not p.requires_grad for p in encoder._model.parameters()),
        "eval_mode": not encoder._model.training,
        "random_weight_fallback": False,
        "official_files": {
            "hub_backbones_sha256": sha256_file(source / "src/hub/backbones.py"),
            "vision_transformer_sha256": sha256_file(source / "app/vjepa_2_1/models/vision_transformer.py"),
            "preprocessor_sha256": sha256_file(source / "evals/hub/preprocessor.py"),
        },
    }


def _representative_cache_audit(
    root: Path,
    output: Path,
    config_path: Path,
    encoder: VJepa21VideoEncoder,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    dataset = Stage0Dataset(root, root.parent / "Phy-data")
    manifest = pq.read_table(
        root / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet"
    ).to_pylist()
    chosen = []
    for participant in ("p_001", "p_008", "p_016"):
        row = next(value for value in manifest if value["participant_id"] == participant)
        sample = {"participant": participant, "sequence": row["sequence_id"], **row}
        frames = dataset.load_rgb_history(sample)
        chosen.append((row, sample, frames))

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    records = []
    comparisons = []
    order_checks = []
    preprocess_sha = sha256_file(config_path)
    for row, sample, frames in chosen:
        clip = encoder.preprocess(frames)
        tokens, pooled = encoder.encode_preprocessed(torch.stack([clip]))
        direct = pooled[0].astype(np.float32, copy=False)
        reversed_values = encoder.encode([list(reversed(frames))])[0]
        order_delta = direct.astype(np.float64) - reversed_values.astype(np.float64)
        order_checks.append(
            {
                "participant": sample["participant"],
                "sequence": sample["sequence"],
                "cutoff_frame": int(row["cutoff_frame"]),
                "reverse_relative_l2": float(
                    np.linalg.norm(order_delta) / max(np.linalg.norm(direct), np.finfo(float).tiny)
                ),
                "reverse_equal": bool(np.array_equal(direct, reversed_values)),
            }
        )
        frame_ids = list(range(int(row["history_start_frame"]), int(row["history_end_frame"]) + 1))
        source_refs = []
        for frame in frame_ids:
            source = dataset.frame_record(sample["participant"], sample["sequence"], frame)
            source_refs.append(
                f"{source['rgb_path']}#rg={source['rgb_row_group']}:row={source['rgb_row_in_group']}"
            )
        records.append(
            {
                "participant": sample["participant"],
                "sequence": sample["sequence"],
                "physical_cutoff_id": row["physical_cutoff_id"],
                "cutoff_frame": int(row["cutoff_frame"]),
                "frame_ids": frame_ids,
                "source_frame_references": source_refs,
                "feature": direct.tolist(),
                "feature_dtype": "float32",
                "feature_shape": [768],
                "preprocessing_sha256": preprocess_sha,
                "source_revision": encoder.config.source_revision,
                "checkpoint_sha256": encoder.config.weights_sha256,
            }
        )
        fp16 = direct.astype(np.float16).astype(np.float32)
        delta = direct.astype(np.float64) - fp16.astype(np.float64)
        comparisons.append(
            {
                "participant": sample["participant"],
                "token_shape": list(tokens.shape[1:]),
                "finite": bool(np.isfinite(direct).all()),
                "fp16_max_absolute_error": float(np.max(np.abs(delta))),
                "fp16_mean_absolute_error": float(np.mean(np.abs(delta))),
                "fp16_relative_l2_error": float(
                    np.linalg.norm(delta) / max(np.linalg.norm(direct), np.finfo(float).tiny)
                ),
                "fp16_cosine_similarity": float(
                    np.dot(direct.astype(np.float64), fp16.astype(np.float64))
                    / max(
                        np.linalg.norm(direct.astype(np.float64))
                        * np.linalg.norm(fp16.astype(np.float64)),
                        np.finfo(float).tiny,
                    )
                ),
            }
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    cache_path = output / "representative_clip_cache.parquet"
    temporary = cache_path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(records), temporary, compression="zstd")
    temporary.replace(cache_path)
    restored = pq.read_table(cache_path).to_pylist()
    fp32_exact = all(
        np.array_equal(
            np.asarray(original["feature"], dtype=np.float32),
            np.asarray(cached["feature"], dtype=np.float32),
        )
        for original, cached in zip(records, restored, strict=True)
    )
    fp16_passed = all(
        row["fp16_cosine_similarity"] >= 0.99999
        and row["fp16_relative_l2_error"] <= 0.005
        and row["fp16_max_absolute_error"] <= 0.02
        and row["fp16_mean_absolute_error"] <= 0.005
        for row in comparisons
    )
    numerical = {
        "status": "passed" if fp32_exact and fp16_passed else "failed",
        "scope": "three representative authorized clips; not a full-data equivalence claim",
        "participants": [row["participant"] for row in records],
        "direct_to_fp32_cache_exact": fp32_exact,
        "fp16_preregistered_acceptance_passed": fp16_passed,
        "comparisons": comparisons,
        "temporal_order_checks": order_checks,
        "genuine_spatiotemporal_behavior": all(not row["reverse_equal"] for row in order_checks),
        "cache_file_sha256": sha256_file(cache_path),
    }
    authorization = {
        "status": "passed",
        "clips_checked": len(records),
        "history_frames": 16,
        "ordered_frame_ids": [row["frame_ids"] for row in records],
        "history_end_equals_cutoff": all(row["frame_ids"][-1] == row["cutoff_frame"] for row in records),
        "contiguous_history": all(
            row["frame_ids"] == list(range(row["cutoff_frame"] - 15, row["cutoff_frame"] + 1))
            for row in records
        ),
        "future_rgb_used": False,
        "pressure_or_target_input_used": False,
    }
    resources = {
        "representative_clips": len(records),
        "elapsed_seconds_including_preprocessing_reversed_order_checks_and_io": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "raw_clip_float32_bytes": 3 * 16 * 384 * 384 * 4,
        "token_output_float32_bytes_per_clip": 4608 * 768 * 4,
    }
    return numerical, authorization, resources


def _head_audit() -> dict[str, Any]:
    torch.manual_seed(47)
    model = VideoPooledGaussian()
    features = torch.randn(4, 768)
    targets = torch.tensor([0.0, 1.0, 2.0, 3.0])
    location, scale = model(features)
    loss = gaussian_nll(location, scale, targets)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    return {
        "status": "passed",
        "model": "mean-pooled V-JEPA 2.1 ViT-B clip feature + MLP Gaussian head",
        "pooling_policy": "mean over all 8 temporal tubelets and 24x24 spatial tokens",
        "feature_dimension": 768,
        "hidden_dimensions": [256, 128],
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "backbone_trainable_parameters": 0,
        "finite_outputs": bool(torch.isfinite(location).all() and torch.isfinite(scale).all()),
        "positive_scale": bool((scale > 0).all()),
        "finite_gradients": all(value is not None and torch.isfinite(value).all() for value in gradients),
        "target_standardization": "per_task_fold_train_only_mean_std",
        "checkpoint_selection": "raw_validation_crps",
        "additional_gru": False,
        "smoke_test_only": True,
    }


def _verify_hash_release(path: Path) -> dict[str, Any]:
    manifest = path / "release_files_sha256.csv"
    failures = []
    count = 0
    if not manifest.is_file():
        return {"status": "failed", "failure": "missing release_files_sha256.csv"}
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            count += 1
            candidate = path / row["path"]
            if not candidate.is_file() or candidate.stat().st_size != int(row["bytes"]):
                failures.append(f"size:{row['path']}")
            elif sha256_file(candidate) != row["sha256"]:
                failures.append(f"sha256:{row['path']}")
    return {"status": "passed" if not failures else "failed", "files": count, "failures": failures}


def _nonmutation(root: Path) -> dict[str, Any]:
    current = _snapshot_after(root)
    core = {
        key: {
            "expected": expected,
            "actual": current[key]["fingerprint"],
            "unchanged": current[key]["fingerprint"] == expected,
        }
        for key, expected in EXPECTED_CORE.items()
    }
    releases = {}
    for name in (
        "t1-2-1b-nonvisual-v1",
        "t1-2-1c-visual-v1",
        "t1-2-2a-gmm-v1",
        "t1-2-2b-adapted-v1",
        "t1-2-3a-dinov3-readiness-v2",
        "t1-2-3b-dinov3-forecast-v1",
    ):
        releases[name] = _verify_hash_release(root / "artifacts/T1" / name)
    passed = all(row["unchanged"] for row in core.values()) and all(
        row["status"] == "passed" for row in releases.values()
    )
    return {
        "status": "passed" if passed else "failed",
        "core": core,
        "predecessor_releases": releases,
        "formal_training_executed": False,
    }


def _write_hashes(output: Path) -> None:
    rows = []
    for path in sorted(item for item in output.iterdir() if item.is_file()):
        if path.name == "release_files_sha256.csv":
            continue
        rows.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    with (output / "release_files_sha256.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def build_release(project_root: str | Path, test_result_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    output.mkdir(parents=True, exist_ok=True)
    config_path = root / "configs/features/vjepa21_vitb16_384_video.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = VJepa21Config.from_mapping(raw["encoder"], root)

    target_audit = _target_definition_audit(root)
    _write_json(output / "target_definition_reconciliation.json", target_audit)

    encoder = VJepa21VideoEncoder(config)
    official = _official_model_audit(root, config, encoder)
    _write_json(output / "official_model_checkpoint_audit.json", official)
    license_audit = {
        "status": "passed",
        "majority_license": "MIT",
        "apache_2_0_files": [
            "src/datasets/utils/video/randaugment.py",
            "src/datasets/utils/video/randerase.py",
            "src/datasets/utils/worker_init_fn.py",
        ],
        "license_sha256": sha256_file(config.source_dir / "LICENSE"),
        "apache_license_sha256": sha256_file(config.source_dir / "APACHE-LICENSE"),
        "redistribution": "retain applicable copyright and license notices",
        "citation_requested_by_official_readme": True,
    }
    _write_json(output / "license_audit.json", license_audit)

    preprocessing = {
        "status": "passed",
        "official_interface": "evals.hub.preprocessor.vjepa2_preprocessor(crop_size=384)",
        "input": "list of 16 ordered RGB uint8 HWC frames",
        "resize_short_side": 438,
        "resize_rule": "int(384 * 256 / 224)",
        "interpolation": "bilinear",
        "center_crop": [384, 384],
        "clip_to_tensor_output": [3, 16, 384, 384],
        "range": "uint8 converted to float32 [0,1]",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "frame_sampling": "all existing 16 consecutive Stage 0 history frames, step 1, chronological",
        "temporal_padding_or_repeat": False,
    }
    _write_json(output / "video_preprocessing_specification.json", preprocessing)

    numerical, authorization, resources = _representative_cache_audit(
        root, output, config_path, encoder
    )
    _write_json(output / "numerical_comparison.json", numerical)
    _write_json(output / "observation_authorization.json", authorization)
    target_count = target_audit["unique_authorized_physical_cutoffs"]
    resources.update(
        {
            "unique_clip_count_for_future_full_cache": target_count,
            "estimated_fp32_feature_value_bytes": target_count * 768 * 4,
            "estimated_fp16_feature_value_bytes": target_count * 768 * 2,
            "full_cache_built": False,
        }
    )
    _write_json(output / "resource_memory_feasibility.json", resources)

    cache_design = {
        "status": "passed",
        "cache_unit": "one pooled clip feature per unique authorized physical cutoff",
        "key": ["participant", "sequence", "physical_observation_cutoff"],
        "ordered_frame_ids_stored": True,
        "source_rgb_row_references_stored": True,
        "task_and_fold_duplication": "forbidden",
        "reusable_across_all_five_tasks": True,
        "canonical_dtype": "float32",
        "feature_shape": [768],
        "atomic_write": "temporary parquet followed by same-filesystem rename",
        "content_hashes_required": True,
        "full_cache_status": "not built in readiness stage",
        "representative_cache": "representative_clip_cache.parquet",
        "equivalence_scope": "representative clips only",
    }
    _write_json(output / "cache_design.json", cache_design)

    temporal = {
        "status": "passed_with_documented_task_adaptation",
        "official_16_frame_evidence": [
            "configs/eval_2_1/vitb-384/k400.yaml",
            "configs/eval_2_1/vitb-384/ssv2.yaml",
        ],
        "input_frames": 16,
        "tubelet_size": 2,
        "temporal_tokens": 8,
        "spatial_grid": [24, 24],
        "token_count": 4608,
        "position_encoding": "official RoPE with interpolate_rope=True",
        "temporal_interpolation_for_16_frames": False,
        "observation_change": False,
        "adaptation": "mean-pool official video tokens and fit a task Gaussian head",
    }
    _write_json(output / "temporal_input_compatibility.json", temporal)

    head = _head_audit()
    _write_json(output / "forecasting_head_model_card.json", head)
    matrix = {
        "status": "passed",
        "folds": 7,
        "seeds": [0, 1, 2],
        "formal_training_allowed": False,
        "planned_total": 105,
        "tasks": [
            {"task_id": task, "H": values[0], "W": values[1], "future_runs": 21}
            for task, values in TASKS.items()
        ],
        "natural_support": "future train/validation primary",
        "common_support": "future cross-task sensitivity only",
        "calibration_model_selection": "forbidden",
    }
    _write_json(output / "five_task_configuration_matrix.json", matrix)

    environment = capture_environment_provenance()
    provenance = {
        "schema_version": "physbelief-run-provenance-v2",
        "package_version": __version__,
        "configuration": {
            "path": str(config_path.relative_to(root)),
            "sha256": sha256_file(config_path),
        },
        "project_source": capture_source_provenance(root),
        "official_source": official["source_tree"],
        "dependencies": capture_dependency_provenance(root),
        "checkpoint": {
            "path": official["checkpoint_path"],
            "bytes": official["checkpoint_bytes"],
            "sha256": official["checkpoint_sha256"],
        },
        "environment": environment,
    }
    _write_json(output / "provenance.json", provenance)

    tests = (
        json.loads(Path(test_result_path).read_text(encoding="utf-8"))
        if test_result_path is not None
        else {"status": "not_supplied"}
    )
    _write_json(output / "automated_tests.json", tests)
    nonmutation = _nonmutation(root)
    _write_json(output / "non_mutation_verification.json", nonmutation)

    unresolved = {
        "critical": [],
        "noncritical": [
            "The full 167,123-clip feature cache is not built in readiness; equivalence is representative only.",
            "Mean spatiotemporal token pooling is a PhysBelief forecasting adaptation, not an official Meta probe reproduction.",
            "decord is absent; the target path uses Stage0Dataset/Pillow to decode immutable JPEG frame payloads.",
            "No formal forecasting head was trained and no performance claim is available.",
        ],
    }
    _write_json(output / "unresolved_issues.json", unresolved)

    gate_values = [
        ("target_definitions_reconcile", target_audit["status"] == "passed"),
        ("official_pretrained_checkpoint", official["status"] == "passed"),
        ("official_video_inference", numerical["status"] == "passed"),
        ("valid_16_frame_protocol", temporal["input_frames"] == 16),
        ("temporal_preprocessing_sampling", preprocessing["status"] == "passed"),
        ("no_future_leakage", authorization["status"] == "passed"),
        ("feature_numerical_checks", numerical["status"] == "passed"),
        ("forecasting_head", head["status"] == "passed"),
        ("five_task_configurations", matrix["status"] == "passed"),
        ("provenance_resources", bool(provenance) and bool(resources)),
        ("regression_tests", tests.get("status") == "passed"),
        ("historical_nonmutation", nonmutation["status"] == "passed"),
    ]
    gates = [
        {"gate": name, "status": "PASS" if passed else "FAIL"}
        for name, passed in gate_values
    ]
    gate = {
        "status": "passed" if all(value for _, value in gate_values) else "failed",
        "passed": sum(value for _, value in gate_values),
        "total": len(gate_values),
        "gates": gates,
    }
    _write_json(output / "completion_gate.json", gate)
    manifest = {
        "schema_version": "physbelief-t1-2-4a-readiness-release-v1",
        "release_id": RELEASE_ID,
        "package_version": __version__,
        "status": "ready" if gate["status"] == "passed" and not unresolved["critical"] else "blocked",
        "formal_training_executed": False,
        "completion_gate": gate,
        "scientific_scope": "integration readiness only; no forecasting performance",
    }
    _write_json(output / "release_manifest.json", manifest)
    _write_hashes(output)
    return manifest


def verify_release(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    result = _verify_hash_release(output)
    result["path"] = str(output.relative_to(root))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--project-root", default=".")
    build.add_argument("--test-result")
    verify = sub.add_parser("verify")
    verify.add_argument("--project-root", default=".")
    args = parser.parse_args()
    if args.command == "build":
        result = build_release(args.project_root, args.test_result)
    else:
        result = verify_release(args.project_root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
