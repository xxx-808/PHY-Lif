"""Engineering validation for E1.5a raw-RGB and prefix-cache adaptation paths."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physbelief.data.dataset import Stage0Dataset
from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models.visual import gaussian_nll
from physbelief.training.batches import TargetStandardizer
from physbelief.training.e1_adapted import E1AdaptedTrainer
from physbelief.training.e1_adapted_prefix import E1PrefixAdaptedTrainer

from .dinov2 import preprocess_dinov2_image

CONSISTENCY_TOLERANCES = {
    "location_standardized_absolute": 0.02,
    "scale_standardized_absolute": 0.02,
    "nll_standardized_absolute": 0.05,
    "gradient_relative_l2": 0.10,
    "gradient_cosine_minimum": 0.995,
}


def _gradient_vector(parameters: list[tuple[str, torch.nn.Parameter]]) -> np.ndarray:
    values = []
    for name, parameter in parameters:
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        gradient = parameter.grad.detach()
        if not bool(torch.isfinite(gradient).all()):
            raise RuntimeError(f"non-finite gradient for {name}")
        values.append(gradient.float().reshape(-1).cpu().numpy())
    return np.concatenate(values)


def _gradient_comparison(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = left - right
    left_norm = float(np.linalg.norm(left.astype(np.float64)))
    right_norm = float(np.linalg.norm(right.astype(np.float64)))
    difference_norm = float(np.linalg.norm(difference.astype(np.float64)))
    denominator = max(left_norm, right_norm, np.finfo(np.float64).tiny)
    cosine_denominator = max(
        left_norm * right_norm, np.finfo(np.float64).tiny
    )
    return {
        "raw_path_l2_norm": left_norm,
        "cache_path_l2_norm": right_norm,
        "difference_l2_norm": difference_norm,
        "relative_l2": difference_norm / denominator,
        "cosine_similarity": float(
            np.dot(left.astype(np.float64), right.astype(np.float64))
            / cosine_denominator
        ),
        "maximum_absolute_difference": float(np.max(np.abs(difference))),
    }


def validate_bf16_adaptation_consistency(
    project_root: str | Path,
    raw_data_root: str | Path,
    protocol: ExperimentProtocol,
    *,
    fold_id: str = "dev_fold_00",
    sample_index: int = 0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compare raw RGB and cached FP32-prefix prediction and suffix gradients."""
    project_root = Path(project_root).resolve()
    raw_data_root = Path(raw_data_root).resolve()
    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("BF16 adaptation consistency requires CUDA")
    raw_trainer = E1AdaptedTrainer(
        project_root, raw_data_root, protocol, device=device
    )
    cache_trainer = E1PrefixAdaptedTrainer(
        project_root, raw_data_root, protocol, device=device
    )
    dataset = Stage0Dataset(project_root, raw_data_root)
    fold = dataset.for_fold(fold_id)
    validation = fold.forecast_samples("validation")
    if not 0 <= sample_index < validation.num_rows:
        raise IndexError("consistency sample index is outside the validation manifest")
    row = validation.slice(sample_index, 1).to_pylist()[0]
    images = dataset.load_rgb_history(row)
    if len(images) != 16:
        raise RuntimeError("consistency sample does not have 16 authorized RGB frames")
    pixels = np.stack(
        [
            preprocess_dinov2_image(
                image,
                resize_shorter_edge=raw_trainer.dino_config.resize_shorter_edge,
                crop_size=raw_trainer.dino_config.crop_size,
            )
            for image in images
        ]
    )
    cached = cache_trainer.prefix_store.load(row["participant"], row["sequence"])
    start = int(row["history_start_frame"])
    end = int(row["history_end_frame"])
    left = int(np.searchsorted(cached.frames, start))
    right = int(np.searchsorted(cached.frames, end, side="right"))
    if not np.array_equal(cached.frames[left:right], np.arange(start, end + 1)):
        raise RuntimeError("cached consistency history does not match authorized frames")
    prefix_tokens = np.array(cached.tokens[left:right], dtype=np.float32, copy=True)

    torch.manual_seed(0)
    raw_model = raw_trainer._model()
    torch.manual_seed(0)
    cache_model = cache_trainer._model()
    raw_suffix = raw_model.backbone.backbone.blocks[
        -int(protocol.model["adapted_gru"]["trainable_final_blocks"]) :
    ]
    cache_model.backbone.blocks.load_state_dict(raw_suffix.state_dict())
    cache_model.backbone.norm.load_state_dict(raw_model.backbone.backbone.norm.state_dict())
    cache_model.temporal.load_state_dict(raw_model.temporal.state_dict())
    raw_model.train()
    cache_model.train()

    train_targets = np.asarray(
        fold.forecast_samples("train")["target_force_N"], dtype=np.float64
    )
    standardizer = TargetStandardizer.fit(train_targets)
    target_standardized = (
        float(row["target_force_N"]) - standardizer.mean_N
    ) / standardizer.scale_N
    target = torch.tensor([target_standardized], device=torch_device)
    positions = torch.arange(16, device=torch_device).unsqueeze(0)

    def run_path(model: torch.nn.Module, inputs: np.ndarray) -> tuple[float, float, float]:
        model.zero_grad(set_to_none=True)
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        tensor = torch.from_numpy(inputs).to(torch_device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            location, scale = model(tensor, positions)
            loss = gaussian_nll(location.float(), scale.float(), target.float())
        loss.backward()
        return float(location.item()), float(scale.item()), float(loss.item())

    raw_location, raw_scale, raw_nll = run_path(raw_model, pixels)
    cache_location, cache_scale, cache_nll = run_path(cache_model, prefix_tokens)

    raw_tail_parameters = list(raw_suffix.named_parameters()) + [
        (f"norm.{name}", value)
        for name, value in raw_model.backbone.backbone.norm.named_parameters()
    ]
    cache_tail_parameters = list(cache_model.backbone.blocks.named_parameters()) + [
        (f"norm.{name}", value)
        for name, value in cache_model.backbone.norm.named_parameters()
    ]
    if [name for name, _ in raw_tail_parameters] != [
        name for name, _ in cache_tail_parameters
    ]:
        raise RuntimeError("raw and cache tail parameter names do not align")
    tail_gradient = _gradient_comparison(
        _gradient_vector(raw_tail_parameters),
        _gradient_vector(cache_tail_parameters),
    )
    temporal_gradient = _gradient_comparison(
        _gradient_vector(list(raw_model.temporal.named_parameters())),
        _gradient_vector(list(cache_model.temporal.named_parameters())),
    )
    differences = {
        "location_standardized_absolute": abs(raw_location - cache_location),
        "scale_standardized_absolute": abs(raw_scale - cache_scale),
        "nll_standardized_absolute": abs(raw_nll - cache_nll),
        "location_N_absolute": abs(raw_location - cache_location)
        * standardizer.scale_N,
        "scale_N_absolute": abs(raw_scale - cache_scale) * standardizer.scale_N,
    }
    checks = {
        "location": differences["location_standardized_absolute"]
        <= CONSISTENCY_TOLERANCES["location_standardized_absolute"],
        "scale": differences["scale_standardized_absolute"]
        <= CONSISTENCY_TOLERANCES["scale_standardized_absolute"],
        "nll": differences["nll_standardized_absolute"]
        <= CONSISTENCY_TOLERANCES["nll_standardized_absolute"],
        "tail_gradient_relative_l2": tail_gradient["relative_l2"]
        <= CONSISTENCY_TOLERANCES["gradient_relative_l2"],
        "tail_gradient_cosine": tail_gradient["cosine_similarity"]
        >= CONSISTENCY_TOLERANCES["gradient_cosine_minimum"],
        "temporal_gradient_relative_l2": temporal_gradient["relative_l2"]
        <= CONSISTENCY_TOLERANCES["gradient_relative_l2"],
        "temporal_gradient_cosine": temporal_gradient["cosine_similarity"]
        >= CONSISTENCY_TOLERANCES["gradient_cosine_minimum"],
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "audit_timing": "post_formal_training_engineering_validation",
        "autocast_dtype": "bfloat16",
        "fold_id": fold_id,
        "sample_id": row["sample_id"],
        "participant": row["participant"],
        "sequence": row["sequence"],
        "history_start_frame": start,
        "history_end_frame": end,
        "target_standardizer": {
            "mean_N": standardizer.mean_N,
            "scale_N": standardizer.scale_N,
        },
        "raw_path": {
            "location_standardized": raw_location,
            "scale_standardized": raw_scale,
            "nll_standardized": raw_nll,
            "location_N": raw_location * standardizer.scale_N + standardizer.mean_N,
            "scale_N": raw_scale * standardizer.scale_N,
            "nll_N": raw_nll + math.log(standardizer.scale_N),
        },
        "cache_path": {
            "location_standardized": cache_location,
            "scale_standardized": cache_scale,
            "nll_standardized": cache_nll,
            "location_N": cache_location * standardizer.scale_N + standardizer.mean_N,
            "scale_N": cache_scale * standardizer.scale_N,
            "nll_N": cache_nll + math.log(standardizer.scale_N),
        },
        "absolute_differences": differences,
        "tail_gradient": tail_gradient,
        "temporal_gradient": temporal_gradient,
        "tolerances_frozen_before_execution": CONSISTENCY_TOLERANCES,
        "checks": checks,
    }


def audit_e1_5a_resources(
    project_root: str | Path,
    protocol: ExperimentProtocol,
    *,
    benchmark_sequences: int = 4,
) -> dict[str, Any]:
    """Audit shared storage, dense-sample use, and host cache-read throughput."""
    project_root = Path(project_root).resolve()
    cache_root = project_root / protocol.input["prefix_token_cache"]
    token_paths = sorted((cache_root / "tokens").glob("p_*/*.tokens.npy"))
    cache_paths = [path for path in cache_root.rglob("*") if path.is_file()]
    token_logical_bytes = sum(path.stat().st_size for path in token_paths)
    token_allocated_bytes = sum(path.stat().st_blocks * 512 for path in token_paths)
    cache_logical_bytes = sum(path.stat().st_size for path in cache_paths)
    cache_allocated_bytes = sum(path.stat().st_blocks * 512 for path in cache_paths)
    raw_root = (project_root / protocol.input["raw_rgb_root"]).resolve()
    with (raw_root / "MANIFEST_SHA256.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        raw_dataset_bytes = sum(int(row["bytes"]) for row in csv.DictReader(handle))
    selected = token_paths[:benchmark_sequences]
    read_bytes = 0
    checksum = 0.0
    started = time.perf_counter()
    for path in selected:
        values = np.load(path, mmap_mode="r")
        copied = np.array(values, copy=True)
        read_bytes += copied.nbytes
        checksum += float(copied.reshape(-1)[:: max(1, copied.size // 1024)].sum())
    read_seconds = time.perf_counter() - started

    model_root = project_root / protocol.run["artifact_root"] / "models"
    run_rows = []
    formal_seed_directories = {
        f"seed_{int(seed)}" for seed in protocol.run["seeds"]
    }
    for run_path in sorted(
        (model_root / "adapted_temporal_gru_gaussian").glob(
            "dev_fold_*/seed_*/run.json"
        )
    ):
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run_path.parent.name not in formal_seed_directories:
            continue
        result = json.loads(
            (run_path.parent / "result.json").read_text(encoding="utf-8")
        )
        run_rows.append(
            {
                "run_id": run["run_id"],
                "sample_limit": run["model_configuration"]["sample_limit"],
                "dense_window_weighting": run["model_configuration"][
                    "dense_window_weighting"
                ],
                "elapsed_seconds": float(result["elapsed_seconds"]),
                "encoded_frame_count": int(result["encoded_frame_count"]),
                "optimizer_steps": int(result["optimizer_steps"]),
                "peak_cuda_reserved_bytes": int(result["peak_cuda_reserved_bytes"]),
            }
        )
    if len(run_rows) != 21:
        raise RuntimeError(f"expected 21 formal E1.5a runs, found {len(run_rows)}")
    dense_samples = all(
        row["sample_limit"] is None
        and row["dense_window_weighting"] == "uniform"
        for row in run_rows
    )
    effective_rates = [
        row["encoded_frame_count"] / row["elapsed_seconds"] for row in run_rows
    ]
    return {
        "status": "passed" if dense_samples else "failed",
        "audit_timing": "post_formal_training_engineering_validation",
        "cache_role": "compute_reuse_not_storage_compression",
        "cache": {
            "root": str(cache_root),
            "shared_single_copy_across_folds": True,
            "token_dtype": "float32",
            "sequence_sharded": True,
            "lazy_loading": "numpy_mmap_read_only",
            "lru_sequence_references": 2,
            "token_file_count": len(token_paths),
            "token_logical_bytes": token_logical_bytes,
            "token_allocated_bytes": token_allocated_bytes,
            "total_cache_logical_bytes": cache_logical_bytes,
            "total_cache_allocated_bytes": cache_allocated_bytes,
            "raw_dataset_manifest_bytes": raw_dataset_bytes,
            "cache_to_raw_logical_size_ratio": cache_logical_bytes
            / raw_dataset_bytes,
        },
        "read_benchmark": {
            "scope": "representative_host_read_with_uncontrolled_os_page_cache",
            "sequence_count": len(selected),
            "bytes_copied": read_bytes,
            "elapsed_seconds": read_seconds,
            "throughput_GB_per_second": read_bytes / read_seconds / 1.0e9,
            "checksum_guard": checksum,
        },
        "formal_training": {
            "run_count": len(run_rows),
            "all_dense_windows_used": dense_samples,
            "sample_limit_values": sorted(
                {str(row["sample_limit"]) for row in run_rows}
            ),
            "total_gpu_hours": sum(row["elapsed_seconds"] for row in run_rows)
            / 3600.0,
            "maximum_peak_cuda_reserved_bytes": max(
                row["peak_cuda_reserved_bytes"] for row in run_rows
            ),
            "effective_encoded_frames_per_second": {
                "minimum": min(effective_rates),
                "mean": float(np.mean(effective_rates)),
                "maximum": max(effective_rates),
                "definition": "encoded_frame_count / full_run_elapsed_seconds",
            },
            "gpu_utilization": {
                "status": "not_recorded_during_formal_runs",
                "reason": "no time-series GPU telemetry was enabled",
                "retroactive_inference_allowed": False,
            },
        },
    }
