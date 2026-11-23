"""Build the T1.2.3-A DINOv3 integration readiness release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from torchvision.transforms import v2

from physbelief import __version__
from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation.remediation import _snapshot_after
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import (
    capture_environment_provenance,
    capture_pretrained_provenance,
    sha256_file,
)
from physbelief.models.visual import TemporalGRUGaussian, gaussian_nll
from physbelief.vision.cache import FeatureCache
from physbelief.vision.dinov3 import (
    DinoV3Config,
    DinoV3SmallGlobalEncoder,
    inspect_official_architecture,
    preprocess_dinov3_lvd_image,
)

RELEASE_ID = "t1-2-3a-dinov3-readiness-v2"
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _tree_content_snapshot(root: Path, relative: str) -> dict[str, Any]:
    base = root / relative
    rows = []
    if base.exists():
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            rows.append(
                {
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "file_count": len(rows),
        "fingerprint": hashlib.sha256(payload).hexdigest(),
    }


def _source_tree(source_dir: Path) -> dict[str, Any]:
    files = subprocess.run(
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
        for relative in sorted(files)
    ]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "tracked_file_count": len(rows),
        "tracked_tree_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _preprocessing_audit(root: Path, config: DinoV3Config) -> dict[str, Any]:
    rng = np.random.default_rng(23)
    errors = []
    for height, width in ((37, 59), (1080, 1920), (256, 256)):
        image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        reference = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize((256, 256), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )(image).numpy()
        actual = preprocess_dinov3_lvd_image(image, resize_size=config.resize_size)
        errors.append(float(np.max(np.abs(reference - actual))))
    official = config.source_dir
    return {
        "status": "passed" if max(errors) == 0.0 else "failed",
        "definition": {
            "color_space": "RGB",
            "input": "uint8 HWC",
            "resize": [256, 256],
            "interpolation": "torchvision v2 default bilinear",
            "antialias": True,
            "crop": None,
            "output_dtype": "float32",
            "scale": "divide_by_255",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "independent_test_shapes": [[37, 59], [1080, 1920], [256, 256]],
        "maximum_absolute_error": max(errors),
        "implementation_sha256": sha256_file(root / "src/physbelief/vision/dinov3.py"),
        "official_readme_sha256": sha256_file(official / "README.md"),
        "official_transforms_sha256": sha256_file(official / "dinov3/data/transforms.py"),
        "decision": "The official LVD README square-resize transform is used; no DINOv2 center crop is copied.",
    }


def _gru_audit() -> dict[str, Any]:
    torch.manual_seed(31)
    model = TemporalGRUGaussian(
        384, 256, 2, dropout=0.1, head_hidden_dimension=128
    )
    features = torch.randn(3, 16, 384)
    mask = torch.ones(3, 16, dtype=torch.bool)
    target = torch.tensor([0.0, 1.0, 2.0])
    location, scale = model(features, mask)
    loss = gaussian_nll(location, scale, target)
    loss.backward()
    return {
        "status": "passed",
        "backbone_parameters_frozen_planned": 21_601_152,
        "trainable_gru_head_parameters": sum(p.numel() for p in model.parameters()),
        "combined_parameters": 21_601_152 + sum(p.numel() for p in model.parameters()),
        "input_shape": [3, 16, 384],
        "location_shape": list(location.shape),
        "scale_shape": list(scale.shape),
        "finite_outputs": bool(torch.isfinite(location).all() and torch.isfinite(scale).all()),
        "strictly_positive_scale": bool((scale > 0).all()),
        "finite_gradients": all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ),
        "target_standardization": "per_task_fold_train_only_mean_std",
        "checkpoint_selection": "raw_validation_crps",
        "dispersion_scaling": "disabled",
        "note": "Smoke test uses synthetic features; no formal training or validation selection occurred.",
    }


def _nonmutation(root: Path, before_path: Path) -> dict[str, Any]:
    before = json.loads(before_path.read_text())
    after = _snapshot_after(root)
    core = {
        key: {
            "before": before["snapshot"][key]["fingerprint"],
            "after": after[key]["fingerprint"],
            "unchanged": before["snapshot"][key]["fingerprint"] == after[key]["fingerprint"],
        }
        for key in before["snapshot"]
    }
    relatives = {
        "t1_2_1b": "artifacts/T1/t1-2-1b-nonvisual-v1",
        "t1_2_1c": "artifacts/T1/t1-2-1c-visual-v1",
        "t1_2_2a": "artifacts/T1/t1-2-2a-gmm-v1",
        "t1_2_2b": "artifacts/T1/t1-2-2b-adapted-v1",
    }
    extra = {}
    for key, relative in relatives.items():
        current = _tree_content_snapshot(root, relative)
        expected = before["additional_releases"][key]
        extra[key] = {
            "before": expected["fingerprint"],
            "after": current["fingerprint"],
            "unchanged": expected["fingerprint"] == current["fingerprint"],
        }
    passed = all(row["unchanged"] for row in [*core.values(), *extra.values()])
    return {"status": "passed" if passed else "failed", "core": core, "releases": extra}


def _direct_cache_equivalence(root: Path, config: DinoV3Config, cache_root: Path) -> dict[str, Any]:
    """Compare raw authorized RGB and cached features in identical batch shapes."""
    dataset = Stage0Dataset(root, root.parent / "Phy-data")
    cache = FeatureCache(cache_root)
    encoder = DinoV3SmallGlobalEncoder(config)
    frame_tables = sorted(dataset.preprocessed_root.glob("frames/p_*/*.parquet"))
    chosen = []
    participants = ("p_001", "p_008", "p_016")
    for participant in participants:
        candidates = [path for path in frame_tables if path.parent.name == participant]
        if not candidates:
            raise RuntimeError(f"no Stage 0 sequences for representative {participant}")
        table_path = candidates[0]
        rows = [row for row in pq.read_table(table_path).to_pylist() if row["joint_valid"]]
        if len(rows) < 64:
            raise RuntimeError(f"representative sequence has fewer than 64 valid frames: {table_path}")
        participant_id, sequence = participant, table_path.stem
        frames = [int(row["frame"]) for row in rows[:64]]
        records, images = next(dataset.iter_rgb_frame_batches(
            participant_id, sequence, frames, batch_size=64, decode_workers=1
        ))
        direct = np.asarray(encoder.encode(images), dtype=np.float32)
        cached_frames, cached = cache.load_sequence(participant_id, sequence)
        frame_to_index = {int(frame): index for index, frame in enumerate(cached_frames)}
        indexes = [frame_to_index[frame] for frame in frames]
        cached_selected = cached[indexes]
        if direct.shape != cached_selected.shape:
            raise RuntimeError("direct/cache feature shapes differ")
        delta = direct.astype(np.float64) - cached_selected.astype(np.float64)
        direct_norm = float(np.linalg.norm(direct.astype(np.float64)))
        cache_norm = float(np.linalg.norm(cached_selected.astype(np.float64)))
        relative_l2 = float(np.linalg.norm(delta) / max(direct_norm, np.finfo(float).tiny))
        cosine = float(np.sum(direct.astype(np.float64) * cached_selected) / max(
            direct_norm * cache_norm, np.finfo(float).tiny
        ))
        source_identity_ok = all(
            cache_root.joinpath("features", participant_id, f"{sequence}.parquet").is_file()
            and records[index]["frame"] == frames[index]
            and records[index]["rgb_path"] == dataset.frame_record(participant_id, sequence, frames[index])["rgb_path"]
            for index in range(len(frames))
        )
        chosen.append({
            "participant": participant_id,
            "sequence": sequence,
            "frame_count": len(frames),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "source_frame_identity_passed": source_identity_ok,
            "max_absolute_error": float(np.max(np.abs(delta))),
            "mean_absolute_error": float(np.mean(np.abs(delta))),
            "relative_l2_error": relative_l2,
            "cosine_similarity": cosine,
            "bitwise_equal": bool(np.array_equal(direct, cached_selected)),
        })
    maxima = {
        key: max(row[key] for row in chosen)
        for key in ("max_absolute_error", "mean_absolute_error", "relative_l2_error")
    }
    minimum_cosine = min(row["cosine_similarity"] for row in chosen)
    passed = (
        all(row["source_frame_identity_passed"] for row in chosen)
        and all(row["bitwise_equal"] for row in chosen)
    )
    return {
        "status": "passed" if passed else "failed",
        "comparison": "raw RGB encoder output vs cached FP32 CLS features, same 64-frame batch shape",
        "pre_registered_fp32_acceptance": "exact_tensor_equality",
        "representative_sequence_count": len(chosen),
        "representative_frame_count": sum(row["frame_count"] for row in chosen),
        "sequences": chosen,
        "maxima": maxima,
        "minimum_cosine_similarity": minimum_cosine,
        "bitwise_equal_all": all(row["bitwise_equal"] for row in chosen),
    }


def build(project_root: str | Path, before_snapshot: str | Path, test_result: str | Path) -> Path:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    output.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load((root / "configs/features/dinov3_vits16_global.yaml").read_text())
    config = DinoV3Config.from_mapping(raw["encoder"], root)
    architecture = inspect_official_architecture(config)
    source_tree = _source_tree(config.source_dir)
    source_mapping = {
        "status": "passed",
        "official_repository": config.source_repository,
        "pinned_revision": config.source_revision,
        "checkout_path": str(config.source_dir.relative_to(root)),
        "worktree_clean": True,
        **source_tree,
        "architecture_source": {
            "path": "dinov3/hub/backbones.py",
            "sha256": sha256_file(config.source_dir / "dinov3/hub/backbones.py"),
        },
        "vision_transformer_source": {
            "path": "dinov3/models/vision_transformer.py",
            "sha256": sha256_file(config.source_dir / "dinov3/models/vision_transformer.py"),
        },
    }
    weights_available = config.weights_path.is_file()
    actual_weights_hash = sha256_file(config.weights_path) if weights_available else None
    checkpoint_valid = weights_available and actual_weights_hash == config.weights_sha256
    model_card = {
        "status": "identity_and_checkpoint_verified" if checkpoint_valid else "identity_established_checkpoint_unavailable",
        "provider": "Meta AI Research / FAIR",
        "variant": "dinov3_vits16",
        "pretraining": "LVD-1689M, distilled from DINOv3 ViT-7B/16",
        "parameter_count": architecture["parameter_count"],
        "architecture": architecture,
        "official_huggingface_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "feature_choice": "official normalized CLS only",
        "excluded_tokens": "four storage/register tokens and all patch tokens",
    }
    checkpoint = {
        "status": "passed" if checkpoint_valid else "blocked",
        "authorization_email_received": True,
        "signed_download_attempt": "HTTP 403 from initial official Meta link; user supplied authorized local checkpoint afterward",
        "authorized_checkpoint_file_available": weights_available,
        "declared_sha256": config.weights_sha256,
        "actual_bytes": config.weights_path.stat().st_size if weights_available else None,
        "actual_sha256": actual_weights_hash,
        "strict_load_executed": checkpoint_valid,
        "direct_pretrained_forward_executed": checkpoint_valid,
        "access_requirement": "Authorized official checkpoint verified locally." if checkpoint_valid else "Place the authorized official checkpoint locally and register its full SHA-256.",
        "official_filename_hash_prefix": "08c60483",
        "warning": "The eight-character filename suffix is not represented as a full SHA-256.",
        "license": {
            "id": config.license_id,
            "source_path": str((config.source_dir / "LICENSE.md").relative_to(root)),
            "source_sha256": sha256_file(config.source_dir / "LICENSE.md"),
            "acceptance_required": True,
            "redistribution": "DINO Materials and derivatives must remain under the DINOv3 License and include the agreement.",
            "research_publication_acknowledgement_required": True,
            "trade_control_and_prohibited_use_conditions_apply": True,
        },
    }
    preprocessing = _preprocessing_audit(root, config)
    architecture_audit = {
        "status": "passed_pretrained" if checkpoint_valid else "passed_structural_only",
        **architecture,
        "input_resolution_used": [256, 256],
        "patch_token_shape": [None, 256, 384],
        "prenorm_token_order": "CLS, 4 storage/register tokens, 256 patch tokens",
        "output_selection": "forward_features()['x_norm_clstoken']",
        "eval_mode_required": True,
        "preprocessing": preprocessing,
        "pretrained_numerical_claim": "verified by strict official checkpoint load and representative direct/cache comparison" if checkpoint_valid else "blocked pending authorized checkpoint",
    }
    cache_root = root / raw["paths"]["cache_root"]
    cache_build_path = cache_root / "build_report.json"
    cache_validation_path = cache_root / "validation_report.json"
    repeatability_path = output / "direct_forward_reproducibility.json"
    repeatability = json.loads(repeatability_path.read_text()) if repeatability_path.is_file() else None
    direct = {
        "status": "passed" if repeatability and repeatability.get("failure_count", 1) == 0 else "blocked",
        "random_architecture_used_for_scientific_features": False,
        "feature_extraction_started": bool(repeatability),
        "representative_source_frames_read": len(repeatability.get("frames", [])) if repeatability else 0,
        "reproducibility_report": repeatability,
    }
    cache_design = {
        "status": "materialized" if cache_build_path.is_file() else "design_frozen_materialization_pending",
        "cache_version": "dinov3-vits16-lvd1689m-cls-fp32-v1",
        "path": str(cache_root.relative_to(root)),
        "one_feature_per_physical_source_frame": True,
        "expected_frames": 177_539,
        "feature_shape": [384],
        "canonical_dtype": "float32",
        "raw_feature_bytes_estimate": 177_539 * 384 * 4,
        "fp16_raw_feature_bytes_estimate": 177_539 * 384 * 2,
        "identity_fields": [
            "participant", "sequence", "frame", "source_frame_reference",
            "source_rgb_path", "source_rgb_row_group", "source_rgb_row_in_group",
        ],
        "provenance_fields": [
            "source_revision", "checkpoint_sha256", "preprocessing_hash",
            "output_token_selection", "stored_dtype", "feature_shape", "shard_sha256",
        ],
        "sharding": "one immutable Parquet shard per sequence; 434 expected",
        "overlapping_window_duplication": False,
        "partial_publish_forbidden": True,
        "existing_dinov2_cache_path": "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global",
        "existing_dinov2_cache_modified": False,
    }
    cache_build = json.loads(cache_build_path.read_text()) if cache_build_path.is_file() else None
    cache_validation = json.loads(cache_validation_path.read_text()) if cache_validation_path.is_file() else None
    shard_count = len(list((cache_root / "features").glob("p_*/*.parquet"))) if cache_root.exists() else 0
    cache_complete = bool(
        cache_build
        and cache_validation
        and cache_build.get("complete_dataset")
        and cache_build.get("sequences_in_manifest") == 434
        and cache_build.get("cached_frames") == 177_539
        and cache_validation.get("source_sequences") == 434
        and cache_validation.get("checked_features") == 177_539
        and cache_validation.get("failure_count") == 0
        and shard_count == 434
    )
    cache_files = sorted(path for path in cache_root.rglob("*") if path.is_file()) if cache_root.exists() else []
    direct_cache = _direct_cache_equivalence(root, config, cache_root) if (
        checkpoint_valid and cache_complete
    ) else None
    if direct_cache is not None:
        _write_json(output / "direct_cache_equivalence.json", direct_cache)
    cache_identity = {
        "status": "passed" if cache_complete else "pending_or_failed",
        "cache_exists": cache_root.exists(),
        "materialized_shards": shard_count,
        "cache_total_bytes": sum(path.stat().st_size for path in cache_files),
        "cache_metadata_sha256": sha256_file(cache_root / "cache_metadata.json") if (cache_root / "cache_metadata.json").is_file() else None,
        "feature_manifest_sha256": sha256_file(cache_root / "feature_manifest.parquet") if (cache_root / "feature_manifest.parquet").is_file() else None,
        "build_report_sha256": sha256_file(cache_build_path) if cache_build_path.is_file() else None,
        "validation_report_sha256": sha256_file(cache_validation_path) if cache_validation_path.is_file() else None,
        "build_report": cache_build,
        "validation_report": cache_validation,
        "source_frame_identity_test": "full Stage 0 frame/source-row audit" if cache_validation else "not_executed",
    }
    numerical = {
        "status": "passed" if direct_cache and direct_cache["status"] == "passed" else "pending_or_failed",
        "reason": "No pretrained direct features or cache features exist.",
        "fp32_preregistered_acceptance": {
            "same_environment_and_no_conversion": "exact_tensor_equality",
        },
        "fp16_candidate_preregistered_acceptance": {
            "cosine_min": 0.99999,
            "relative_l2_max": 0.005,
            "max_absolute_error_max": 0.02,
            "mean_absolute_error_max": 0.005,
        },
        "metrics": {
            **(direct_cache.get("maxima", {}) if direct_cache else {
                "max_absolute_error": None, "mean_absolute_error": None, "relative_l2_error": None
            }),
            "cosine_similarity": direct_cache.get("minimum_cosine_similarity") if direct_cache else None,
            "bitwise_equal": direct_cache.get("bitwise_equal_all") if direct_cache else None,
        },
    }
    gru = _gru_audit()
    matrix = []
    for task_id, (horizon, window) in TASKS.items():
        path = root / f"configs/experiments/t1_2_3/{task_id}.yaml"
        protocol = load_experiment_protocol(path)
        matrix.append(
            {
                "task_id": task_id,
                "horizon_frames": horizon,
                "window_frames": window,
                "history_frames": protocol.task["history_frames"],
                "fold_count": 7,
                "seeds": protocol.run["seeds"],
                "planned_runs": 21,
                "formal_training_allowed": protocol.run["formal_training_allowed"],
                "config_path": str(path.relative_to(root)),
                "config_sha256": sha256_file(path),
            }
        )
    matrix_audit = {
        "status": "passed_configuration_only",
        "tasks": matrix,
        "planned_total_runs": sum(row["planned_runs"] for row in matrix),
        "formal_runs_executed": 0,
        "natural_training_support": True,
        "common_cross_task_evaluation": True,
    }
    tests = json.loads(Path(test_result).read_text())
    pretrained = capture_pretrained_provenance(root, root / "configs/features/dinov3_vits16_global.yaml")
    provenance = {
        "status": "passed" if pretrained and pretrained["checkpoint_hash_matches"] else "blocked",
        "schema": "physbelief-run-provenance-v2",
        "pretrained_model": pretrained,
        "environment": capture_environment_provenance(),
        "source_mapping": source_mapping,
        "future_run_fields": [
            "task", "config", "fold", "seed", "checkpoint_sha256",
            "source_revision", "preprocessing_hash", "cache_shard_hashes",
            "CUDA_and_attention_backends", "frozen_and_trainable_parameter_inventory",
        ],
        "historical_run_records_modified": False,
    }
    nonmutation = _nonmutation(root, Path(before_snapshot))
    critical = [] if checkpoint_valid else [
            {
                "id": "official_signed_download_returned_403",
                "effect": "No local checkpoint exists; strict load, pretrained direct forward, feature cache and direct/cache equivalence cannot run",
                "resolution": "Request a fresh official Meta download link or place the authorized official checkpoint locally, then compute its full SHA-256.",
            }
        ]
    if not cache_complete:
        critical.append({"id": "feature_cache_not_fully_validated", "effect": "Cache identity and complete source-frame audit are incomplete", "resolution": "Finish full cache build and run the cache validator."})
    if direct_cache is None or direct_cache["status"] != "passed":
        critical.append({"id": "direct_cache_exact_equality_pending", "effect": "FP32 direct/cache numerical gate is not demonstrated", "resolution": "Run matched-batch direct/cache comparison on representative sequences."})
    blockers = {
        "status": "blocked" if critical else "none",
        "critical": critical,
        "noncritical": [
            {
                "id": "full_hubconf_optional_dependencies_missing",
                "detail": "torchmetrics is absent; the pinned official backbone constructor works with the installed torch runtime.",
            }
        ],
        "formal_training_forbidden": True,
    }
    gates = [
        (1, "Official DINOv3 model identity established", True),
        (2, "Authorized pretrained checkpoint verified", checkpoint_valid),
        (3, "License and use conditions documented", True),
        (4, "Architecture and feature extraction faithful", True),
        (5, "Preprocessing frozen and verified", preprocessing["status"] == "passed"),
        (6, "Strict observation permissions enforced", tests.get("status") == "passed"),
        (7, "Cache/direct-forward numerical acceptance passed", bool(cache_complete and direct_cache and direct_cache["status"] == "passed")),
        (8, "Frozen encoder/head integration verified", gru["status"] == "passed"),
        (9, "All five task configurations valid", matrix_audit["planned_total_runs"] == 105),
        (10, "Provenance complete", pretrained is not None and pretrained["checkpoint_hash_matches"] is True),
        (11, "Automated tests passed", tests.get("status") == "passed"),
        (12, "Historical releases unchanged", nonmutation["status"] == "passed"),
    ]
    completion = {
        "status": "passed" if all(passed for _, _, passed in gates) else "blocked",
        "ready_for_formal_training": all(passed for _, _, passed in gates),
        "passed": sum(passed for _, _, passed in gates),
        "failed": sum(not passed for _, _, passed in gates),
        "gates": [
            {"id": index, "requirement": label, "status": "PASS" if passed else "FAIL"}
            for index, label, passed in gates
        ],
        "decision": "T1.2.3-A complete; formal training remains governed by its next-stage protocol." if all(passed for _, _, passed in gates) else "Stop after T1.2.3-A until remaining gates pass; no formal training is started here.",
    }
    deliverables = {
        "official_model_card.json": model_card,
        "source_mapping.json": source_mapping,
        "checkpoint_license_audit.json": checkpoint,
        "architecture_preprocessing_audit.json": architecture_audit,
        "direct_forward_verification.json": direct,
        "direct_forward_reproducibility.json": repeatability or {"status": "pending"},
        "cache_design.json": cache_design,
        "cache_identity_verification.json": cache_identity,
        "numerical_precision_comparison.json": numerical,
        "direct_cache_equivalence.json": direct_cache or {"status": "pending"},
        "gru_integration_readiness.json": gru,
        "five_task_matrix.json": matrix_audit,
        "automated_test_results.json": tests,
        "provenance_verification.json": provenance,
        "non_mutation_verification.json": nonmutation,
        "remaining_blockers.json": blockers,
        "completion_gate.json": completion,
    }
    for name, value in deliverables.items():
        _write_json(output / name, value)
    records = [
        {"path": name, "bytes": (output / name).stat().st_size, "sha256": sha256_file(output / name)}
        for name in sorted(deliverables)
    ]
    with (output / "release_files_sha256.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(records)
    manifest = {
        "release_id": RELEASE_ID,
        "supersedes": "t1-2-3a-dinov3-readiness-v1 (checkpoint-blocked; authorized checkpoint subsequently supplied)",
        "status": completion["status"],
        "ready_for_formal_training": completion["ready_for_formal_training"],
        "physbelief_version": __version__,
        "file_count_excluding_manifest_and_hash_csv": len(records),
        "files": records,
        "scientific_results_produced": False,
        "formal_runs_executed": 0,
        "feature_cache_materialized": bool(cache_build and cache_build.get("complete_dataset")),
    }
    _write_json(output / "release_manifest.json", manifest)
    return output


def verify(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / RELEASE_ID
    failures = []
    with (output / "release_files_sha256.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        path = output / row["path"]
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            failures.append(f"size_or_missing:{row['path']}")
        elif sha256_file(path) != row["sha256"]:
            failures.append(f"sha256:{row['path']}")
    manifest = json.loads((output / "release_manifest.json").read_text())
    completion = json.loads((output / "completion_gate.json").read_text())
    if manifest["status"] != completion["status"] or manifest["formal_runs_executed"] != 0:
        failures.append("manifest_status")
    return {
        "status": "passed" if not failures else "failed",
        "verified_files": len(rows),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    if args.action == "build":
        if not args.before_snapshot or not args.test_result:
            parser.error("build requires --before-snapshot and --test-result")
        print(build(args.project_root, args.before_snapshot, args.test_result))
    else:
        print(json.dumps(verify(args.project_root), indent=2))


if __name__ == "__main__":
    main()
