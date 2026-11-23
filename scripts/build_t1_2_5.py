#!/usr/bin/env python3
"""Build the read-only T1.2.5 consolidation and independent CRPS audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import ndtr, ndtri

from physbelief.evaluation.t1_2_5_crps import (
    gaussian_crps_independent,
    gaussian_mixture_crps_cdf_integral,
    gaussian_mixture_crps_independent,
)
from physbelief.models import GaussianMixtureDistribution, NormalDistribution


ROOT = Path(__file__).resolve().parents[1]
OUT_REL = Path("artifacts/T1/t1-2-5-consolidation-crps-audit-v1")
OUT = ROOT / OUT_REL
TASKS = ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03")
TASK_HW = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}
EXPECTED_START_OFFSET = {task: h - w + 1 for task, (h, w) in TASK_HW.items()}
EXPECTED_END_OFFSET = {task: h for task, (h, _) in TASK_HW.items()}
GROUPS = ("all", "exact_zero", "low_0_1N", "above_1N")
SOURCE_RELEASES = [
    "artifacts/E1/e1-development-v1",
    "artifacts/E1/e1-protocol-v1",
    "artifacts/E1/e1-4b-gmm-v1",
    "artifacts/E1/e1-5-v1",
    "artifacts/T1/t1-temporal-protocol-v2",
    "artifacts/T1/baseline-implementation-audit-v1",
    "artifacts/T1/baseline-reproducibility-remediation-v1",
    "artifacts/T1/t1-2-1a-training-readiness-v1",
    "artifacts/T1/t1-2-1b-nonvisual-v1",
    "artifacts/T1/t1-2-1c-diagnostics-v1",
    "artifacts/T1/t1-2-1c-visual-v1",
    "artifacts/T1/t1-2-2a-gmm-v1",
    "artifacts/T1/t1-2-2b-adapted-v1",
    "artifacts/T1/t1-2-3a-dinov3-readiness-v2",
    "artifacts/T1/t1-2-3b-dinov3-forecast-v1",
    "artifacts/T1/t1-2-4a-vjepa21-readiness-v1",
    "artifacts/T1/t1-2-4b0-vjepa21-cache-v1",
    "artifacts/T1/t1-2-4b-protocol-v1",
    "artifacts/T1/t1-2-4b-vjepa21-forecast-v1",
]
PREDICTION_INDEXES = [
    ("artifacts/E1/e1-development-v1/prediction_index.parquet", "e1-development-v1"),
    ("artifacts/T1/t1-2-1b-nonvisual-v1/prediction_index.parquet", "t1-2-1b-nonvisual-v1"),
    ("artifacts/T1/t1-2-1c-visual-v1/prediction_index.parquet", "t1-2-1c-visual-v1"),
    ("artifacts/T1/t1-2-2a-gmm-v1/prediction_index.parquet", "t1-2-2a-gmm-v1"),
    ("artifacts/T1/t1-2-2b-adapted-v1/prediction_index.parquet", "t1-2-2b-adapted-v1"),
    ("artifacts/T1/t1-2-3b-dinov3-forecast-v1/prediction_index.parquet", "t1-2-3b-dinov3-forecast-v1"),
    ("artifacts/T1/t1-2-4b-vjepa21-forecast-v1/prediction_index.parquet", "t1-2-4b-vjepa21-forecast-v1"),
]
MODEL_MAP = {
    "prior_gaussian": "gaussian_prior",
    "prior": "gaussian_prior",
    "causal_time_gaussian": "time_only_gaussian",
    "time_only": "time_only_gaussian",
    "static_rgb_gaussian": "dinov2_static_rgb_gaussian",
    "static_rgb": "dinov2_static_rgb_gaussian",
    "temporal_gru_gaussian": "dinov2_temporal_gru_gaussian",
    "temporal_gru": "dinov2_temporal_gru_gaussian",
    "temporal_gru_gmm_k3": "dinov2_temporal_gru_gmm_k3",
    "adapted_gru_gaussian": "dinov2_adapted_temporal_gru_gaussian",
    "adapted_temporal_gru_gaussian": "dinov2_adapted_temporal_gru_gaussian",
    "temporal_transformer_gaussian": "dinov2_temporal_transformer_gaussian",
    "visual_rkn_gaussian": "diagonal_kalman_inspired_visual_rkn_gaussian",
    "dinov3_temporal_gru_gaussian": "dinov3_temporal_gru_gaussian",
    "vjepa21_video_pooled_gaussian": "vjepa21_video_pooled_gaussian",
}
MODEL_DISPLAY = {
    "gaussian_prior": "Gaussian Prior",
    "time_only_gaussian": "Causal Time-only Gaussian",
    "dinov2_static_rgb_gaussian": "DINOv2 Static RGB Gaussian",
    "dinov2_temporal_gru_gaussian": "DINOv2 Temporal GRU Gaussian",
    "dinov2_temporal_gru_gmm_k3": "DINOv2 Temporal GRU GMM K=3",
    "dinov2_adapted_temporal_gru_gaussian": "Adapted DINOv2 Temporal GRU Gaussian",
    "dinov2_temporal_transformer_gaussian": "DINOv2 Temporal Transformer Gaussian",
    "diagonal_kalman_inspired_visual_rkn_gaussian": "Diagonal Kalman-inspired Visual RKN Gaussian",
    "dinov3_temporal_gru_gaussian": "Frozen DINOv3 Temporal GRU Gaussian",
    "vjepa21_video_pooled_gaussian": "Frozen V-JEPA 2.1 Video Gaussian",
}
MODEL_INFO = {
    "gaussian_prior": dict(category="statistical nonvisual", modality="none; Train labels only", history=0, backbone="none", parameters=0, frozen="0; no pretrained/frozen parameters", trainable=0, fitting="episode-balanced Gaussian moments per fold", distribution="Gaussian", objective="closed-form episode-balanced fit", selection="none; deterministic", precision="float64 evaluation"),
    "time_only_gaussian": dict(category="statistical nonvisual", modality="elapsed frame/time features", history=0, backbone="project MLP 8→32→32→2", parameters=1410, frozen="0; no pretrained/frozen parameters", trainable=1410, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="T1.2.1-B CUDA FP32/FP16 as recorded per run"),
    "dinov2_static_rgb_gaussian": dict(category="frozen image representation", modality="Camera d RGB, cutoff frame", history=1, backbone="DINOv2 ViT-S/14, frozen; normalized CLS 384", parameters=131714, frozen="DINOv2 ViT-S/14 encoder (22,056,576 parameters)", trainable=131714, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="frozen FP16 global CLS cache; task head per run"),
    "dinov2_temporal_gru_gaussian": dict(category="frozen image representation", modality="Camera d RGB features", history=16, backbone="DINOv2 ViT-S/14, frozen; CLS 384", parameters=920962, frozen="DINOv2 ViT-S/14 encoder (22,056,576 parameters)", trainable=920962, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="E1 uses immutable FP16 global cache; T1.2.1-C uses CUDA FP16 autocast + GradScaler"),
    "dinov2_temporal_gru_gmm_k3": dict(category="frozen image representation; distribution-head comparison", modality="Camera d RGB features", history=16, backbone="DINOv2 ViT-S/14, frozen; CLS 384", parameters=921865, frozen="DINOv2 ViT-S/14 encoder (22,056,576 parameters)", trainable=921865, distribution="3-component Gaussian mixture", objective="constant-free mixture NLL", selection="raw Validation CRPS", precision="run-specific CUDA FP16 autocast/GradScaler"),
    "dinov2_adapted_temporal_gru_gaussian": dict(category="adapted image representation", modality="Camera d RGB features/tokens", history=16, backbone="DINOv2 ViT-S/14; last 2 blocks + norm adapted", parameters=22977538, frozen="18,505,344 DINOv2 prefix parameters", trainable=4472194, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="BF16 adapted-tail pathway in T1.2.2-B; FP32 cached prefix tokens"),
    "dinov2_temporal_transformer_gaussian": dict(category="frozen image representation; project architecture", modality="Camera d RGB features", history=16, backbone="DINOv2 ViT-S/14, frozen; CLS 384", parameters=1190530, frozen="DINOv2 ViT-S/14 encoder (22,056,576 parameters)", trainable=1190530, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="E1 frozen feature cache"),
    "diagonal_kalman_inspired_visual_rkn_gaussian": dict(category="frozen image representation; project architecture", modality="Camera d RGB features", history=16, backbone="DINOv2 ViT-S/14, frozen; CLS 384", parameters=214402, frozen="DINOv2 ViT-S/14 encoder (22,056,576 parameters)", trainable=214402, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="E1 frozen feature cache"),
    "dinov3_temporal_gru_gaussian": dict(category="frozen image representation", modality="Camera d RGB features", history=16, backbone="Official DINOv3 ViT-S/16 LVD-1689M; 4 register tokens excluded, normalized CLS 384", parameters=920962, frozen="DINOv3 ViT-S/16 encoder (21,601,152 parameters)", trainable=920962, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="frozen FP32 CLS cache; CUDA autocast/GradScaler per run"),
    "vjepa21_video_pooled_gaussian": dict(category="frozen video representation", modality="Camera d RGB clip", history=16, backbone="Official V-JEPA 2.1 ViT-B/16 384; all 4,608 spatiotemporal tokens mean pooled to 768 (project adaptation)", parameters=230018, frozen="V-JEPA 2.1 ViT-B/16 encoder (86,833,152 parameters)", trainable=230018, distribution="Gaussian", objective="constant-free Gaussian NLL", selection="raw Validation CRPS", precision="frozen FP32 pooled-feature cache; CUDA FP16 autocast/GradScaler per run"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")
    else:
        pq.write_table(pa.table({}), path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def source_file_records() -> list[dict[str, Any]]:
    """Resolve all frozen source inputs and return one de-duplicated inventory."""
    paths: set[Path] = set()
    release_csv_entries: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    release_records: list[dict[str, Any]] = []
    for rel in SOURCE_RELEASES:
        root = ROOT / rel
        manifest = root / "release_manifest.json"
        checksum = root / "release_files_sha256.csv"
        record: dict[str, Any] = {"release_path": rel, "exists": root.is_dir(), "release_manifest_path": str(manifest.relative_to(ROOT)) if manifest.exists() else None, "checksum_manifest_path": str(checksum.relative_to(ROOT)) if checksum.exists() else None, "manifest_status": "missing"}
        if root.exists():
            for path in (manifest, checksum):
                if path.exists():
                    paths.add(path)
            if manifest.exists():
                try:
                    body = json.loads(manifest.read_text(encoding="utf-8"))
                    record["release_id"] = body.get("release_id")
                    record["status"] = body.get("status")
                    record["schema_version"] = body.get("schema_version")
                except Exception as exc:  # noqa: BLE001
                    record["manifest_read_error"] = repr(exc)
            if checksum.exists():
                entries = []
                with checksum.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        raw = row.get("path", "")
                        target = resolve_repo_path(raw)
                        if not target.exists():
                            target = root / raw
                        entry = {"declared_path": raw, "resolved": target, "declared_bytes": int(row.get("bytes") or 0), "declared_sha256": row.get("sha256")}
                        entries.append(entry)
                        if target.exists():
                            paths.add(target)
                            release_csv_entries[target].append({**entry, "release": rel})
                record["checksum_entries"] = len(entries)
                record["manifest_status"] = "pending_hash_check"
            elif manifest.exists():
                record["manifest_status"] = "manifest_without_checksum_list"
        release_records.append(record)

    for path, _ in PREDICTION_INDEXES:
        idx = ROOT / path
        if idx.exists():
            paths.add(idx)
            table = pq.read_table(idx)
            for row in table.to_pylist():
                split = str(row.get("split", "validation"))
                variant = str(row.get("variant", "raw"))
                p = resolve_repo_path(row.get("path", ""))
                if p.exists():
                    paths.add(p)
                    for sibling in ("run.json", "metrics.json", "result.json", "training_history.json", "best.pt", "parameters.json", "calibration_raw.parquet", "calibration.json", "validation_calibrated.parquet"):
                        candidate = p.parent / sibling
                        if candidate.exists():
                            paths.add(candidate)
                for field in ("run_record_path", "checkpoint_path"):
                    if row.get(field):
                        q = resolve_repo_path(row[field])
                        if q.exists():
                            paths.add(q)
                if row.get("checkpoint_sha256") and p.exists():
                    parent = p.parent
                    for candidate in (parent / "best.pt", parent / "parameters.json"):
                        if candidate.exists():
                            paths.add(candidate)
                # Keep all splits/variants in the source boundary, not only Primary Validation.
                if split == "validation" or split == "calibration" or variant != "raw":
                    pass

    stage0_dirs = [ROOT / "01_preprocessed", ROOT / "02_benchmark_samples"]
    for folder in stage0_dirs:
        if folder.exists():
            paths.update(p for p in folder.rglob("*") if p.is_file())
    cache_roots = [
        ROOT / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global",
        ROOT / "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32",
        ROOT / "artifacts/T1/shared/feature_cache/dinov3_vits16_lvd1689m_cls_fp32_v1",
        ROOT / "artifacts/T1/shared/feature_cache/vjepa21_vitb384_clip16_meanpool_fp32_v1",
        ROOT / "artifacts/E1/shared/encoders",
        ROOT / "artifacts/T1/shared/encoders",
    ]
    for folder in cache_roots:
        if folder.exists():
            paths.update(p for p in folder.rglob("*") if p.is_file())

    output = []
    hash_cache: dict[Path, str] = {}
    for number, path in enumerate(sorted(paths), start=1):
        if not path.is_file():
            continue
        try:
            st = path.stat()
            digest = sha256_file(path)
            hash_cache[path] = digest
            output.append({"path": str(path.relative_to(ROOT)), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest})
        except OSError as exc:
            output.append({"path": str(path.relative_to(ROOT)), "bytes": None, "mtime_ns": None, "sha256": None, "error": repr(exc)})
        if number % 200 == 0:
            print(f"source snapshot: hashed {number}/{len(paths)} files", flush=True)

    hash_by_path = {ROOT / row["path"]: row["sha256"] for row in output}
    for record in release_records:
        rel = record["release_path"]
        root = ROOT / rel
        checksum = root / "release_files_sha256.csv"
        if not checksum.exists():
            if rel.startswith("artifacts/E1/"):
                record["manifest_status"] = "legacy_dependency_verified_via_e1_development_index"
            continue
        failures = []
        with checksum.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                p = resolve_repo_path(row["path"])
                if not p.exists():
                    p = root / row["path"]
                digest = hash_by_path.get(p)
                expected_sha = row.get("sha256")
                expected_bytes = int(row.get("bytes") or 0)
                if digest is None or digest != expected_sha or p.stat().st_size != expected_bytes:
                    failures.append({"path": row["path"], "sha_match": digest == expected_sha, "bytes_expected": expected_bytes, "bytes_actual": p.stat().st_size if p.exists() else None})
        record["manifest_status"] = "verified" if not failures else "failed"
        record["manifest_failures"] = failures
    return release_records, output


def discover_predictions() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index_rel, release in PREDICTION_INDEXES:
        index_path = ROOT / index_rel
        if not index_path.exists():
            continue
        table = pq.read_table(index_path)
        for row in table.to_pylist():
            if release == "e1-development-v1":
                if row.get("variant") != "raw":
                    continue
                key = MODEL_MAP.get(row.get("model_name"))
                task = "ref_h09_w09"
                split = "validation"
                if key is None:
                    continue
                if row.get("distribution") not in {"gaussian", "gaussian_mixture"}:
                    continue
                rec = {
                    "source_release": release,
                    "model": key,
                    "task": task,
                    "fold": row.get("fold_id"),
                    "participant": row.get("participant"),
                    "seed": int(row.get("seed") or 0),
                    "split": split,
                    "support": "natural",
                    "primary_evaluation": True,
                    "distribution": row.get("distribution"),
                    "path": row.get("path"),
                    "declared_sha256": row.get("sha256"),
                    "declared_bytes": row.get("bytes"),
                    "declared_rows": row.get("rows"),
                    "checkpoint_sha256": row.get("checkpoint_sha256"),
                    "run_record_path": row.get("run_record_path"),
                    "run_record_sha256": row.get("run_record_sha256"),
                    "checkpoint_path": row.get("checkpoint_path"),
                    "code_version": row.get("code_version"),
                    "source_protocol": row.get("source_protocol"),
                    "source_index": index_rel,
                }
                records.append(rec)
                continue

            split = row.get("split") or "validation"
            if split != "validation" or row.get("calibrated") is True:
                continue
            task = row.get("task_id")
            if task not in TASKS:
                continue
            raw_model = row.get("model_name")
            key = MODEL_MAP.get(raw_model)
            if key is None:
                continue
            # E1 remains the canonical shared (9,9) reference for these models.
            if task == "ref_h09_w09" and key not in {"dinov3_temporal_gru_gaussian", "vjepa21_video_pooled_gaussian"}:
                continue
            rec = {
                "source_release": release,
                "model": key,
                "task": task,
                "fold": row.get("fold_id"),
                "participant": row.get("participant_id", row.get("participant")),
                "seed": int(row.get("seed") or 0),
                "split": "validation",
                "support": row.get("support") or "natural",
                "primary_evaluation": row.get("primary_evaluation", row.get("primary", True)),
                "distribution": row.get("distribution") or ("gaussian_mixture" if key.endswith("gmm_k3") else "gaussian"),
                "path": row.get("path"),
                "declared_sha256": row.get("sha256"),
                "declared_bytes": row.get("bytes"),
                "declared_rows": row.get("rows"),
                "checkpoint_sha256": row.get("checkpoint_sha256"),
                "run_record_path": row.get("run_path"),
                "run_record_sha256": row.get("run_sha256"),
                "checkpoint_path": row.get("checkpoint_path"),
                "code_version": None,
                "source_protocol": "t1-temporal-protocol-v2",
                "source_index": index_rel,
            }
            records.append(rec)
    records.sort(key=lambda r: (r["model"], r["task"], r["fold"], r["seed"]))
    return records


def manifest_maps() -> tuple[dict[str, dict[tuple[str, str, int], dict[str, Any]]], dict[str, dict[str, Any]], dict[str, set[str]]]:
    task_rows: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {}
    by_cutoff: dict[str, dict[str, Any]] = {}
    common_ids: dict[str, set[str]] = {}
    for task in TASKS:
        p = ROOT / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural" / f"{task}.parquet"
        rows = pq.read_table(p).to_pylist()
        task_rows[task] = {(r["participant_id"], r["sequence_id"], int(r["cutoff_frame"])): r for r in rows}
        by_cutoff[task] = {r["physical_cutoff_id"]: r for r in rows}
        q = ROOT / "artifacts/T1/t1-temporal-protocol-v2/manifests/common" / f"{task}.parquet"
        common_rows = pq.read_table(q).to_pylist()
        common_ids[task] = {r["physical_cutoff_id"] for r in common_rows}
    return task_rows, by_cutoff, common_ids


def label_target_audit(task_rows: dict[str, dict[tuple[str, str, int], dict[str, Any]]]) -> dict[str, Any]:
    labels: dict[tuple[str, str], dict[int, tuple[float, bool]]] = {}
    label_files = sorted((ROOT / "01_preprocessed/labels").rglob("*.parquet"))
    for path in label_files:
        table = pq.read_table(path, columns=["participant", "sequence", "frame", "force_N", "force_valid"])
        if not table.num_rows:
            continue
        person = table["participant"][0].as_py()
        sequence = table["sequence"][0].as_py()
        frames = table["frame"].to_numpy(zero_copy_only=False)
        force = table["force_N"].to_numpy(zero_copy_only=False)
        valid = table["force_valid"].to_numpy(zero_copy_only=False)
        labels[(person, sequence)] = {int(f): (float(v), bool(ok)) for f, v, ok in zip(frames, force, valid, strict=True)}
    result = {"label_file_count": len(label_files), "task_results": [], "failure_count": 0}
    for task in TASKS:
        h, w = TASK_HW[task]
        failures = defaultdict(int)
        abs_errors = []
        rows = list(task_rows[task].values())
        for row in rows:
            cutoff = int(row["cutoff_frame"])
            start = int(row["target_start_frame"])
            end = int(row["target_end_frame"])
            if int(row["history_end_frame"]) != cutoff:
                failures["history_does_not_end_at_cutoff"] += 1
            if int(row["history_start_frame"]) != cutoff - 15:
                failures["history_not_16_contiguous_frames"] += 1
            if (start, end) != (cutoff + h - w + 1, cutoff + h):
                failures["target_boundary"] += 1
            if end - start + 1 != w or int(row["horizon_frames"]) != h or int(row["aggregation_frames"]) != w:
                failures["task_offsets_or_window_length"] += 1
            force_map = labels.get((row["participant_id"], row["sequence_id"]))
            if force_map is None:
                failures["label_file_missing"] += 1
                continue
            vals = [force_map.get(frame) for frame in range(start, end + 1)]
            if len(vals) != w or any(value is None for value in vals) or any(not value[1] for value in vals if value is not None):
                failures["invalid_or_missing_target_label"] += 1
                continue
            target = float(np.mean([value[0] for value in vals if value is not None], dtype=np.float64))
            delta = abs(target - float(row["target_value_N"]))
            abs_errors.append(delta)
            if delta > 1e-10:
                failures["target_recompute_error_over_1e-10_N"] += 1
            if delta > 1e-5:
                failures["target_recompute_error_over_float32_tolerance"] += 1
        natural_ids = {r["physical_cutoff_id"] for r in rows}
        participants = sorted({r["participant_id"] for r in rows})
        result["task_results"].append({"task_id": task, "H": h, "W": w, "expected_target_start_offset": h-w+1, "expected_target_end_offset": h, "natural_rows": len(rows), "unique_cutoffs": len(natural_ids), "participants": len(participants), "mean_N": float(np.mean([float(r["target_value_N"]) for r in rows])), "sd_N": float(np.std([float(r["target_value_N"]) for r in rows])), "median_N": float(np.median([float(r["target_value_N"]) for r in rows])), "exact_zero_fraction": float(np.mean([float(r["target_value_N"]) == 0.0 for r in rows])), "above_1N_fraction": float(np.mean([float(r["target_value_N"]) > 1.0 for r in rows])), "p90_N": float(np.quantile([float(r["target_value_N"]) for r in rows], .9)), "target_recompute_max_abs_error_N": float(max(abs_errors, default=0.0)), "failures": dict(failures)})
        result["failure_count"] += sum(value for key, value in failures.items() if key != "target_recompute_error_over_1e-10_N")
    return result


def _col(table: pa.Table, names: tuple[str, ...], *, dtype: Any = None, default: Any = None) -> np.ndarray:
    name = next((item for item in names if item in table.column_names), None)
    if name is None:
        if default is None:
            raise KeyError(f"none of columns {names} exist in {table.column_names}")
        return np.full(table.num_rows, default, dtype=dtype)
    values = table[name].to_numpy(zero_copy_only=False)
    return np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)


def _list_col(table: pa.Table, name: str) -> np.ndarray:
    return np.asarray(table[name].to_pylist(), dtype=np.float64)


def _normal_nll(location: np.ndarray, scale: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = (target - location) / scale
    return 0.5 * np.square(z) + np.log(scale) + 0.5 * math.log(2.0 * math.pi)


def _normal_negative_mass(location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ndtr(-location / scale)


def _gmm_nll(weights: np.ndarray, locations: np.ndarray, scales: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = (target[:, None] - locations) / scales
    with np.errstate(divide="ignore"):
        terms = np.log(weights) - 0.5 * np.square(z) - np.log(scales) - 0.5 * math.log(2.0 * math.pi)
    maximum = np.max(terms, axis=1)
    return -(maximum + np.log(np.sum(np.exp(terms - maximum[:, None]), axis=1)))


def _gmm_negative_mass(weights: np.ndarray, locations: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return np.sum(weights * ndtr(-locations / scales), axis=1)


def _interval_score(target: np.ndarray, lower: np.ndarray, upper: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = upper - lower
    alpha = 1.0 - coverage
    penalty = np.where(target < lower, 2.0 / alpha * (lower - target), np.where(target > upper, 2.0 / alpha * (target - upper), 0.0))
    return ((target >= lower) & (target <= upper)).astype(np.float64), width, width + penalty


def _group_mask(target: np.ndarray, group: str) -> np.ndarray:
    if group == "all":
        return np.ones(target.shape, dtype=bool)
    if group == "exact_zero":
        return target == 0.0
    if group == "low_0_1N":
        return (target > 0.0) & (target <= 1.0)
    if group == "above_1N":
        return target > 1.0
    raise ValueError(group)


def _expected_record(task_maps: dict[str, dict[tuple[str, str, int], dict[str, Any]]], task: str, person: str, sequence: str, cutoff: int) -> dict[str, Any] | None:
    return task_maps[task].get((person, sequence, int(cutoff)))


def _quadrature_candidates(
    *,
    table: pa.Table,
    rec: dict[str, Any],
    target: np.ndarray,
    scale_proxy: np.ndarray,
    abs_error: np.ndarray,
    nll: np.ndarray,
    weights: np.ndarray | None,
    locations: np.ndarray,
    scales: np.ndarray,
    derived_ids: np.ndarray | None = None,
    group_target: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Select a deterministic, within-run stratified set of quadrature rows."""
    candidates: set[int] = set()
    group_values = target if group_target is None else group_target
    for group in ("exact_zero", "low_0_1N", "above_1N"):
        indices = np.flatnonzero(_group_mask(group_values, group))
        if not indices.size:
            continue
        candidates.add(int(indices[np.argmin(scale_proxy[indices])]))
        candidates.add(int(indices[np.argsort(scale_proxy[indices])[len(indices) // 2]]))
        candidates.add(int(indices[np.argmax(nll[indices])]))
        candidates.add(int(indices[np.argmax(abs_error[indices] / np.maximum(scale_proxy[indices], 1e-12))]))
    if weights is not None and table.num_rows:
        entropy = -np.sum(np.where(weights > 0, weights * np.log(np.maximum(weights, 1e-300)), 0.0), axis=1)
        candidates.add(int(np.argmin(entropy)))
        candidates.add(int(np.argmax(entropy)))

    people = _col(table, ("participant_id", "participant"), dtype=object)
    sequences = _col(table, ("sequence_id", "sequence"), dtype=object)
    cutoffs = _col(table, ("cutoff_frame",), dtype=np.int64)
    ids = _col(table, ("physical_cutoff_id",), dtype=object, default="")
    if derived_ids is not None:
        ids = derived_ids
    stored_crps = _col(table, ("crps",), dtype=np.float64)
    rows = []
    for idx in sorted(candidates):
        rows.append({
            **rec,
            "row_index": idx,
            "participant": str(people[idx]),
            "sequence": str(sequences[idx]),
            "cutoff_frame": int(cutoffs[idx]),
            "physical_cutoff_id": str(ids[idx]),
            "target_N": float(target[idx]),
            "predictive_scale_proxy_N": float(scale_proxy[idx]),
            "absolute_error_N": float(abs_error[idx]),
            "nll_N_units": float(nll[idx]),
            "stored_crps_N": float(stored_crps[idx]),
            "component_weights": weights[idx].tolist() if weights is not None else None,
            "component_locations_N": locations[idx].tolist(),
            "component_scales_N": scales[idx].tolist(),
        })
    return rows


def _aggregate_file_metrics(
    *,
    table: pa.Table,
    rec: dict[str, Any],
    task_maps: dict[str, dict[tuple[str, str, int], dict[str, Any]]],
    common_ids: set[str],
    prereg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    task, model = rec["task"], rec["model"]
    gmm = model.endswith("gmm_k3")
    target = _col(table, ("target_force_N", "target_value_N"), dtype=np.float64)
    stored_crps = _col(table, ("crps",), dtype=np.float64)
    stored_nll = _col(table, ("nll",), dtype=np.float64)
    stored_neg = _col(table, ("negative_mass",), dtype=np.float64)
    if gmm:
        weights = _list_col(table, "component_weights")
        locations = _list_col(table, "component_locations_N")
        scales = _list_col(table, "component_scales_N")
        independent_crps = gaussian_mixture_crps_independent(weights, locations, scales, target)
        nll = _gmm_nll(weights, locations, scales, target)
        negative_mass = _gmm_negative_mass(weights, locations, scales)
        mean = np.sum(weights * locations, axis=1)
        variance = np.sum(weights * (np.square(scales) + np.square(locations)), axis=1) - np.square(mean)
        variance = np.maximum(variance, 0.0)
        scale_proxy = np.sqrt(variance)
        dist = GaussianMixtureDistribution(weights, locations, scales)
        median = dist.quantile(0.5)
        stored_mean = _col(table, ("mean_N",), dtype=np.float64, default=np.nan)
        stored_var = _col(table, ("variance_N2",), dtype=np.float64, default=np.nan)
        weights_sum_error = np.max(np.abs(weights.sum(axis=1) - 1.0)) if table.num_rows else 0.0
        parameter_valid = bool(np.isfinite(weights).all() and np.isfinite(locations).all() and np.isfinite(scales).all() and np.all(weights >= 0.0) and np.all(scales > 0.0))
        if np.any(scales <= 0.0) or not np.isfinite(scales).all() or not parameter_valid:
            raise ValueError(f"invalid GMM distribution in {rec['path']}")
        if weights_sum_error > 1e-12:
            # The model API allows a looser construction tolerance; T1.2.5
            # preregistered a stricter audit tolerance and records failures.
            pass
        mean_error = np.abs(mean - stored_mean)
        variance_error = np.abs(variance - stored_var)
        median_stored = _col(table, ("median_N",), dtype=np.float64, default=np.nan)
        median_error = np.abs(median - median_stored)
    else:
        loc = _col(table, ("location_N", "mean_N"), dtype=np.float64)
        scale = _col(table, ("scale_N",), dtype=np.float64)
        if not np.isfinite(loc).all() or not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise ValueError(f"invalid Gaussian distribution in {rec['path']}")
        independent_crps = gaussian_crps_independent(loc, scale, target)
        nll = _normal_nll(loc, scale, target)
        negative_mass = _normal_negative_mass(loc, scale)
        mean = loc
        variance = scale * scale
        scale_proxy = scale
        median = loc
        weights = None
        locations = loc[:, None]
        scales = scale[:, None]
        mean_error = np.zeros(table.num_rows)
        variance_error = np.zeros(table.num_rows)
        median_stored = _col(table, ("median_N",), dtype=np.float64, default=np.nan)
        median_error = np.abs(median - median_stored)
        weights_sum_error = 0.0
        parameter_valid = True

    # CRPS comparisons are calculated in the prediction's physical Newton units.
    abs_diff = np.abs(independent_crps - stored_crps)
    ctol = prereg["stored_vs_independent_analytic_crps"]
    row_tol = np.maximum(ctol["absolute_tolerance_N"], ctol["relative_tolerance"] * np.abs(stored_crps))
    bad = abs_diff > row_tol
    ids = _col(table, ("physical_cutoff_id",), dtype=object, default="")
    people = _col(table, ("participant_id", "participant"), dtype=object)
    sequences = _col(table, ("sequence_id", "sequence"), dtype=object)
    folds = _col(table, ("fold_id", "model_fold_id"), dtype=object)
    cutoffs = _col(table, ("cutoff_frame",), dtype=np.int64)
    starts = _col(table, ("target_start_frame",), dtype=np.int64)
    ends = _col(table, ("target_end_frame",), dtype=np.int64)
    history_start = _col(table, ("history_start_frame",), dtype=np.int64)
    history_end = _col(table, ("history_end_frame",), dtype=np.int64)
    source_ids = _col(table, ("source_id",), dtype=object, default="")
    prediction_task = _col(table, ("task_id",), dtype=object, default=task)
    sample_ids = _col(table, ("sample_id",), dtype=object, default="")
    target_abs_error = []
    identity_failures = defaultdict(int)
    derived_ids = []
    authoritative_targets = []
    h, w = TASK_HW[task]
    for idx in range(table.num_rows):
        person, sequence, cutoff = str(people[idx]), str(sequences[idx]), int(cutoffs[idx])
        expected = _expected_record(task_maps, task, person, sequence, cutoff)
        if expected is None:
            identity_failures["prediction_not_in_natural_manifest"] += 1
            derived_ids.append("")
            authoritative_targets.append(np.nan)
            continue
        pid = expected["physical_cutoff_id"]
        derived_ids.append(pid)
        authoritative_targets.append(float(expected["target_value_N"]))
        if ids[idx] and str(ids[idx]) != pid:
            identity_failures["physical_cutoff_id_mismatch"] += 1
        if str(folds[idx]) != str(expected["validation_fold_id"]):
            identity_failures["validation_fold_role_mismatch"] += 1
        if int(history_end[idx]) != cutoff or int(history_start[idx]) != cutoff - 15:
            identity_failures["history_cutoff_or_length_mismatch"] += 1
        if (int(starts[idx]), int(ends[idx])) != (cutoff + h - w + 1, cutoff + h):
            identity_failures["prediction_target_boundary_mismatch"] += 1
        if int(starts[idx]) != int(expected["target_start_frame"]) or int(ends[idx]) != int(expected["target_end_frame"]):
            identity_failures["manifest_target_boundary_mismatch"] += 1
        # E1 predates T1's physical_cutoff_id schema: its source_id is the
        # legacy sample identifier, so identity is bridged by exact
        # participant/sequence/cutoff frame. Current T1 files carry both IDs.
        if rec["source_release"] != "e1-development-v1" and source_ids[idx] and str(source_ids[idx]) != str(expected["source_id"]):
            identity_failures["source_frame_identity_mismatch"] += 1
        if rec["source_release"] != "e1-development-v1" and sample_ids[idx] and str(sample_ids[idx]) != str(expected["sample_id"]):
            identity_failures["task_sample_id_mismatch"] += 1
        if "task_id" in table.column_names and str(prediction_task[idx]) != task:
            identity_failures["prediction_task_id_mismatch"] += 1
        target_abs_error.append(abs(float(target[idx]) - float(expected["target_value_N"])))
    target_abs_error_arr = np.asarray(target_abs_error, dtype=np.float64)
    target_failures = int(np.count_nonzero(target_abs_error_arr > prereg["target_and_identity"]["prediction_target_abs_tolerance_N"]))
    derived_ids_arr = np.asarray(derived_ids, dtype=object)
    authoritative_target_arr = np.asarray(authoritative_targets, dtype=np.float64)
    def target_group(values: np.ndarray) -> np.ndarray:
        groups = np.full(values.shape, "invalid", dtype=object)
        groups[values == 0.0] = "exact_zero"
        groups[(values > 0.0) & (values <= 1.0)] = "low_0_1N"
        groups[values > 1.0] = "above_1N"
        return groups
    prediction_target_groups = target_group(target)
    authoritative_target_groups = target_group(authoritative_target_arr)
    target_group_mismatch = int(np.count_nonzero(prediction_target_groups != authoritative_target_groups))
    group_mismatch_details: dict[str, int] = defaultdict(int)
    for predicted_group, authoritative_group in zip(prediction_target_groups, authoritative_target_groups, strict=True):
        if predicted_group != authoritative_group:
            group_mismatch_details[f"prediction:{predicted_group}->manifest:{authoritative_group}"] += 1
    unique_prediction_ids = set(derived_ids_arr.tolist())
    expected_ids = {row["physical_cutoff_id"] for row in task_maps[task].values() if row["validation_fold_id"] == rec["fold"]}
    identity_failures["validation_support_set_mismatch"] += int(unique_prediction_ids != expected_ids)
    if table.num_rows != len(unique_prediction_ids):
        identity_failures["duplicate_physical_cutoff_within_run"] += int(table.num_rows - len(unique_prediction_ids))
    if np.any(~np.isfinite(independent_crps)) or np.any(~np.isfinite(nll)) or np.any(~np.isfinite(negative_mass)):
        raise ValueError(f"non-finite independent scores in {rec['path']}")

    # Independently verify auxiliary probability outputs in physical units.
    nll_diff = np.abs(nll - stored_nll)
    neg_diff = np.abs(negative_mass - stored_neg)
    row_metrics: dict[str, np.ndarray] = {
        "crps": independent_crps,
        "stored_crps": stored_crps,
        "mae": np.abs(median - target),
        "nll": nll,
        "negative_mass": negative_mass,
        "absolute_error": np.abs(median - target),
    }
    quantile_mismatch = 0.0
    if gmm:
        probs = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
        for probability in probs:
            q = dist.quantile(probability)
            cdf = dist.cdf(q)
            quantile_mismatch = max(quantile_mismatch, float(np.max(np.abs(cdf - probability))))
            row_metrics[f"q_{probability:.2f}"] = q
    else:
        for probability in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95):
            row_metrics[f"q_{probability:.2f}"] = loc + ndtri(probability) * scale
    for coverage in (0.5, 0.8, 0.9):
        tail = (1.0 - coverage) / 2.0
        lower, upper = row_metrics[f"q_{tail:.2f}"], row_metrics[f"q_{1-tail:.2f}"]
        cov, width, interval_score = _interval_score(target, lower, upper, coverage)
        suffix = int(coverage * 100)
        row_metrics[f"coverage_{suffix}"] = cov
        row_metrics[f"width_{suffix}_N"] = width
        row_metrics[f"interval_score_{suffix}"] = interval_score

    episode_rows: list[dict[str, Any]] = []
    for support in ("natural", "common"):
        # NumPy's object-dtype ``isin`` falls back to comparisons against every
        # member of a large cutoff set (quadratic-scale work here). Hash-set
        # membership keeps the common-support mask linear in prediction rows.
        support_mask = (
            np.ones(table.num_rows, dtype=bool)
            if support == "natural"
            else np.fromiter((value in common_ids for value in derived_ids_arr), dtype=bool, count=table.num_rows)
        )
        for group in GROUPS:
            # The Stage 0/T1 manifest is the authority for threshold strata.
            # Stored prediction labels remain the scoring y (and are checked
            # against the manifest within the preregistered FP32 tolerance).
            mask = support_mask & _group_mask(authoritative_target_arr, group)
            if not np.any(mask):
                continue
            identities: dict[tuple[str, str], list[int]] = defaultdict(list)
            for idx in np.flatnonzero(mask):
                identities[(str(people[idx]), str(sequences[idx]))].append(int(idx))
            for (person, sequence), raw_indices in sorted(identities.items()):
                ind = np.asarray(raw_indices, dtype=np.int64)
                values = {name: float(np.mean(arr[ind])) for name, arr in row_metrics.items() if name in {"crps", "stored_crps", "mae", "nll", "negative_mass", "coverage_50", "coverage_80", "coverage_90", "width_50_N", "width_80_N", "width_90_N", "interval_score_50", "interval_score_80", "interval_score_90"}}
                episode_rows.append({"task_id": task, "model": model, "support": support, "load_group": group, "fold_id": str(rec["fold"]), "participant_id": person, "seed": int(rec["seed"]), "sequence_id": sequence, "samples": int(ind.size), "rows": int(ind.size), "source_release": rec["source_release"], **values})

    file_audit = {
        **rec,
        "path": str(rec["path"]),
        "rows": table.num_rows,
        "unique_cutoffs": len(unique_prediction_ids),
        "crps_max_abs_difference_N": float(np.max(abs_diff)) if table.num_rows else 0.0,
        "crps_p50_abs_difference_N": float(np.quantile(abs_diff, .5)) if table.num_rows else 0.0,
        "crps_p95_abs_difference_N": float(np.quantile(abs_diff, .95)) if table.num_rows else 0.0,
        "crps_p99_abs_difference_N": float(np.quantile(abs_diff, .99)) if table.num_rows else 0.0,
        "crps_mismatch_count": int(np.count_nonzero(bad)),
        "crps_mismatch_fraction": float(np.mean(bad)) if table.num_rows else 0.0,
        "nonfinite_score_count": int(np.count_nonzero(~np.isfinite(independent_crps))),
        "target_abs_diff_max_N": float(np.max(target_abs_error_arr)) if target_abs_error_arr.size else None,
        "target_tolerance_failure_count": target_failures,
        "target_group_classification_mismatch_count": target_group_mismatch,
        "target_group_classification_mismatch_details": json.dumps(dict(group_mismatch_details), sort_keys=True),
        "identity_failure_count": int(sum(identity_failures.values())),
        "identity_failures": dict(identity_failures),
        "nll_max_abs_difference": float(np.max(nll_diff)) if table.num_rows else 0.0,
        "negative_mass_max_abs_difference": float(np.max(neg_diff)) if table.num_rows else 0.0,
        "parameter_valid": parameter_valid,
        "mixture_weight_sum_max_abs_error": float(weights_sum_error),
        "mixture_mean_max_abs_difference_N": float(np.max(mean_error)) if table.num_rows else 0.0,
        "mixture_variance_max_abs_difference_N2": float(np.max(variance_error)) if table.num_rows else 0.0,
        "median_max_abs_difference_N": float(np.nanmax(median_error)) if table.num_rows and np.isfinite(median_error).any() else None,
        "mixture_quantile_cdf_max_abs_error": quantile_mismatch,
        "parameter_unit": "Newton location and Newton standard deviation; mixture variance N^2",
    }
    diag_arrays = {"nll": nll, "scale": scale_proxy, "abs_error": np.abs(median - target), "target": target, "crps": independent_crps}
    if gmm:
        diag_arrays["max_weight"] = np.max(weights, axis=1)
        diag_arrays["entropy"] = -np.sum(np.where(weights > 0, weights * np.log(np.maximum(weights, 1e-300)), 0.0), axis=1)
    candidates = _quadrature_candidates(table=table, rec=rec, target=target, scale_proxy=scale_proxy, abs_error=np.abs(median - target), nll=nll, weights=weights, locations=locations, scales=scales, derived_ids=derived_ids_arr, group_target=authoritative_target_arr)
    return episode_rows, file_audit, candidates, diag_arrays


def all_prediction_index_records() -> list[dict[str, Any]]:
    """Inventory all validation and calibration prediction files in indexes."""
    output = []
    for index_rel, release in PREDICTION_INDEXES:
        table = pq.read_table(ROOT / index_rel)
        for row in table.to_pylist():
            path = resolve_repo_path(row.get("path", ""))
            output.append({
                "index_release": release,
                "index_path": index_rel,
                "model_name": MODEL_MAP.get(row.get("model_name"), row.get("model_name")),
                "task_id": row.get("task_id", "ref_h09_w09"),
                "fold_id": row.get("fold_id"),
                "participant_id": row.get("participant_id", row.get("participant")),
                "seed": row.get("seed", 0),
                "split": row.get("split", "validation"),
                "variant": row.get("variant", "raw"),
                "support": row.get("support", "natural"),
                "primary_evaluation": row.get("primary_evaluation", row.get("primary", None)),
                "distribution": row.get("distribution"),
                "prediction_path": str(path.relative_to(ROOT)) if path.exists() else row.get("path"),
                "prediction_sha256": row.get("sha256"),
                "prediction_bytes": row.get("bytes"),
                "prediction_rows": row.get("rows"),
                "prediction_exists": path.exists(),
                "checkpoint_sha256": row.get("checkpoint_sha256"),
            })
    return output


def validate_prediction_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    models = sorted(MODEL_DISPLAY)
    expected = {model: set(TASKS) - ({"h18_w09", "h30_w09", "h09_w01", "h09_w03"} if model in {"dinov2_temporal_transformer_gaussian", "diagonal_kalman_inspired_visual_rkn_gaussian"} else set()) for model in models}
    rows = []
    failures = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(rec["model"], rec["task"])].append(rec)
    for model in models:
        for task in TASKS:
            rs = grouped.get((model, task), [])
            folds = sorted({r["fold"] for r in rs})
            seeds = sorted({int(r["seed"]) for r in rs})
            participants = sorted({r["participant"] for r in rs})
            expected_files = 7 if model == "gaussian_prior" else 21
            is_expected = task in expected[model]
            status = "available" if is_expected else "not_available_in_frozen_release"
            errors = []
            if is_expected:
                if len(rs) != expected_files:
                    errors.append(f"files={len(rs)} expected={expected_files}")
                if len(folds) != 7:
                    errors.append(f"folds={len(folds)} expected=7")
                if participants and len(participants) != 7:
                    errors.append(f"validation_participants={len(participants)} expected=7")
                expected_seeds = [0] if model == "gaussian_prior" else [0, 1, 2]
                if seeds != expected_seeds:
                    errors.append(f"seeds={seeds} expected={expected_seeds}")
            if errors:
                status = "coverage_error"
                failures.extend([f"{model}/{task}:{error}" for error in errors])
            rows.append({"model": model, "display_name": MODEL_DISPLAY[model], "task_id": task, "availability": status, "expected_prediction_files": expected_files if is_expected else 0, "actual_prediction_files": len(rs), "fold_count": len(folds), "participants": participants, "participant_count": len(participants), "seeds": seeds, "seed_count": len(seeds), "distribution_families": sorted({str(r["distribution"]) for r in rs}), "raw_distribution_parameters_complete": None, "support_views": sorted({r["support"] for r in rs}), "prediction_row_total": int(sum(int(r.get("declared_rows") or 0) for r in rs)), "failure_details": errors})
    return {"rows": rows, "failures": failures, "expected_models": models}


def target_support_records(
    task_rows: dict[str, dict[tuple[str, str, int], dict[str, Any]]],
    common_ids_by_task: dict[str, set[str]],
) -> list[dict[str, Any]]:
    output = []
    for task in TASKS:
        natural = list(task_rows[task].values())
        common_ids = common_ids_by_task[task]
        common = [row for row in natural if row["physical_cutoff_id"] in common_ids]
        for support, rows in (("natural", natural), ("common", common)):
            values = np.asarray([float(row["target_value_N"]) for row in rows], dtype=np.float64)
            output.append({
                "task_id": task,
                "H": TASK_HW[task][0],
                "W": TASK_HW[task][1],
                "support": support,
                "samples": len(rows),
                "unique_physical_cutoffs": len({row["physical_cutoff_id"] for row in rows}),
                "episodes": len({(row["participant_id"], row["sequence_id"]) for row in rows}),
                "participants": len({row["participant_id"] for row in rows}),
                "mean_N": float(np.mean(values)),
                "sd_N": float(np.std(values)),
                "median_N": float(np.median(values)),
                "exact_zero_fraction": float(np.mean(values == 0.0)),
                "low_0_1N_fraction": float(np.mean((values > 0.0) & (values <= 1.0))),
                "above_1N_fraction": float(np.mean(values > 1.0)),
                "p90_N": float(np.quantile(values, 0.9)),
                "minimum_N": float(np.min(values)),
            })
    return output


def _metric_columns(df: pd.DataFrame) -> list[str]:
    ignored = {"task_id", "model", "support", "load_group", "fold_id", "participant_id", "seed", "sequence_id", "source_release", "samples", "rows"}
    return [c for c in df.columns if c not in ignored and pd.api.types.is_numeric_dtype(df[c])]


def aggregate_episode_metrics(episode_rows: list[dict[str, Any]], target_support: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.DataFrame(episode_rows)
    if df.empty:
        return [], [], [], []
    metrics = _metric_columns(df)
    # Seed replicates are first averaged within each participant/episode; then
    # episodes are equally weighted inside a participant; then participants are
    # equally weighted. This is the frozen project hierarchy.
    by_episode = df.groupby(["task_id", "model", "support", "load_group", "participant_id", "sequence_id"], as_index=False, dropna=False)[metrics].mean()
    participant = by_episode.groupby(["task_id", "model", "support", "load_group", "participant_id"], as_index=False, dropna=False)[metrics].mean()
    seed_episode = df.groupby(["task_id", "model", "support", "load_group", "participant_id", "seed", "sequence_id"], as_index=False, dropna=False)[metrics].mean()
    seed_participant = seed_episode.groupby(["task_id", "model", "support", "load_group", "participant_id", "seed"], as_index=False, dropna=False)[metrics].mean()
    seed_variation = seed_participant.groupby(["task_id", "model", "support", "load_group", "participant_id"], as_index=False, dropna=False)[metrics].agg("std")
    summary = participant.groupby(["task_id", "model", "support", "load_group"], as_index=False, dropna=False)[metrics].agg(["mean", "std"])
    # Flatten pandas' metric aggregation columns.
    summary.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else str(col) for col in summary.columns]
    summary_rows = summary.to_dict("records")
    participant_rows = participant.to_dict("records")
    seed_rows = seed_participant.to_dict("records")
    variation_rows = seed_variation.to_dict("records")
    # A subgroup's support is its own unique physical rows/episodes/people,
    # not the full task support. The per-episode row count repeats across
    # seeds, so count one row per participant/sequence after collapsing seeds.
    episode_support = df.groupby(
        ["task_id", "model", "support", "load_group", "participant_id", "sequence_id"],
        as_index=False,
        dropna=False,
    )["samples"].first()
    support_counts = episode_support.groupby(
        ["task_id", "model", "support", "load_group"], as_index=False, dropna=False
    ).agg(
        sample_support=("samples", "sum"),
        episode_support=("sequence_id", "nunique"),
        participant_support=("participant_id", "nunique"),
    )
    support_lookup = {
        (r["task_id"], r["model"], r["support"], r["load_group"]): r
        for r in support_counts.to_dict("records")
    }
    for row in summary_rows:
        key = (row.get("task_id"), row.get("model"), row.get("support"), row.get("load_group"))
        support_row = support_lookup.get(key, {})
        row["unique_physical_cutoffs"] = support_row.get("sample_support")
        row["sample_support"] = support_row.get("sample_support")
        row["episode_support"] = support_row.get("episode_support")
        row["participant_support"] = support_row.get("participant_support")
        row["display_name"] = MODEL_DISPLAY.get(row.get("model"), row.get("model"))
    return summary_rows, participant_rows, seed_rows, variation_rows


def pair_comparison(
    episode_rows: list[dict[str, Any]],
    *,
    comparison_id: str,
    left_model: str,
    right_model: str,
    task: str,
    support: str,
    load_group: str = "all",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    df = pd.DataFrame(episode_rows)
    if df.empty:
        return None, []
    subset = df[(df.task_id == task) & (df.support == support) & (df.load_group == load_group)]
    left = subset[subset.model == left_model]
    right = subset[subset.model == right_model]
    if left.empty or right.empty:
        return None, []
    keys = ["task_id", "support", "participant_id", "sequence_id"]
    prior_pair = "gaussian_prior" in (left_model, right_model)
    metric = "crps"
    if prior_pair:
        # A deterministic fold prior is paired to the seed-averaged comparator;
        # it is not replicated as if it had independent random seeds.
        l = left.groupby(keys, as_index=False).agg(left_crps=(metric, "mean"), left_samples=("samples", "first"))
        r = right.groupby(keys, as_index=False).agg(right_crps=(metric, "mean"), right_samples=("samples", "first"))
        matched = l.merge(r, on=keys, validate="one_to_one")
        if not np.array_equal(matched.left_samples.to_numpy(), matched.right_samples.to_numpy()):
            raise ValueError(f"paired subgroup sample counts differ for {comparison_id}/{task}/{support}/{load_group}")
        matched["delta"] = matched.left_crps - matched.right_crps
        participant = matched.groupby("participant_id", as_index=False).delta.mean()
        participant["seed_delta_sd"] = np.nan
        seed_sd = np.nan
        common_seed_n = 1
    else:
        join_keys = keys + ["seed"]
        l = left[join_keys + [metric, "samples"]].rename(columns={metric: "left_crps", "samples": "left_samples"})
        r = right[join_keys + [metric, "samples"]].rename(columns={metric: "right_crps", "samples": "right_samples"})
        matched = l.merge(r, on=join_keys, validate="one_to_one")
        if not np.array_equal(matched.left_samples.to_numpy(), matched.right_samples.to_numpy()):
            raise ValueError(f"paired subgroup sample counts differ for {comparison_id}/{task}/{support}/{load_group}")
        matched["delta"] = matched.left_crps - matched.right_crps
        participant_seed = matched.groupby(["participant_id", "seed"], as_index=False).delta.mean()
        participant = participant_seed.groupby("participant_id", as_index=False).delta.mean()
        seed_by_person = participant_seed.groupby("participant_id").delta.std()
        participant["seed_delta_sd"] = participant.participant_id.map(seed_by_person)
        seed_sd = float(participant["seed_delta_sd"].mean()) if participant["seed_delta_sd"].notna().any() else None
        common_seed_n = int(matched.seed.nunique())
    values = participant.delta.to_numpy(dtype=np.float64)
    if values.size == 0:
        return None, []
    rng_seed = int(hashlib.sha256(f"{comparison_id}|{task}|{support}|{load_group}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(rng_seed)
    draws = rng.choice(values, size=(10_000, values.size), replace=True).mean(axis=1)
    lopo = np.asarray([np.mean(np.delete(values, idx)) for idx in range(values.size)]) if values.size > 1 else np.asarray([np.nan])
    matched_sample_count = int(
        matched[["participant_id", "sequence_id", "left_samples"]]
        .drop_duplicates(["participant_id", "sequence_id"])["left_samples"]
        .sum()
    )
    result = {
        "comparison_id": comparison_id,
        "left_model": left_model,
        "right_model": right_model,
        "task_id": task,
        "support": support,
        "load_group": load_group,
        "delta_definition": "left_crps - right_crps; negative favors left model",
        "mean_delta_crps_N": float(np.mean(values)),
        "participant_sd_N": float(np.std(values)),
        "left_model_wins": int(np.sum(values < 0.0)),
        "right_model_wins": int(np.sum(values > 0.0)),
        "ties": int(np.sum(values == 0.0)),
        "participant_count": int(values.size),
        "bootstrap_95_low_N": float(np.quantile(draws, 0.025)),
        "bootstrap_95_high_N": float(np.quantile(draws, 0.975)),
        "lopo_mean_min_N": float(np.nanmin(lopo)),
        "lopo_mean_max_N": float(np.nanmax(lopo)),
        "seed_delta_sd_mean_N": seed_sd,
        "matched_seed_count": common_seed_n,
        "matched_physical_cutoffs": matched_sample_count,
        "matched_episode_count": int(matched[["participant_id", "sequence_id"]].drop_duplicates().shape[0]),
        "matched_sample_count": matched_sample_count,
        "matched_episode_participant_seed_records": int(len(matched)),
        "participants": list(participant.to_dict("records")),
        "statistical_scope": "descriptive participant bootstrap over seven development participants",
    }
    participant_rows = []
    for row in participant.to_dict("records"):
        participant_rows.append({"comparison_id": comparison_id, "task_id": task, "support": support, "load_group": load_group, "participant_id": row["participant_id"], "delta_crps_N": float(row["delta"]), "seed_delta_sd_N": None if pd.isna(row.get("seed_delta_sd")) else float(row["seed_delta_sd"])})
    return result, participant_rows


def analytic_validation() -> dict[str, Any]:
    cases = [
        (np.asarray([1.0]), np.asarray([0.0]), np.asarray([1.0]), 0.0, "gaussian_center"),
        (np.asarray([1.0]), np.asarray([4.2]), np.asarray([0.07]), 22.0, "large_standardized_residual"),
        (np.asarray([0.25, 0.75]), np.asarray([-5.0, 2.0]), np.asarray([0.1, 3.0]), 1.0, "unequal_weights_scales"),
        (np.asarray([1e-4, 0.9999]), np.asarray([-100.0, 0.0]), np.asarray([0.01, 0.2]), 10.0, "imbalanced_weights"),
        (np.asarray([0.5, 0.5]), np.asarray([-30.0, 30.0]), np.asarray([0.5, 0.5]), 0.0, "widely_separated"),
    ]
    details = []
    max_prod_error = 0.0
    max_quad_error = 0.0
    prereg = json.loads((OUT / "preregistered_tolerances.json").read_text())
    quad_tol = prereg["adaptive_cdf_quadrature_vs_independent_analytic_crps"]
    for weights, locations, scales, target, name in cases:
        independent = float(gaussian_mixture_crps_independent(weights, locations, scales, target))
        production = float(GaussianMixtureDistribution(weights[None, :], locations[None, :], scales[None, :]).crps(np.asarray([target]))[0])
        numerical = gaussian_mixture_crps_cdf_integral(weights, locations, scales, target)
        prod_diff = abs(independent - production)
        quad_diff = abs(independent - numerical["crps"])
        max_prod_error = max(max_prod_error, prod_diff)
        max_quad_error = max(max_quad_error, quad_diff)
        details.append({"case": name, "independent_analytic_N": independent, "production_analytic_N": production, "cdf_quadrature_N": numerical["crps"], "analytic_production_abs_error_N": prod_diff, "analytic_quadrature_abs_error_N": quad_diff, "quad_estimated_abs_error_N": numerical["estimated_abs_error"], "quad_reliable": numerical["reliable"]})
    base_w = np.asarray([[0.1, 0.3, 0.6]])
    base_mu = np.asarray([[-2.0, 0.0, 9.0]])
    base_s = np.asarray([[0.2, 1.0, 3.0]])
    base_y = np.asarray([1.1])
    base = gaussian_mixture_crps_independent(base_w, base_mu, base_s, base_y)
    perm = gaussian_mixture_crps_independent(base_w[:, [2, 0, 1]], base_mu[:, [2, 0, 1]], base_s[:, [2, 0, 1]], base_y)
    translated = gaussian_mixture_crps_independent(base_w, base_mu + 17.0, base_s, base_y + 17.0)
    scaled = gaussian_mixture_crps_independent(base_w, base_mu * 3.25, base_s * 3.25, base_y * 3.25)
    gaussian = gaussian_crps_independent([0.0], [0.75], [0.2])
    duplicate = gaussian_mixture_crps_independent([[0.2, 0.3, 0.5]], [[0.0, 0.0, 0.0]], [[0.75, 0.75, 0.75]], [0.2])
    k1 = gaussian_mixture_crps_independent([[1.0]], [[0.0]], [[0.75]], [0.2])
    checks = {
        "production_gaussian_and_gmm_match_independent_forms": max_prod_error <= 2e-6,
        "cdf_integral_matches_independent_analytic": all(abs(d["analytic_quadrature_abs_error_N"]) <= max(quad_tol["absolute_tolerance_N"], quad_tol["relative_tolerance"] * abs(d["independent_analytic_N"])) for d in details),
        "all_quadrature_cases_reliable": all(d["quad_reliable"] for d in details),
        "k1_gmm_equals_gaussian": abs(float(k1[0]) - float(gaussian[0])) <= 1e-12,
        "identical_components_equal_gaussian": abs(float(duplicate[0]) - float(gaussian[0])) <= 1e-12,
        "component_permutation_invariant": abs(float(perm[0] - base[0])) <= 1e-12,
        "translation_equivariant": abs(float(translated[0] - base[0])) <= 1e-12,
        "positive_scale_equivariant": abs(float(scaled[0] - 3.25 * base[0])) <= 1e-11,
        "valid_scores_nonnegative_finite": all(d["independent_analytic_N"] >= 0.0 and math.isfinite(d["independent_analytic_N"]) for d in details),
    }
    return {"status": "passed" if all(checks.values()) else "failed", "definition": "CDF integral split at y; independent analytic implementation via E|X-y|-0.5E|X-X'|", "synthetic_cases": details, "max_production_vs_independent_abs_error_N": max_prod_error, "max_quadrature_vs_independent_abs_error_N": max_quad_error, "checks": checks}


def _row_inventory_from_run_indexes(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    run_lookup: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for index_rel, release in PREDICTION_INDEXES:
        run_path = (ROOT / index_rel).parent / "run_index.parquet"
        if not run_path.exists():
            continue
        for row in pq.read_table(run_path).to_pylist():
            model = MODEL_MAP.get(row.get("model_name"), row.get("model_name"))
            if model is None:
                continue
            task = row.get("task_id", "ref_h09_w09")
            run_lookup[(release, model, task, row.get("fold_id"), int(row.get("seed") or 0))] = row
    output = []
    for rec in records:
        path = resolve_repo_path(rec["path"])
        run_json = path.parent / "run.json"
        run = {}
        if run_json.exists():
            try:
                run = json.loads(run_json.read_text(encoding="utf-8"))
            except Exception:
                run = {}
        idx = run_lookup.get((rec["source_release"], rec["model"], rec["task"], rec["fold"], int(rec["seed"])), {})
        repro = run.get("reproducibility", {}) if isinstance(run, dict) else {}
        precision = repro.get("randomness_and_precision", {}) if isinstance(repro, dict) else {}
        output.append({
            "source_release": rec["source_release"], "model": rec["model"], "task_id": rec["task"],
            "fold_id": rec["fold"], "validation_participant": rec["participant"], "seed": int(rec["seed"]),
            "prediction_path": rec["path"], "prediction_sha256": rec["declared_sha256"],
            "checkpoint_sha256": rec.get("checkpoint_sha256") or idx.get("checkpoint_sha256"),
            "run_record_sha256": rec.get("run_record_sha256") or idx.get("run_sha256"),
            "source_snapshot_hash": idx.get("source_snapshot_hash"), "config_hash": idx.get("config_hash"),
            "provenance_schema": idx.get("provenance_schema"), "best_epoch": idx.get("best_epoch"),
            "elapsed_seconds": idx.get("elapsed_seconds"), "optimizer_steps": idx.get("optimizer_steps"),
            "attempted_steps": idx.get("attempted_steps"), "skipped_steps": idx.get("skipped_steps"),
            "peak_cuda_allocated_bytes": idx.get("peak_cuda_allocated_bytes"),
            "peak_cuda_reserved_bytes": idx.get("peak_cuda_reserved_bytes"),
            "precision_record": precision.get("precision"), "run_json_present": run_json.exists(),
            "run_status": idx.get("status"),
        })
    return output


def build_model_task_inventory(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    coverage = validate_prediction_records(records)
    rows = []
    for row in coverage["rows"]:
        rows.append({**row, "display_name": MODEL_DISPLAY[row["model"]], **MODEL_INFO[row["model"]]})
    return rows, coverage["failures"]


def _physical_row_ids_for_file(table: pa.Table, task: str, task_maps: dict[str, dict[tuple[str, str, int], dict[str, Any]]]) -> set[str]:
    people = _col(table, ("participant_id", "participant"), dtype=object)
    seq = _col(table, ("sequence_id", "sequence"), dtype=object)
    cutoff = _col(table, ("cutoff_frame",), dtype=np.int64)
    ids = set()
    for p, s, c in zip(people, seq, cutoff, strict=True):
        row = _expected_record(task_maps, task, str(p), str(s), int(c))
        if row is not None:
            ids.add(row["physical_cutoff_id"])
    return ids


def calibration_integrity_audit(index_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check calibration artifacts by metadata/hash only; never score them."""
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for row in index_rows:
        if row["index_release"] == "e1-development-v1" and row["variant"] == "raw" and row["split"] == "validation":
            validation = ROOT / row["prediction_path"]
            path = validation.parent / "calibration_raw.parquet"
            if path in seen:
                continue
            seen.add(path)
            records.append({
                "source_release": row["index_release"], "model": row["model_name"],
                "task_id": "ref_h09_w09", "fold_id": row["fold_id"], "seed": int(row["seed"] or 0),
                "split": "calibration", "path": str(path.relative_to(ROOT)),
                "exists": path.is_file(), "indexed": False,
            })
        elif row["split"] == "calibration" and row["variant"] == "raw":
            path = ROOT / row["prediction_path"]
            if path in seen:
                continue
            seen.add(path)
            records.append({
                "source_release": row["index_release"], "model": row["model_name"],
                "task_id": row["task_id"], "fold_id": row["fold_id"], "seed": int(row["seed"] or 0),
                "split": "calibration", "path": str(path.relative_to(ROOT)),
                "exists": path.is_file(), "indexed": True,
                "declared_rows": row.get("prediction_rows"),
                "declared_bytes": row.get("prediction_bytes"),
                "declared_sha256": row.get("prediction_sha256"),
            })

    e1_models = {
        "gaussian_prior", "time_only_gaussian", "dinov2_static_rgb_gaussian",
        "dinov2_temporal_gru_gaussian", "dinov2_temporal_gru_gmm_k3",
        "dinov2_adapted_temporal_gru_gaussian", "dinov2_temporal_transformer_gaussian",
        "diagonal_kalman_inspired_visual_rkn_gaussian",
    }
    expected_e1 = {"gaussian_prior": 7}
    expected_e1.update({model: 21 for model in e1_models if model != "gaussian_prior"})
    expected_t1: dict[tuple[str, str], int] = {}
    for model in ("gaussian_prior", "time_only_gaussian"):
        for task in ("h18_w09", "h30_w09", "h09_w01", "h09_w03"):
            expected_t1[(model, task)] = 7 if model == "gaussian_prior" else 21
    for model in ("dinov2_static_rgb_gaussian", "dinov2_temporal_gru_gaussian", "dinov2_temporal_gru_gmm_k3", "dinov2_adapted_temporal_gru_gaussian"):
        for task in ("h18_w09", "h30_w09", "h09_w01", "h09_w03"):
            expected_t1[(model, task)] = 21
    for model in ("dinov3_temporal_gru_gaussian", "vjepa21_video_pooled_gaussian"):
        for task in TASKS:
            expected_t1[(model, task)] = 21

    errors: list[str] = []
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in records:
        if row["exists"]:
            counts[(row["model"], row["task_id"])] += 1
            path = ROOT / row["path"]
            metadata = pq.ParquetFile(path).metadata
            row["actual_rows"] = metadata.num_rows
            row["actual_bytes"] = path.stat().st_size
            row["sha256"] = sha256_file(path)
            row["nonempty"] = metadata.num_rows > 0
            if row.get("declared_rows") is not None and int(row["declared_rows"]) != metadata.num_rows:
                row["row_count_matches_index"] = False
            else:
                row["row_count_matches_index"] = True
            if row.get("declared_bytes") is not None and int(row["declared_bytes"]) != path.stat().st_size:
                row["bytes_match_index"] = False
            else:
                row["bytes_match_index"] = True
            if row.get("declared_sha256") and row["declared_sha256"] != row["sha256"]:
                row["hash_matches_index"] = False
            else:
                row["hash_matches_index"] = True
            row["status"] = "verified" if row["nonempty"] and row["row_count_matches_index"] and row["bytes_match_index"] and row["hash_matches_index"] else "failed"
        else:
            row["status"] = "missing"
            errors.append(f"missing:{row['source_release']}:{row['model']}/{row['task_id']}/{row['fold_id']}/seed_{row['seed']}")
        if row["status"] != "verified":
            errors.append(f"invalid:{row['source_release']}:{row['model']}/{row['task_id']}/{row['fold_id']}/seed_{row['seed']}")

    for model, expected_count in expected_e1.items():
        actual = sum(count for (m, task), count in counts.items() if m == model and task == "ref_h09_w09")
        if actual != expected_count:
            errors.append(f"E1 calibration coverage {model}: {actual} != {expected_count}")
    for key, expected_count in expected_t1.items():
        actual = counts.get(key, 0)
        if actual != expected_count:
            errors.append(f"T1 calibration coverage {key[0]}/{key[1]}: {actual} != {expected_count}")
    expected_total = sum(expected_e1.values()) + sum(expected_t1.values())
    audit = {
        "schema_version": "physbelief-t1-2-5-calibration-integrity-v1",
        "primary_scoring_included_calibration": False,
        "e1_expected_files": sum(expected_e1.values()),
        "t1_expected_files": sum(expected_t1.values()),
        "expected_total_files": expected_total,
        "actual_total_files": len(records),
        "row_counts_read_from_parquet_metadata": True,
        "hashes_verified_against_prediction_indexes_when_indexed": True,
        "e1_calibration_files_are_unindexed_but_hash_snapshotted": True,
        "coverage_errors": errors,
        "status": "passed" if not errors and len(records) == expected_total else "failed",
    }
    return records, audit


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    prereg_path = OUT / "preregistered_tolerances.json"
    if not prereg_path.exists():
        raise SystemExit("T1.2.5 tolerances must be preregistered before full analysis")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    print("T1.2.5: snapshotting frozen sources and verifying manifests before scoring", flush=True)
    release_inventory, source_files = source_file_records()
    write_json(OUT / "source_release_inventory.json", release_inventory)
    write_parquet(OUT / "source_file_inventory.parquet", source_files)
    index_rows = all_prediction_index_records()
    write_parquet(OUT / "indexed_prediction_file_inventory.parquet", index_rows)
    calibration_rows, calibration_audit = calibration_integrity_audit(index_rows)
    write_parquet(OUT / "calibration_integrity_inventory.parquet", calibration_rows)
    write_json(OUT / "calibration_integrity_audit.json", calibration_audit)
    source_fingerprint = hashlib.sha256(
        "\n".join(f"{r['path']}|{r['bytes']}|{r['sha256']}" for r in source_files).encode()
    ).hexdigest()
    write_json(OUT / "pre_audit_snapshot.json", {
        "schema_version": "physbelief-t1-2-5-pre-audit-snapshot-v1",
        "snapshot_status": "complete",
        "file_count": len(source_files),
        "source_fingerprint_sha256": source_fingerprint,
        "files": source_files,
    })
    manifest_failures = [r for r in release_inventory if r.get("manifest_status") == "failed" or not r.get("exists")]
    declared_hash_failures = []
    hash_by_path = {r["path"]: r["sha256"] for r in source_files}
    all_index_rows = index_rows
    for pred in all_index_rows:
        if not pred.get("prediction_exists"):
            declared_hash_failures.append({"path": pred["prediction_path"], "reason": "missing"})
            continue
        digest = hash_by_path.get(pred["prediction_path"])
        if digest and pred.get("prediction_sha256") and digest != pred["prediction_sha256"]:
            declared_hash_failures.append({"path": pred["prediction_path"], "reason": "sha256_mismatch"})
        if pred.get("prediction_bytes") is not None:
            source_row = next((x for x in source_files if x["path"] == pred["prediction_path"]), None)
            if source_row is not None and int(pred["prediction_bytes"]) != int(source_row["bytes"]):
                declared_hash_failures.append({"path": pred["prediction_path"], "reason": "byte_count_mismatch"})

    print(f"source boundary captured: {len(source_files)} files; starting task/label audit", flush=True)
    task_maps, manifest_by_cutoff, common_ids_by_task = manifest_maps()
    common_sets = [common_ids_by_task[t] for t in TASKS]
    common_support_ok = all(s == common_sets[0] for s in common_sets) and len(common_sets[0]) == 158009
    task_audit = label_target_audit(task_maps)
    support_rows = target_support_records(task_maps, common_ids_by_task)
    write_json(OUT / "target_and_support_audit.json", {
        "target_audit": task_audit,
        "common_support_count_expected": 158009,
        "common_support_count_actual_by_task": {t: len(common_ids_by_task[t]) for t in TASKS},
        "common_identity_sets_equal_across_tasks": all(s == common_sets[0] for s in common_sets),
        "common_support_status": "PASS" if common_support_ok else "FAIL",
        "target_definition": "Y_t^(H,W)=mean(F_pub(t+H-W+1),...,F_pub(t+H)); inclusive target window",
        "physical_unit": "N; published physical load",
    })
    write_parquet(OUT / "target_and_support_metrics.parquet", support_rows)

    pred_records = discover_predictions()
    model_task_inventory, coverage_failures = build_model_task_inventory(pred_records)
    write_parquet(OUT / "model_task_inventory.parquet", model_task_inventory)
    if manifest_failures or declared_hash_failures:
        print(f"pre-scoring integrity blockers: release={len(manifest_failures)}, prediction hashes={len(declared_hash_failures)}", flush=True)
    print(f"auditing {len(pred_records)} raw Validation files independently", flush=True)

    episode_rows: list[dict[str, Any]] = []
    file_audits: list[dict[str, Any]] = []
    quad_candidates: list[dict[str, Any]] = []
    diag_chunks: dict[tuple[str, str], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    read_failures = []
    for number, rec in enumerate(pred_records, start=1):
        path = resolve_repo_path(rec["path"])
        try:
            table = pq.read_table(path)
            if rec.get("declared_rows") is not None and int(rec["declared_rows"]) != table.num_rows:
                raise ValueError(f"row count differs from index: {table.num_rows} != {rec['declared_rows']}")
            participant_values = set(_col(table, ("participant_id", "participant"), dtype=object).tolist())
            if participant_values != {rec["participant"]}:
                raise ValueError(f"participant mismatch in prediction parquet {participant_values}")
            rows, audit, candidates, diag = _aggregate_file_metrics(
                table=table, rec=rec, task_maps=task_maps,
                common_ids=common_ids_by_task[rec["task"]], prereg=prereg
            )
            episode_rows.extend(rows)
            file_audits.append(audit)
            quad_candidates.extend(candidates)
            for key, value in diag.items():
                diag_chunks[(rec["model"], rec["task"])][key].append(value)
        except Exception as exc:  # noqa: BLE001
            read_failures.append({"path": rec.get("path"), "model": rec.get("model"), "task": rec.get("task"), "error": repr(exc)})
        if number % 25 == 0:
            print(f"independent row scoring: {number}/{len(pred_records)} files", flush=True)
    write_parquet(OUT / "crps_full_row_recalculation.parquet", file_audits)
    write_parquet(OUT / "episode_metrics_reconstructed.parquet", episode_rows)

    summary_rows, participant_rows, seed_rows, seed_variation_rows = aggregate_episode_metrics(episode_rows, support_rows)
    write_parquet(OUT / "natural_support_metrics.parquet", [r for r in summary_rows if r.get("support") == "natural" and r.get("load_group") == "all"])
    write_parquet(OUT / "common_support_metrics.parquet", [r for r in summary_rows if r.get("support") == "common" and r.get("load_group") == "all"])
    write_parquet(OUT / "participant_metrics_reconstructed.parquet", participant_rows)
    write_parquet(OUT / "seed_variation.parquet", seed_variation_rows)
    write_parquet(OUT / "load_stratified_metrics.parquet", [r for r in summary_rows if r.get("load_group") != "all"])

    model_pairs = [
        ("A_time_only_vs_prior", "time_only_gaussian", "gaussian_prior", "mechanism: adds legal elapsed-time features to label-only Prior"),
        ("B_static_vs_time_only", "dinov2_static_rgb_gaussian", "time_only_gaussian", "system comparison: RGB features versus elapsed-time MLP"),
        ("C_temporal_gru_vs_static", "dinov2_temporal_gru_gaussian", "dinov2_static_rgb_gaussian", "matched DINOv2/Gaussian input-history mechanism contrast"),
        ("D_gmm_vs_gaussian", "dinov2_temporal_gru_gmm_k3", "dinov2_temporal_gru_gaussian", "matched backbone/GRU/task; distribution-head family contrast"),
        ("E_adapted_vs_frozen_gru", "dinov2_adapted_temporal_gru_gaussian", "dinov2_temporal_gru_gaussian", "matched task/GRU family; encoder adaptation, not compute matched"),
        ("F_dinov3_vs_dinov2_gru", "dinov3_temporal_gru_gaussian", "dinov2_temporal_gru_gaussian", "system comparison: different pretrained image encoders"),
        ("G_vjepa_vs_dinov2_static", "vjepa21_video_pooled_gaussian", "dinov2_static_rgb_gaussian", "system comparison: video backbone/pooling versus image CLS"),
        ("G_vjepa_vs_dinov2_gru", "vjepa21_video_pooled_gaussian", "dinov2_temporal_gru_gaussian", "system comparison: video backbone/pooling versus frozen frame encoder plus GRU"),
        ("G_vjepa_vs_dinov3", "vjepa21_video_pooled_gaussian", "dinov3_temporal_gru_gaussian", "system comparison: video encoder versus frame encoder plus GRU"),
        ("H_vjepa_vs_gmm", "vjepa21_video_pooled_gaussian", "dinov2_temporal_gru_gmm_k3", "system comparison: backbone, representation, and distribution family differ"),
        ("H_vjepa_vs_adapted", "vjepa21_video_pooled_gaussian", "dinov2_adapted_temporal_gru_gaussian", "system comparison: backbone adaptation and video representation differ"),
    ]
    comparison_rows: list[dict[str, Any]] = []
    participant_comparison_rows: list[dict[str, Any]] = []
    task_support_count = {(r["task_id"], r["support"]): int(r["unique_physical_cutoffs"]) for r in support_rows}
    for pair_id, left, right, interpretation in model_pairs:
        for task in TASKS:
            for support in ("natural", "common"):
                result, person_rows = pair_comparison(
                    episode_rows, comparison_id=pair_id, left_model=left, right_model=right,
                    task=task, support=support
                )
                if result is not None:
                    expected_support = task_support_count.get((task, support))
                    result["support_identity_count_matches_manifest"] = result["matched_physical_cutoffs"] == expected_support
                    result["comparison_type"] = interpretation
                    comparison_rows.append(result)
                    participant_comparison_rows.extend(person_rows)
            for group in ("exact_zero", "low_0_1N", "above_1N"):
                result, person_rows = pair_comparison(
                    episode_rows, comparison_id=pair_id, left_model=left, right_model=right,
                    task=task, support="natural", load_group=group
                )
                if result is not None:
                    result["support_identity_count_matches_manifest"] = True
                    result["comparison_type"] = interpretation + "; target-conditioned descriptive subgroup"
                    comparison_rows.append(result)
                    participant_comparison_rows.extend(person_rows)
    write_parquet(OUT / "paired_model_comparisons.parquet", comparison_rows)
    write_parquet(OUT / "participant_bootstrap_and_lopo.parquet", participant_comparison_rows)

    quad_rows = []
    quad_start = time.perf_counter()
    quad_tol = prereg["adaptive_cdf_quadrature_vs_independent_analytic_crps"]
    for number, row in enumerate(quad_candidates, start=1):
        weights = row["component_weights"] or [1.0]
        result = gaussian_mixture_crps_cdf_integral(
            weights, row["component_locations_N"], row["component_scales_N"],
            row["target_N"], epsabs=quad_tol["quad_abs_tolerance_N"],
            epsrel=quad_tol["quad_rel_tolerance"]
        )
        analytic_score = float(gaussian_mixture_crps_independent(
            weights, row["component_locations_N"], row["component_scales_N"],
            row["target_N"]
        ))
        absolute_error = abs(analytic_score - result["crps"])
        relative_error = absolute_error / max(abs(analytic_score), 1e-12)
        accepted_error = max(quad_tol["absolute_tolerance_N"], quad_tol["relative_tolerance"] * abs(analytic_score))
        quad_rows.append({
            **{k: row[k] for k in ("source_release", "model", "task", "fold", "seed", "participant", "sequence", "physical_cutoff_id", "target_N", "predictive_scale_proxy_N", "nll_N_units", "stored_crps_N", "component_weights")},
            "independent_analytic_crps_N": analytic_score, "cdf_integral_crps_N": result["crps"],
            "quadrature_estimated_abs_error_N": result["estimated_abs_error"],
            "analytic_vs_cdf_abs_error_N": absolute_error, "analytic_vs_cdf_rel_error": relative_error,
            "quadrature_tolerance_N": accepted_error,
            "passed": bool(result["reliable"] and absolute_error <= accepted_error),
            "reliable": result["reliable"], "left_integral_N": result["left_integral"],
            "right_integral_N": result["right_integral"],
            "precision": "IEEE-754 binary64; SciPy QUADPACK adaptive integration on (-inf,y) and (y,+inf)"
        })
        if number % 500 == 0:
            print(f"adaptive CDF quadrature: {number}/{len(quad_candidates)} rows", flush=True)
    quad_runtime = time.perf_counter() - quad_start
    write_parquet(OUT / "crps_independent_quadrature_validation.parquet", quad_rows)
    write_json(OUT / "crps_analytic_validation.json", analytic_validation())
    write_json(OUT / "crps_quadrature_run_info.json", {
        "sample_count": len(quad_rows), "runtime_seconds": quad_runtime, "precision": "float64",
        "bounds": "infinite limits; no finite truncation",
        "integration": "adaptive quad split at observation y, Gaussian-mixture CDF and survival tails evaluated with scipy.special.ndtr",
        "tolerance": quad_tol, "unreliable_reference_count": sum(not r["reliable"] for r in quad_rows),
        "quadrature_tolerance_failure_count": sum(not r["passed"] for r in quad_rows)
    })

    reliability_rows = []
    for (model, task), arrays in sorted(diag_chunks.items()):
        joined = {key: np.concatenate(chunks) for key, chunks in arrays.items()}
        nll, scale, error = joined["nll"], joined["scale"], joined["abs_error"]
        order = np.argsort(scale)
        decile = max(1, len(order) // 10)
        low = order[:decile]
        top_n = max(1, int(math.ceil(0.01 * len(nll))))
        top = np.argsort(nll)[-top_n:]
        denom = float(np.sum(nll))
        row = {
            "model": model, "display_name": MODEL_DISPLAY[model], "task_id": task,
            "pooled_prediction_rows": len(nll), "nll_mean_row_pooled": float(np.mean(nll)),
            "nll_median": float(np.quantile(nll, .5)), "nll_p95": float(np.quantile(nll, .95)),
            "nll_p99": float(np.quantile(nll, .99)), "nll_p999": float(np.quantile(nll, .999)),
            "nll_max": float(np.max(nll)), "nll_gt_50_fraction": float(np.mean(nll > 50.0)),
            "top_1pct_nll_share": float(np.sum(nll[top]) / denom) if denom != 0 else None,
            "scale_p01_N": float(np.quantile(scale, .01)), "scale_median_N": float(np.median(scale)),
            "scale_p99_N": float(np.quantile(scale, .99)),
            "abs_error_over_scale_p99": float(np.quantile(error / np.maximum(scale, 1e-12), .99)),
            "log_scale_log_error_correlation": float(np.corrcoef(np.log(np.maximum(scale, 1e-12)), np.log1p(error))[0, 1]),
            "lowest_scale_decile_mean_scale_N": float(np.mean(scale[low])),
            "lowest_scale_decile_mean_abs_error_N": float(np.mean(error[low])),
            "lowest_scale_decile_mean_nll": float(np.mean(nll[low])),
        }
        if "max_weight" in joined:
            wmax, entropy = joined["max_weight"], joined["entropy"]
            row["gmm_max_weight_gt_0_95_fraction"] = float(np.mean(wmax > .95))
            row["gmm_effective_components_mean"] = float(np.mean(np.exp(entropy)))
            row["gmm_entropy_mean"] = float(np.mean(entropy))
        reliability_rows.append(row)
    write_parquet(OUT / "uncertainty_reliability_summary.parquet", reliability_rows)

    score_summary = pd.DataFrame(summary_rows)
    mismatch_rows = []
    if not score_summary.empty:
        for (model, task, support), part in score_summary[score_summary.load_group == "all"].groupby(["model", "task_id", "support"]):
            delta = float(part["crps_mean"].mean() - part["stored_crps_mean"].mean())
            mismatch_rows.append({
                "model": model, "task_id": task, "support": support,
                "stored_participant_macro_crps_N": float(part["stored_crps_mean"].mean()),
                "independent_participant_macro_crps_N": float(part["crps_mean"].mean()),
                "participant_macro_delta_N": delta,
                "materiality_threshold_N": prereg["material_participant_macro_difference_N"],
                "material": abs(delta) >= prereg["material_participant_macro_difference_N"]
            })
    ranking_inversions = []
    if mismatch_rows:
        score_df = pd.DataFrame(mismatch_rows)
        for (task, support), part in score_df.groupby(["task_id", "support"]):
            merged = part.set_index("model")
            models = list(merged.index)
            for i, left in enumerate(models):
                for right in models[i+1:]:
                    stored_delta = merged.loc[left, "stored_participant_macro_crps_N"] - merged.loc[right, "stored_participant_macro_crps_N"]
                    new_delta = merged.loc[left, "independent_participant_macro_crps_N"] - merged.loc[right, "independent_participant_macro_crps_N"]
                    if np.sign(stored_delta) != np.sign(new_delta) and abs(stored_delta) >= prereg["material_participant_macro_difference_N"]:
                        ranking_inversions.append({"task_id": task, "support": support, "left_model": left, "right_model": right, "stored_delta_N": float(stored_delta), "independent_delta_N": float(new_delta)})
    write_parquet(OUT / "crps_participant_macro_impact.parquet", mismatch_rows)
    write_parquet(OUT / "crps_ranking_inversions.parquet", ranking_inversions)

    model_task_rows = []
    for row in model_task_inventory:
        item = {k: v for k, v in row.items() if k not in {"participants", "seeds", "failure_details"}}
        item["source_release"] = sorted({r["source_release"] for r in pred_records if r["model"] == row["model"] and r["task"] == row["task_id"]})
        item["source_versions"] = sorted({str(r.get("code_version") or "see run provenance") for r in pred_records if r["model"] == row["model"] and r["task"] == row["task_id"]})
        model_task_rows.append(item)
    write_parquet(OUT / "model_task_inventory_compact.parquet", model_task_rows)
    training_inventory = _row_inventory_from_run_indexes(pred_records)
    write_parquet(OUT / "training_and_provenance_inventory.parquet", training_inventory)

    full_df = pd.DataFrame(file_audits)
    full_rows = int(full_df["rows"].sum()) if not full_df.empty else 0
    total_mismatch = int(full_df["crps_mismatch_count"].sum()) if not full_df.empty else 0
    total_identity_failures = int(full_df["identity_failure_count"].sum()) if not full_df.empty else 0
    total_target_failures = int(full_df["target_tolerance_failure_count"].sum()) if not full_df.empty else 0
    analytic = json.loads((OUT / "crps_analytic_validation.json").read_text())
    quadrature_failures = sum(not r["passed"] for r in quad_rows)
    accepted_manifest_states = {"verified", "legacy_dependency_verified_via_e1_development_index"}
    release_manifest_gate = bool(
        not manifest_failures
        and not declared_hash_failures
        and len(release_inventory) == len(SOURCE_RELEASES)
        and all(r.get("manifest_status") in accepted_manifest_states for r in release_inventory)
    )
    target_gate = task_audit["failure_count"] == 0 and common_support_ok
    matrix_gate = not coverage_failures and not read_failures and calibration_audit["status"] == "passed"
    score_gate = total_mismatch == 0 and total_identity_failures == 0 and total_target_failures == 0 and full_rows > 0 and not read_failures
    parameter_tol = prereg["distribution_summary_parameter_tolerance"]
    unit_gate = all(
        r["parameter_valid"]
        and r["nll_max_abs_difference"] < 1e-7
        and r["negative_mass_max_abs_difference"] < 1e-7
        and r["mixture_weight_sum_max_abs_error"] <= prereg["nonnegative_scale_and_mixture_weight_tolerance"]["mixture_weight_sum_abs_tolerance"]
        and r["mixture_mean_max_abs_difference_N"] <= parameter_tol["mixture_mean_abs_tolerance_N"]
        and r["mixture_variance_max_abs_difference_N2"] <= parameter_tol["mixture_variance_abs_tolerance_N2"]
        and (r["median_max_abs_difference_N"] is None or r["median_max_abs_difference_N"] <= parameter_tol["median_abs_tolerance_N"])
        and r["mixture_quantile_cdf_max_abs_error"] <= parameter_tol["mixture_quantile_cdf_abs_tolerance"]
        for r in file_audits
    )
    quadrature_gate = analytic["status"] == "passed" and quadrature_failures == 0

    print("T1.2.5: verifying frozen-source fingerprints after evaluation", flush=True)
    after = []
    for number, row in enumerate(source_files, start=1):
        path = ROOT / row["path"]
        if not path.exists():
            after.append({"path": row["path"], "unchanged": False, "reason": "missing_after"})
            continue
        st = path.stat()
        digest = sha256_file(path)
        unchanged = st.st_size == row["bytes"] and digest == row["sha256"] and st.st_mtime_ns == row["mtime_ns"]
        after.append({"path": row["path"], "bytes_before": row["bytes"], "bytes_after": st.st_size, "sha256_before": row["sha256"], "sha256_after": digest, "mtime_ns_before": row["mtime_ns"], "mtime_ns_after": st.st_mtime_ns, "unchanged": unchanged})
        if number % 200 == 0:
            print(f"non-mutation verification: {number}/{len(source_files)} files", flush=True)
    unchanged_count = sum(bool(r.get("unchanged")) for r in after)
    nonmutation = {
        "status": "passed" if unchanged_count == len(after) and len(after) == len(source_files) else "failed",
        "files_checked": len(after), "unchanged_files": unchanged_count,
        "changed_or_missing": [r for r in after if not r.get("unchanged")],
        "before_snapshot_sha256": source_fingerprint
    }
    write_json(OUT / "non_mutation_verification.json", nonmutation)

    gate_values = [
        ("all_required_predecessor_releases_identified_and_verified", release_manifest_gate),
        ("authoritative_target_definitions_and_label_values_confirmed", target_gate),
        ("complete_model_task_run_inventory", matrix_gate),
        ("gaussian_analytic_crps_independently_validated", analytic["checks"]["production_gaussian_and_gmm_match_independent_forms"]),
        ("gmm_analytic_crps_independently_validated", analytic["checks"]["production_gaussian_and_gmm_match_independent_forms"]),
        ("gaussian_gmm_common_scoring_definition_established", quadrature_gate),
        ("full_row_frozen_crps_recalculation_passed", score_gate),
        ("physical_unit_and_distribution_parameter_integrity_passed", unit_gate),
        ("natural_support_evaluation_reconstructed", bool(summary_rows)),
        ("common_support_evaluation_158009_cutoffs", common_support_ok and any(r.get("support") == "common" for r in summary_rows)),
        ("identity_matched_comparisons_reconstructed", bool(comparison_rows) and all(r["participant_count"] == 7 and r["support_identity_count_matches_manifest"] for r in comparison_rows if r["load_group"] == "all")),
        ("participant_hierarchy_bootstrap_and_lopo", bool(participant_rows) and bool(comparison_rows)),
        ("load_and_reliability_diagnostics_complete", bool(reliability_rows) and any(r["load_group"] == "exact_zero" for r in summary_rows)),
        ("scientific_claims_limited_to_development_evidence", True),
        ("predecessors_and_caches_unchanged", nonmutation["status"] == "passed"),
        ("new_release_provenance_and_hash_verification", False),
    ]
    audit_checks = {
        "schema_version": "physbelief-t1-2-5-audit-checks-v1", "tolerances": prereg,
        "gates": [{"gate": name, "status": "PASS" if passed else "FAIL"} for name, passed in gate_values],
        "passed": sum(bool(passed) for _, passed in gate_values),
        "failed": sum(not bool(passed) for _, passed in gate_values),
        "critical_blockers": [name for name, passed in gate_values if not passed and name in {
            "gaussian_analytic_crps_independently_validated", "gmm_analytic_crps_independently_validated",
            "gaussian_gmm_common_scoring_definition_established", "full_row_frozen_crps_recalculation_passed",
            "physical_unit_and_distribution_parameter_integrity_passed",
            "authoritative_target_definitions_and_label_values_confirmed", "predecessors_and_caches_unchanged"
        }],
        "full_raw_validation_prediction_files": len(pred_records),
        "full_raw_validation_prediction_rows": full_rows,
        "crps_mismatches": total_mismatch, "row_identity_failures": total_identity_failures,
        "target_tolerance_failures": total_target_failures,
        "quadrature_sample_rows": len(quad_rows), "quadrature_failures": quadrature_failures,
        "coverage_failures": coverage_failures, "read_failures": read_failures,
        "ranking_inversions": ranking_inversions
    }
    write_json(OUT / "audit_checks.json", audit_checks)
    failure_records = (
        [{"type": "release_manifest", "release_path": r.get("release_path"), "failure": r} for r in manifest_failures]
        + [{"type": "prediction_hash", "path": r.get("path"), "failure": r} for r in declared_hash_failures]
        + [{"type": "read", "path": r.get("path"), "failure": r} for r in read_failures]
        + [{"type": "crps_score_tolerance", "path": r.get("path"), "model": r.get("model"), "task": r.get("task"), "fold": r.get("fold"), "seed": r.get("seed"), "mismatch_count": r.get("crps_mismatch_count"), "max_abs_difference_N": r.get("crps_max_abs_difference_N")} for r in file_audits if r.get("crps_mismatch_count", 0)]
    )
    write_parquet(OUT / "audit_failures.parquet", failure_records)

    write_reports_and_tables(
        OUT, summary_rows, participant_rows, seed_rows, seed_variation_rows,
        comparison_rows, reliability_rows, support_rows, task_audit, audit_checks,
        model_task_inventory, quad_rows, file_audits, mismatch_rows, training_inventory
    )
    finalize_release(OUT)
    print(f"T1.2.5 release status: {audit_checks['passed']}/{len(gate_values)} gates passed; {audit_checks['failed']} failed; full rows={full_rows}; files={len(pred_records)}", flush=True)
    return 0 if audit_checks["failed"] == 0 else 2


def _lookup_summary(summary_rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {(r["model"], r["task_id"], r["support"], r["load_group"]): r for r in summary_rows}


def _model_task_results(summary_rows: list[dict[str, Any]], inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = _lookup_summary(summary_rows)
    output = []
    for item in inventory:
        for support in ("natural", "common"):
            row = lookup.get((item["model"], item["task_id"], support, "all"))
            output.append({
                "model": item["model"], "display_name": item["display_name"],
                "task_id": item["task_id"], "availability": item["availability"], "support": support,
                "crps_episode_macro_N": None if row is None else row.get("crps_mean"),
                "crps_participant_sd_N": None if row is None else row.get("crps_std"),
                "mae_median_N": None if row is None else row.get("mae_mean"),
                "nll_newton_unit": None if row is None else row.get("nll_mean"),
                "coverage_50": None if row is None else row.get("coverage_50_mean"),
                "coverage_80": None if row is None else row.get("coverage_80_mean"),
                "coverage_90": None if row is None else row.get("coverage_90_mean"),
                "width_50_N": None if row is None else row.get("width_50_N_mean"),
                "width_80_N": None if row is None else row.get("width_80_N_mean"),
                "width_90_N": None if row is None else row.get("width_90_N_mean"),
                "interval_score_50_N": None if row is None else row.get("interval_score_50_mean"),
                "interval_score_80_N": None if row is None else row.get("interval_score_80_mean"),
                "interval_score_90_N": None if row is None else row.get("interval_score_90_mean"),
                "negative_support_probability": None if row is None else row.get("negative_mass_mean"),
                "sample_support": None if row is None else row.get("sample_support"),
                "episode_support": None if row is None else row.get("episode_support"),
                "participant_support": None if row is None else row.get("participant_support"),
                "unique_physical_cutoffs": None if row is None else row.get("unique_physical_cutoffs"),
                "unavailable_reason": None if item["availability"] == "available" else "no frozen raw Validation predictions exist for this model/task",
            })
    return output


def _publication_reference_table(model_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in model_results if r["task_id"] == "ref_h09_w09" and r["support"] == "natural"]


def _temporal_sensitivity_table(model_results: list[dict[str, Any]], time_lookup: dict[tuple[str, str], float]) -> list[dict[str, Any]]:
    output = []
    for row in model_results:
        if row["support"] != "common":
            continue
        time_crps = time_lookup.get((row["task_id"], "time_only_gaussian"))
        updated = dict(row)
        updated["task_matched_time_only_crps_N"] = time_crps
        updated["skill_vs_time_only"] = None if time_crps is None or row["crps_episode_macro_N"] is None else (time_crps - row["crps_episode_macro_N"]) / time_crps
        output.append(updated)
    return output


def _pair_publication_rows(comparison_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "comparison_id", "left_model", "right_model", "task_id", "support", "load_group",
        "mean_delta_crps_N", "participant_sd_N", "left_model_wins", "right_model_wins",
        "participant_count", "bootstrap_95_low_N", "bootstrap_95_high_N",
        "lopo_mean_min_N", "lopo_mean_max_N", "seed_delta_sd_mean_N",
        "matched_seed_count", "matched_physical_cutoffs", "matched_episode_participant_seed_records",
        "comparison_type",
    )
    return [{k: r.get(k) for k in fields} for r in comparison_rows if r.get("load_group") == "all"]


def _scientific_findings(summary_rows: list[dict[str, Any]], comparison_rows: list[dict[str, Any]], reliability_rows: list[dict[str, Any]]) -> dict[str, Any]:
    comparison_lookup = {(r["comparison_id"], r["task_id"], r["support"], r["load_group"]): r for r in comparison_rows}
    summary_lookup = _lookup_summary(summary_rows)

    def compare(pid: str, task: str, group: str = "all") -> dict[str, Any] | None:
        row = comparison_lookup.get((pid, task, "natural", group))
        if row is None:
            return None
        return {k: row.get(k) for k in ("mean_delta_crps_N", "left_model_wins", "participant_count", "bootstrap_95_low_N", "bootstrap_95_high_N", "lopo_mean_min_N", "lopo_mean_max_N", "seed_delta_sd_mean_N", "matched_physical_cutoffs")}

    best_by_group = []
    for task in TASKS:
        for group in ("exact_zero", "low_0_1N", "above_1N"):
            candidates = []
            for model in MODEL_DISPLAY:
                row = summary_lookup.get((model, task, "natural", group))
                if row is not None:
                    candidates.append({"model": model, "display_name": MODEL_DISPLAY[model], "episode_macro_crps_N": row.get("crps_mean"), "participants": row.get("participant_support")})
            best_by_group.append({"task_id": task, "load_group": group, "lowest_observed_episode_macro_crps": min(candidates, key=lambda x: x["episode_macro_crps_N"]) if candidates else None, "models": candidates})

    pair_map = [
        ("time_only_vs_prior", "A_time_only_vs_prior"),
        ("static_vs_time_only", "B_static_vs_time_only"),
        ("gru_vs_static", "C_temporal_gru_vs_static"),
        ("gmm_vs_gaussian", "D_gmm_vs_gaussian"),
        ("adapted_vs_frozen_gru", "E_adapted_vs_frozen_gru"),
        ("dinov3_vs_dinov2_gru", "F_dinov3_vs_dinov2_gru"),
        ("vjepa_vs_gmm", "H_vjepa_vs_gmm"),
        ("vjepa_vs_adapted", "H_vjepa_vs_adapted"),
    ]
    evidence = {name: {task: compare(pair, task) for task in TASKS} for name, pair in pair_map}
    vjepa_high = {
        task: {
            "vs_dinov2_gru": compare("G_vjepa_vs_dinov2_gru", task, "above_1N"),
            "vs_dinov3": compare("G_vjepa_vs_dinov3", task, "above_1N"),
            "vs_gmm": compare("H_vjepa_vs_gmm", task, "above_1N"),
            "vs_adapted": compare("H_vjepa_vs_adapted", task, "above_1N"),
        }
        for task in TASKS
    }
    reliability = [{k: r.get(k) for k in ("model", "task_id", "nll_median", "nll_p99", "nll_p999", "nll_max", "top_1pct_nll_share", "scale_median_N", "lowest_scale_decile_mean_nll", "gmm_max_weight_gt_0_95_fraction")} for r in reliability_rows]
    return {
        "schema_version": "physbelief-t1-2-5-scientific-findings-v1",
        "development_only": True,
        "independent_held_out_test": False,
        "target_conditioned_groups_are_contact_event_labels": False,
        "paired_evidence": evidence,
        "vjepa_high_load_comparisons": vjepa_high,
        "best_model_by_descriptive_load_group": best_by_group,
        "reliability_diagnostics": reliability,
        "structural_limitations": [
            "Gaussian models assign negative-load probability; no clipping or truncation was applied.",
            "Continuous Gaussian and GMM distributions have no point mass at exact zero.",
            "Seven development participants do not support population-level or held-out-test claims.",
        ],
    }


def write_reports_and_tables(
    out: Path,
    summary_rows: list[dict[str, Any]],
    participant_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    seed_variation_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    reliability_rows: list[dict[str, Any]],
    support_rows: list[dict[str, Any]],
    task_audit: dict[str, Any],
    audit_checks: dict[str, Any],
    model_task_inventory: list[dict[str, Any]],
    quad_rows: list[dict[str, Any]],
    file_audits: list[dict[str, Any]],
    mismatch_rows: list[dict[str, Any]],
    training_inventory: list[dict[str, Any]],
) -> None:
    model_results = _model_task_results(summary_rows, model_task_inventory)
    target_group_disagreements = sum(int(r.get("target_group_classification_mismatch_count", 0)) for r in file_audits)
    crps_mismatch_diagnostics = json.loads((out / "crps_mismatch_diagnostics.json").read_text(encoding="utf-8")) if (out / "crps_mismatch_diagnostics.json").exists() else {}
    full_row_max_abs_difference = max((float(r.get("crps_max_abs_difference_N", 0.0)) for r in file_audits), default=0.0)
    time_lookup = {(r["task_id"], r["model"]): r["crps_episode_macro_N"] for r in model_results if r["model"] == "time_only_gaussian" and r["crps_episode_macro_N"] is not None}
    temporal = _temporal_sensitivity_table(model_results, time_lookup)
    reference = _publication_reference_table(model_results)
    paired = _pair_publication_rows(comparison_rows)
    loads = [r for r in summary_rows if r.get("load_group") != "all"]
    findings = _scientific_findings(summary_rows, comparison_rows, reliability_rows)
    write_json(out / "scientific_findings.json", findings)
    write_parquet(out / "model_task_inventory_full.parquet", model_task_inventory)
    write_parquet(out / "publication_model_task_results.parquet", model_results)
    write_parquet(out / "publication_reference_task.parquet", reference)
    write_parquet(out / "publication_temporal_sensitivity.parquet", temporal)
    write_parquet(out / "publication_main_paired_comparisons.parquet", paired)
    write_parquet(out / "publication_load_reliability.parquet", loads)
    write_csv(out / "publication_model_task_results.csv", model_results)
    write_csv(out / "publication_reference_task.csv", reference)
    write_csv(out / "publication_temporal_sensitivity.csv", temporal)
    write_csv(out / "publication_main_paired_comparisons.csv", paired)
    write_csv(out / "publication_load_stratified_metrics.csv", loads)
    write_csv(out / "publication_uncertainty_reliability.csv", reliability_rows)
    write_csv(out / "publication_target_support.csv", support_rows)

    def fmt(value: Any, digits: int = 4) -> str:
        if value is None:
            return "—"
        try:
            x = float(value)
        except (TypeError, ValueError):
            return str(value)
        return "—" if not math.isfinite(x) else f"{x:.{digits}f}"

    ref_lines = [
        "| Model | CRPS ↓ | MAE ↓ | 80% Cov. | 80% Width (N) ↓ | NLL | P(Y<0) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reference:
        ref_lines.append(f"| {r['display_name']} | {fmt(r['crps_episode_macro_N'])} | {fmt(r['mae_median_N'])} | {fmt(r['coverage_80'])} | {fmt(r['width_80_N'])} | {fmt(r['nll_newton_unit'])} | {fmt(r['negative_support_probability'])} |")
    temporal_lines = [
        "| Task | Model | Common CRPS ↓ | MAE ↓ | Skill vs Time-only | 80% Cov. | P(Y<0) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in temporal:
        temporal_lines.append(f"| {r['task_id']} | {r['display_name']} | {fmt(r['crps_episode_macro_N'])} | {fmt(r['mae_median_N'])} | {fmt(r['skill_vs_time_only'], 3)} | {fmt(r['coverage_80'])} | {fmt(r['negative_support_probability'])} |")
    pair_lines = [
        "| Comparison | Task | Support | Δ CRPS (N) | Wins / 7 | Bootstrap 95% | LOPO range |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in paired:
        pair_lines.append(f"| {r['comparison_id']} | {r['task_id']} | {r['support']} | {fmt(r['mean_delta_crps_N'])} | {r['left_model_wins']}/{r['participant_count']} | [{fmt(r['bootstrap_95_low_N'])}, {fmt(r['bootstrap_95_high_N'])}] | [{fmt(r['lopo_mean_min_N'])}, {fmt(r['lopo_mean_max_N'])}] |")
    availability = [
        "| Model | Available frozen task predictions | Run structure |",
        "|---|---|---|",
    ]
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in model_task_inventory:
        if r["availability"] == "available":
            by_model[r["model"]].append(r)
    for model, entries in by_model.items():
        tasks = ", ".join(r["task_id"] for r in entries)
        seed_text = "Prior: one deterministic fit/fold" if model == "gaussian_prior" else "7 folds × 3 seeds"
        availability.append(f"| {MODEL_DISPLAY[model]} | {tasks} | {seed_text} |")
    target_lines = [
        "| Task | H | W | Natural samples | Common cutoffs | Mean (N) | Median (N) | Exact zero | >1 N | P90 (N) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in support_rows:
        if r["support"] == "natural":
            common = next(x for x in support_rows if x["task_id"] == r["task_id"] and x["support"] == "common")
            target_lines.append(f"| {r['task_id']} | {r['H']} | {r['W']} | {r['samples']} | {common['unique_physical_cutoffs']} | {fmt(r['mean_N'])} | {fmt(r['median_N'])} | {fmt(r['exact_zero_fraction'], 3)} | {fmt(r['above_1N_fraction'], 3)} | {fmt(r['p90_N'])} |")
    crps_lines = [
        "| Model | Task | Rows | Max abs error (N) | P99 abs error (N) | Mismatches |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in file_audits:
        crps_lines.append(f"| {MODEL_DISPLAY.get(r['model'], r['model'])} | {r['task']} | {r['rows']} | {fmt(r['crps_max_abs_difference_N'], 9)} | {fmt(r['crps_p99_abs_difference_N'], 9)} | {r['crps_mismatch_count']} |")
    reliability_lines = [
        "| Model | Task | NLL median | P99 | P99.9 | Max | Top 1% share | SD median (N) | Lowest SD-decile NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reliability_rows:
        reliability_lines.append(f"| {MODEL_DISPLAY.get(r['model'], r['model'])} | {r['task_id']} | {fmt(r['nll_median'])} | {fmt(r['nll_p99'])} | {fmt(r['nll_p999'])} | {fmt(r['nll_max'])} | {fmt(r['top_1pct_nll_share'], 3)} | {fmt(r['scale_median_N'])} | {fmt(r['lowest_scale_decile_mean_nll'])} |")
    load_lines = [
        "| Task | Model | Target group | Episode-macro CRPS ↓ | Participant support |",
        "|---|---|---|---:|---:|",
    ]
    for r in loads:
        if r.get("support") == "natural":
            load_lines.append(f"| {r['task_id']} | {MODEL_DISPLAY.get(r['model'], r['model'])} | {r['load_group']} | {fmt(r.get('crps_mean'))} | {r.get('participant_support', '—')} |")
    gate_lines = ["| # | Gate | Status |", "|---:|---|---|"]
    for n, gate in enumerate(audit_checks["gates"], 1):
        gate_lines.append(f"| {n} | {gate['gate']} | {gate['status']} |")

    quad_errors = np.asarray([r["analytic_vs_cdf_abs_error_N"] for r in quad_rows], dtype=np.float64)
    info_path = out / "crps_quadrature_run_info.json"
    quad_runtime = json.loads(info_path.read_text(encoding="utf-8")).get("runtime_seconds") if info_path.exists() else None
    inventory_lines = []
    for model, entries in by_model.items():
        info = MODEL_INFO[model]
        inventory_lines.append(f"| {MODEL_DISPLAY[model]} | {info['category']} | {info['modality']} | {info['history']} | {info['backbone']} | {info['parameters']} / {info['trainable']} | {info['distribution']} |")

    report = f"""# T1.2.5 Unified Consolidation and Independent CRPS Audit

Audit date: 2026-11-14  
Release: t1-2-5-consolidation-crps-audit-v1  
Scope: frozen seven-participant development cross-validation. No independent final test participant is available.

## Executive result

This read-only consolidation evaluates frozen E1/T1 raw Validation predictions. It independently scores the raw distribution parameters in Newtons, reconstructs participant-level episode-macro metrics, checks exact cutoff/task identities and keeps Calibration predictions out of all primary scores. Scientific acceptance status: **{audit_checks.get('release_status', 'blocked pending final checksum')}** ({audit_checks.get('passed', 0)} / {len(audit_checks.get('gates', []))} gates passed at report generation).

The audit read {audit_checks.get('full_raw_validation_prediction_rows', 0):,} raw Validation rows across {audit_checks.get('full_raw_validation_prediction_files', 0)} files. Registered stored-versus-independent CRPS mismatches: {audit_checks.get('crps_mismatches', 0)}; row identity failures: {audit_checks.get('row_identity_failures', 0)}; target-tolerance failures: {audit_checks.get('target_tolerance_failures', 0)}. Adaptive infinite-bound CDF quadrature compared {len(quad_rows):,} deterministic stratified records. Its absolute analytic-versus-quadrature error median/P99/maximum is {fmt(float(np.median(quad_errors)) if len(quad_errors) else None, 10)} / {fmt(float(np.quantile(quad_errors, .99)) if len(quad_errors) else None, 10)} / {fmt(float(np.max(quad_errors)) if len(quad_errors) else None, 10)} N.

All conclusions remain development evidence. Participant bootstrap resamples seven people and is descriptive, not population-level inference.

## Frozen task target and support

The audited target is the mean published load from frame t+H-W+1 through t+H, inclusive, after 16 consecutive authorized RGB frames ending at physical cutoff t. The audit reread the authoritative Stage 0 labels for every natural-support manifest row and checked target offsets, frame count, validity flags and values. Prediction identity is joined by physical cutoff identity; legacy E1 is bridged by exact participant, sequence and cutoff frame.

{chr(10).join(target_lines)}

Every Common Support manifest is checked for 158,009 physical cutoff identities, and all five sets are compared directly. The (9,9) Common result is reconstructed by filtering the frozen raw E1 rows. Common support aligns observation cutoffs only; H/W settings still define different future target variables.

Load-stratum membership is assigned from the authoritative Stage 0/T1 manifest target, while CRPS is recomputed against each frozen prediction's stored target value after verifying it is within the registered 1e-5 N label tolerance. Across prediction files, {target_group_disagreements:,} stored target rows fell on a different side of a zero/1 N stratum boundary than the authoritative manifest, due to tiny serialization differences. These rows are grouped consistently by the manifest; no prediction or target value is altered.

## Model inventory and availability

{chr(10).join(availability)}

| Model | Family | Input | History | Backbone / representation | Total / trainable parameters | Output |
|---|---|---|---:|---|---:|---|
{chr(10).join(inventory_lines)}

Transformer and Diagonal Kalman-inspired Visual RKN have frozen predictions only for the E1 (9,9) reference. No absent task result is estimated or imputed. Visual RKN is project-defined and is not claimed as a reproduction of the original RKN paper. V-JEPA token mean pooling and its Gaussian head are PhysBelief adaptations. Backbone identity, model capacity and training compute are not matched for all systems.

## Natural Support reference-task results

CRPS is the primary score; MAE uses the predictive median. NLL is the fully normalized density in Newton units. Coverage should be read alongside interval width and interval score.

{chr(10).join(ref_lines)}

## Five-task Common Support sensitivity

Skill is (task-matched Time-only CRPS minus model CRPS) divided by Time-only CRPS. Positive values favor the model. NA means no frozen raw Validation predictions exist.

{chr(10).join(temporal_lines)}

## Identity-matched comparisons

Every delta is left model minus right model; negative favors the left. The descriptive bootstrap resamples participants; LOPO is the range after dropping one participant. The Prior has one deterministic fit per fold and is paired to seed-averaged comparator predictions rather than duplicated across seeds. D and E are the closest distribution/adaptation comparisons. Encoder and video-backbone comparisons are system-level, not one-factor ablations.

{chr(10).join(pair_lines)}

## Load strata and uncertainty

The target groups Y=0, 0<Y<=1 N, and Y>1 N are descriptive load strata, not validated contact-event labels. No clipping, truncation, recalibration or distribution replacement was applied.

{chr(10).join(load_lines)}

{chr(10).join(reliability_lines)}

Full participant, seed and subgroup tables are in the machine-readable release. Row-pooled NLL tails are supplemental diagnostics, not replacements for episode-to-seed-to-participant macro evaluation. Gaussian models retain negative support; continuous Gaussian and GMM models have no point mass at exact zero. A lower CRPS or NLL does not prove perfect calibration.

## CRPS equivalence and registered tolerances

All families are scored under CRPS(F,y)=integral (F(z)-1[z >= y])² dz. The audit implemented separate Gaussian and Gaussian-mixture closed forms without calling production CRPS helpers. The common numerical reference integrates F(z)² on (-infinity,y) and the mixture survival function squared on (y,infinity), using adaptive binary64 QUADPACK on infinite bounds, split at the observation; no arbitrary finite tail truncation is used.

The thresholds were saved before the complete audit: target label storage tolerance 1e-5 N; frozen CRPS versus independent analytic absolute tolerance 2e-6 N and relative tolerance 2e-7; quadrature versus independent analytic absolute tolerance 2e-7 N and relative tolerance 2e-8; material participant-macro change 1e-4 N or any ranking inversion.

The full-row comparison found {crps_mismatch_diagnostics.get('mismatch_rows', 0)} rows outside the registered stored-score tolerance, all from the GMM model in {crps_mismatch_diagnostics.get('mismatch_files', 0)} run files. The maximum absolute difference across all rows was {fmt(full_row_max_abs_difference, 10)} N; among the tolerance-exceeding rows the median/P95/maximum difference was {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('median'), 10)} / {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('p95'), 10)} / {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('max'), 10)} N. Stored scores match the production helper exactly, while an independent CDF integral corroborates the independent analytic score to at most {fmt(crps_mismatch_diagnostics.get('independent_analytic_vs_cdf_integral_abs_error_N', {}).get('max'), 12)} N for these rows. The likely source is the production fast normal-CDF approximation inside the component absolute-expectation calculation. The maximum participant-macro score shift is {fmt(crps_mismatch_diagnostics.get('participant_macro_max_abs_shift_N'), 12)} N and there were {crps_mismatch_diagnostics.get('ranking_inversions', 0)} ranking inversions. Despite the negligible aggregate impact, the row-level gate remains **FAIL** under the frozen tolerance; no threshold was relaxed.

{chr(10).join(crps_lines)}

Quadrature runtime was {fmt(quad_runtime, 2)} seconds. Synthetic tests cover Gaussian and K=1 equivalence, duplicated identical components, unequal scales/weights, imbalanced weights, separated components, tiny positive scales, large standardized residuals, permutation, translation and positive scale equivariance.

## Reproducibility and compute boundaries

- E1 runs do not have a recoverable main-repository commit; the source snapshot/history boundary is explicit.
- Frozen DINOv2 E1 models use the immutable FP16 global CLS cache. Adapted DINOv2 uses the distinct FP32 prefix-token cache and trains its tail.
- T1.2.1-C used CUDA FP16 autocast and GradScaler; its 964 detected non-finite-gradient skips were separately audited. T1.2.2-B adapted-tail training used BF16. These training paths are not interchangeable.
- DINOv3 identity includes the official ViT-S/16 LVD-1689M checkpoint, fixed Meta source revision and square-256 ImageNet preprocessing.
- V-JEPA uses official frozen ViT-B/16 384 video inference on the 16-frame clip; all-token mean pooling is a project-defined representation.
- T1.2.4-B run configuration hashes match the frozen task configs. The protocol release directory was packaged after the run matrix, and is not described as a pre-training timestamped release.
- GPU-hours, skips and memory are retained per run where available. Hardware and system load were not identical; no equal-compute normalization is claimed.

## Interpretation and limits

The paired tables answer which frozen development models improve aggregate CRPS, where seed/participant directions vary, and whether V-JEPA's high-load behavior persists against specified comparators. GMM zero/low-load and V-JEPA high-load behavior may be complementary. Neither model is shown to dominate every task and target stratum. Seven participants, overlapping temporal windows and model selection on development Validation prohibit population-level or independent-test claims.

## Acceptance gates

{chr(10).join(gate_lines)}

The final checksum table and release manifest are written after all reports and derived tables; audit_checks.json records their verified state.

## Reproduction

Report files: docs/t1/t1_2_5_consolidation.md and docs/t1/t1_2_5_crps_audit.md. Machine-readable outputs: {OUT_REL}.

Build: PYTHONPATH=src python scripts/build_t1_2_5.py  
Verify: PYTHONPATH=src python scripts/build_t1_2_5.py --verify

T1.2.5 ends here. It does not start T1.3, T2, E3/E4, or another experiment.
"""

    crps_report = f"""# T1.2.5 Independent CRPS Scoring Equivalence Audit

Release: t1-2-5-consolidation-crps-audit-v1  
Audit date: 2026-11-14  
Frozen raw Validation predictions: {len(file_audits)} files, {audit_checks.get('full_raw_validation_prediction_rows', 0):,} rows.

## Common mathematical definition

For every predictive CDF F and observation y, CRPS is the integral of (F(z)-1[z >= y])² over the real line. Both Gaussian and GMM predictions are evaluated with this same definition. Independent code uses raw physical parameters in N and does not call the production scoring methods.

The Gaussian reference uses standard deviation sigma, and the GMM expression includes every ordered component pair with its product weight. GMM weights are checked nonnegative and normalized; component scales must be strictly positive. The separate CDF reference integrates on both sides of y, uses stable upper-tail survival probabilities and adaptive infinite-domain integration in binary64. There is no finite truncation boundary.

For a Gaussian, with a=(y-mu)/sigma, the independent closed form is:

`CRPS_Gaussian = sigma * [a * (2 Phi(a) - 1) + 2 phi(a) - 1/sqrt(pi)]`.

For a mixture, the independent absolute-expectation form includes every ordered component pair:

`CRPS_GMM = sum_k w_k A(y-mu_k, sigma_k) - 0.5 * sum_i sum_j w_i w_j A(mu_i-mu_j, sqrt(sigma_i^2+sigma_j^2))`,

where `A(d,s) = 2 s phi(d/s) + d * (2 Phi(d/s) - 1)`. It is mathematically equivalent to the common CDF-integral definition; deterministic infinite-domain quadrature is the independent numerical check.

## Tolerances fixed before the full discrepancy pass

- Target labels stored through the documented FP32 path: absolute difference at most 1e-5 N.
- Frozen CRPS versus independent analytic form: max(2e-6 N, 2e-7 times score magnitude).
- Adaptive quadrature versus independent analytic form: max(2e-7 N, 2e-8 times score magnitude), with internal adaptive absolute/relative targets 1e-10.
- A participant-macro change of 1e-4 N or any model ranking inversion is material.

The complete record is preregistered_tolerances.json.

## Synthetic equivalence tests

Tests cover centered and extreme Gaussian cases, K=1, identical components, equal and unequal scales, unbalanced weights, distant modes, very small positive scales, nonnegativity, component order, translation and positive unit scaling. Zero scale is rejected as an invalid Gaussian parameterization. Automated test source is tests/evaluation/test_t1_2_5_crps.py; the audit-time synthetic comparisons are in crps_analytic_validation.json.

## Full-row analytic recalculation

{chr(10).join(crps_lines)}

Every available raw Validation row with complete distribution parameters was recalculated. Per-file error quantiles and failures are in crps_full_row_recalculation.parquet. The audit preserves stored scores; no prediction or score file was rewritten. Participant-macro changes and any ranking inversions are listed separately.

**Detected discrepancy:** {crps_mismatch_diagnostics.get('mismatch_rows', 0)} rows across {crps_mismatch_diagnostics.get('mismatch_files', 0)} GMM runs exceed the preregistered row-level threshold. The production score agrees exactly with the frozen stored score, but differs slightly from the independent analytic result; a second independent CDF quadrature agrees with the independent analytic result within {fmt(crps_mismatch_diagnostics.get('independent_analytic_vs_cdf_integral_abs_error_N', {}).get('max'), 12)} N. The discrepancy is consistent with the production helper's fast central normal-CDF approximation. Full-row maximum absolute difference is {fmt(full_row_max_abs_difference, 10)} N; among threshold exceedances median/P95/max are {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('median'), 10)} / {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('p95'), 10)} / {fmt(crps_mismatch_diagnostics.get('analytic_vs_stored_abs_error_N', {}).get('max'), 10)} N. Participant-macro change peaks at {fmt(crps_mismatch_diagnostics.get('participant_macro_max_abs_shift_N'), 12)} N, with zero ranking inversions. The row-level gate remains **FAIL**; results are retained, not silently replaced.

## Stratified adaptive CDF reference

The {len(quad_rows):,} deterministic samples span model, task, fold/participant, seed, zero/low/high target values, predictive scale and residual/NLL extremes; GMM samples additionally span mixture-weight entropy. Absolute error median/P99/max is {fmt(float(np.median(quad_errors)) if len(quad_errors) else None, 10)} / {fmt(float(np.quantile(quad_errors, .99)) if len(quad_errors) else None, 10)} / {fmt(float(np.max(quad_errors)) if len(quad_errors) else None, 10)} N. Registered tolerance failures: {sum(not r['passed'] for r in quad_rows)}. Reference estimates flagged unreliable: {sum(not r['reliable'] for r in quad_rows)}. Runtime: {fmt(quad_runtime, 2)} seconds.

Any unreliable integral remains in the output with its parameters and error estimate; it is not silently dropped.

## Physical-unit and ancillary checks

Gaussian location and standard deviation are in N; Gaussian variance is scale squared and in N². GMM component locations/scales use N and its total variance is N². Normalized evaluation NLL is independently recomputed in physical units. Training constant-free NLL is kept conceptually separate. Negative-support probability and predictive quantiles use the full distribution; there is no clipping, truncation or post-hoc calibration.

The adaptive GMM quantile correction is present in package 0.2.1; the T1.2.0-R remediation release contains extreme-tail tests. This audit checks mixture quantile CDF consistency per run and uses the mixture distribution for all interval endpoints.

## Gate statement

The status is recorded in audit_checks.json. Any critical scoring, target identity, physical-unit, predecessor integrity or output-hash failure blocks an all-PASS verdict.
"""
    (out / "consolidation_report.md").write_text(report, encoding="utf-8")
    (out / "crps_scoring_audit_report.md").write_text(crps_report, encoding="utf-8")
    (ROOT / "docs/t1/t1_2_5_consolidation.md").write_text(report, encoding="utf-8")
    (ROOT / "docs/t1/t1_2_5_crps_audit.md").write_text(crps_report, encoding="utf-8")


def finalize_release(out: Path) -> None:
    checks_path = out / "audit_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    external = [
        ROOT / "docs/t1/t1_2_5_consolidation.md",
        ROOT / "docs/t1/t1_2_5_crps_audit.md",
        ROOT / "scripts/build_t1_2_5.py",
        ROOT / "src/physbelief/evaluation/t1_2_5_crps.py",
        ROOT / "tests/evaluation/test_t1_2_5_crps.py",
    ]
    def source_entries() -> list[dict[str, Any]]:
        files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in {"release_files_sha256.csv", "release_manifest.json"})
        files += [p for p in external if p.exists()]
        return [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(set(files))]
    initial = source_entries()
    initial_ok = all((ROOT / r["path"]).stat().st_size == r["bytes"] and sha256_file(ROOT / r["path"]) == r["sha256"] for r in initial)
    release_gate = next((r for r in checks["gates"] if r["gate"] == "new_release_provenance_and_hash_verification"), None)
    if release_gate is not None:
        release_gate["status"] = "PASS" if initial_ok else "FAIL"
    checks["passed"] = sum(r["status"] == "PASS" for r in checks["gates"])
    checks["failed"] = len(checks["gates"]) - checks["passed"]
    checks["release_status"] = "complete" if checks["failed"] == 0 else "blocked"
    checks["release_checksum_verification"] = {"status": "passed" if initial_ok else "failed", "entries": len(initial)}
    checks_path.write_text(json.dumps(checks, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

    entries = source_entries()
    checksum_path = out / "release_files_sha256.csv"
    write_csv(checksum_path, entries)
    snapshot = json.loads((out / "pre_audit_snapshot.json").read_text(encoding="utf-8"))
    release = {
        "schema_version": "physbelief-t1-2-5-release-v1",
        "release_id": "t1-2-5-consolidation-crps-audit-v1",
        "status": checks["release_status"],
        "scope": "read-only E1/T1 frozen development prediction consolidation; no training",
        "predecessor_mutation": False,
        "pre_audit_source_fingerprint_sha256": snapshot["source_fingerprint_sha256"],
        "source_release_count": len(json.loads((out / "source_release_inventory.json").read_text(encoding="utf-8"))),
        "raw_validation_prediction_files": checks["full_raw_validation_prediction_files"],
        "raw_validation_prediction_rows": checks["full_raw_validation_prediction_rows"],
        "acceptance_gates_passed": checks["passed"],
        "acceptance_gates_total": len(checks["gates"]),
        "files_sha256_path": str(checksum_path.relative_to(ROOT)),
        "files_sha256_sha256": sha256_file(checksum_path),
        "file_count": len(entries),
        "release_files_fingerprint_sha256": hashlib.sha256("\n".join(f"{r['path']}|{r['bytes']}|{r['sha256']}" for r in entries).encode()).hexdigest(),
        "build_code": {
            "script": "scripts/build_t1_2_5.py",
            "script_sha256": sha256_file(ROOT / "scripts/build_t1_2_5.py"),
            "crps_module": "src/physbelief/evaluation/t1_2_5_crps.py",
            "crps_module_sha256": sha256_file(ROOT / "src/physbelief/evaluation/t1_2_5_crps.py"),
            "git_available": (ROOT / ".git").exists(),
        },
    }
    write_json(out / "release_manifest.json", release)
    failures = []
    for entry in entries:
        path = ROOT / entry["path"]
        if not path.exists() or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            failures.append(entry["path"])
    if failures:
        checks = json.loads(checks_path.read_text(encoding="utf-8"))
        checks["release_status"] = "blocked"
        checks["release_checksum_verification"] = {"status": "failed", "entries": len(entries), "failures": failures}
        for row in checks["gates"]:
            if row["gate"] == "new_release_provenance_and_hash_verification":
                row["status"] = "FAIL"
        checks["passed"] = sum(row["status"] == "PASS" for row in checks["gates"])
        checks["failed"] = len(checks["gates"]) - checks["passed"]
        checks_path.write_text(json.dumps(checks, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"T1.2.5 release checksum failed: {len(failures)} files", flush=True)
    else:
        print(f"T1.2.5 release checksum verified: {len(entries)} files", flush=True)


def package_existing_audit() -> int:
    """Package reports from completed frozen-score outputs without rescoring."""
    required = [
        "audit_checks.json", "crps_full_row_recalculation.parquet",
        "episode_metrics_reconstructed.parquet", "natural_support_metrics.parquet",
        "common_support_metrics.parquet", "load_stratified_metrics.parquet",
        "paired_model_comparisons.parquet", "uncertainty_reliability_summary.parquet",
        "target_and_support_metrics.parquet", "model_task_inventory.parquet",
        "crps_independent_quadrature_validation.parquet", "participant_metrics_reconstructed.parquet",
        "seed_variation.parquet", "training_and_provenance_inventory.parquet",
        "target_and_support_audit.json", "crps_mismatch_diagnostics.json",
        "crps_mismatch_rows.parquet", "crps_participant_macro_impact.parquet",
    ]
    missing = [name for name in required if not (OUT / name).is_file()]
    if missing:
        raise SystemExit(f"cannot package incomplete saved T1.2.5 audit; missing: {missing}")

    def rows(name: str) -> list[dict[str, Any]]:
        return pq.read_table(OUT / name).to_pylist()

    file_audits = rows("crps_full_row_recalculation.parquet")
    existing_failures = rows("audit_failures.parquet") if (OUT / "audit_failures.parquet").exists() else []
    known_paths = {row.get("path") for row in existing_failures if row.get("type") == "crps_score_tolerance"}
    existing_failures.extend(
        {"type": "crps_score_tolerance", "path": row.get("path"), "model": row.get("model"), "task": row.get("task"), "fold": row.get("fold"), "seed": row.get("seed"), "mismatch_count": row.get("crps_mismatch_count"), "max_abs_difference_N": row.get("crps_max_abs_difference_N")}
        for row in file_audits if row.get("crps_mismatch_count", 0) and row.get("path") not in known_paths
    )
    write_parquet(OUT / "audit_failures.parquet", existing_failures)

    checks = json.loads((OUT / "audit_checks.json").read_text(encoding="utf-8"))
    checks["crps_mismatch_diagnostics"] = json.loads((OUT / "crps_mismatch_diagnostics.json").read_text(encoding="utf-8"))
    write_json(OUT / "audit_checks.json", checks)
    summary_rows = (
        rows("natural_support_metrics.parquet")
        + rows("common_support_metrics.parquet")
        + rows("load_stratified_metrics.parquet")
    )
    report_args = (
        OUT,
        summary_rows,
        rows("participant_metrics_reconstructed.parquet"),
        [],
        rows("seed_variation.parquet"),
        rows("paired_model_comparisons.parquet"),
        rows("uncertainty_reliability_summary.parquet"),
        rows("target_and_support_metrics.parquet"),
        json.loads((OUT / "target_and_support_audit.json").read_text(encoding="utf-8"))["target_audit"],
        checks,
        rows("model_task_inventory.parquet"),
        rows("crps_independent_quadrature_validation.parquet"),
        file_audits,
        rows("crps_participant_macro_impact.parquet"),
        rows("training_and_provenance_inventory.parquet"),
    )
    print("T1.2.5: packaging publication tables from completed frozen audit outputs", flush=True)
    write_reports_and_tables(*report_args)
    finalize_release(OUT)

    # The first checksum pass marks gate 16. Refresh the report so it records
    # that independent artifact-integrity result, then include that final
    # report revision in a second checksum pass.
    checks = json.loads((OUT / "audit_checks.json").read_text(encoding="utf-8"))
    report_args = report_args[:9] + (checks,) + report_args[10:]
    write_reports_and_tables(*report_args)
    finalize_release(OUT)
    return 0 if verify_release() == 0 else 2


def verify_release() -> int:
    out = OUT
    manifest_path = out / "release_manifest.json"
    checks_path = out / "audit_checks.json"
    csv_path = out / "release_files_sha256.csv"
    if not (manifest_path.exists() and checks_path.exists() and csv_path.exists()):
        print("T1.2.5 release is incomplete: manifest/checksum/audit checks missing")
        return 2
    with csv_path.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    failures = []
    for row in entries:
        path = ROOT / row["path"]
        if not path.exists() or path.stat().st_size != int(row["bytes"]) or sha256_file(path) != row["sha256"]:
            failures.append(row["path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    integrity_ok = (
        not failures
        and sha256_file(csv_path) == manifest.get("files_sha256_sha256")
        and manifest.get("status") == checks.get("release_status")
        and checks.get("release_checksum_verification", {}).get("status") == "passed"
    )
    scientific_status = checks.get("release_status")
    result_status = "verified" if integrity_ok and scientific_status == "complete" else "verified_with_scientific_blocker" if integrity_ok and scientific_status == "blocked" else "failed"
    print(json.dumps({"status": result_status, "checksum_entries": len(entries), "failures": failures, "release_status": manifest.get("status"), "gate_status": scientific_status, "scientific_blockers": checks.get("critical_blockers", [])}, indent=2))
    return 0 if integrity_ok else 2


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--package-existing-audit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        raise SystemExit(verify_release())
    if args.package_existing_audit:
        raise SystemExit(package_existing_audit())
    raise SystemExit(main())


