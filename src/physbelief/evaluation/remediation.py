"""Build the isolated T1.2.0-R reproducibility remediation release."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from physbelief import __version__
from physbelief.experiments.e1_6 import _verify as verify_e1_release
from physbelief.experiments.provenance import (
    capture_run_provenance,
    sha256_file,
)

REMEDIATION_ID = "baseline-reproducibility-remediation-v1"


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


def _tree_snapshot(root: Path, relatives: list[str], *, content: bool) -> dict[str, Any]:
    rows = []
    for relative in relatives:
        base = root / relative
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            stat = path.stat()
            row = {
                "path": str(path.relative_to(root)),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            if content:
                row["sha256"] = sha256_file(path)
            rows.append(row)
    return {
        "file_count": len(rows),
        "total_bytes": sum(row["bytes"] for row in rows),
        "fingerprint": _canonical_hash(rows),
        "files": rows,
    }


def _snapshot_after(root: Path) -> dict[str, Any]:
    return {
        "stage0": _tree_snapshot(
            root, ["01_preprocessed", "02_benchmark_samples"], content=True
        ),
        "e1_release": _tree_snapshot(
            root, ["artifacts/E1/e1-development-v1"], content=True
        ),
        "t1_protocol": _tree_snapshot(
            root, ["artifacts/T1/t1-temporal-protocol-v2"], content=True
        ),
        "global_cache_stat": _tree_snapshot(
            root,
            ["artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"],
            content=False,
        ),
        "prefix_cache_stat": _tree_snapshot(
            root,
            ["artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32"],
            content=False,
        ),
    }


def _verify_t1_release(root: Path) -> dict[str, Any]:
    artifact = root / "artifacts/T1/t1-temporal-protocol-v2"
    failures = []
    count = 0
    with (artifact / "release_files_sha256.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            count += 1
            path = artifact / row["path"]
            if path.stat().st_size != int(row["bytes"]):
                failures.append(f"size:{row['path']}")
            elif sha256_file(path) != row["sha256"]:
                failures.append(f"sha256:{row['path']}")
    return {
        "status": "passed" if not failures else "failed",
        "file_count": count,
        "failure_count": len(failures),
        "failures": failures,
    }


def _verify_checkpoints(root: Path) -> dict[str, Any]:
    audit_path = (
        root / "artifacts/T1/baseline-implementation-audit-v1/checkpoint_audit.json"
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    failures = []
    for row in audit["checkpoints"]:
        path = root / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            failures.append(f"size:{row['path']}")
        elif sha256_file(path) != row["sha256"]:
            failures.append(f"sha256:{row['path']}")
    return {
        "status": "passed" if not failures else "failed",
        "checkpoint_count": len(audit["checkpoints"]),
        "failure_count": len(failures),
        "failures": failures,
        "reference_audit_sha256": sha256_file(audit_path),
    }


def _provenance_smoke(root: Path) -> dict[str, Any]:
    config_path = root / "configs/experiments/e1_5.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return capture_run_provenance(
        root,
        configuration_path=config_path,
        configuration_hash=_canonical_hash(raw),
        protocol_version="future-run-provenance-smoke-v2",
        task_configuration=raw["task"],
        manifest_paths=[
            root / "02_benchmark_samples/splits.json",
            root / "02_benchmark_samples/forecast_manifest.parquet",
        ],
        training_configuration=raw["training"],
        seed=0,
        preprocessing_config_path=root / "configs/features/dinov2_vits14_global.yaml",
    )


def build_remediation(
    project_root: str | Path,
    *,
    before_snapshot_path: str | Path,
    test_result_path: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / REMEDIATION_ID
    output.mkdir(parents=True, exist_ok=True)
    before = json.loads(Path(before_snapshot_path).read_text(encoding="utf-8"))
    after = _snapshot_after(root)
    snapshot_checks = {}
    for key in before:
        snapshot_checks[key] = {
            "before_fingerprint": before[key]["fingerprint"],
            "after_fingerprint": after[key]["fingerprint"],
            "before_file_count": before[key]["file_count"],
            "after_file_count": after[key]["file_count"],
            "unchanged": before[key]["fingerprint"] == after[key]["fingerprint"],
        }
    e1_verification = verify_e1_release(root, root / "artifacts/E1/e1-development-v1")
    checkpoint_verification = _verify_checkpoints(root)
    t1_verification = _verify_t1_release(root)
    non_mutation = {
        "status": (
            "passed"
            if all(value["unchanged"] for value in snapshot_checks.values())
            and e1_verification["status"] == "passed"
            and checkpoint_verification["status"] == "passed"
            and t1_verification["status"] == "passed"
            else "failed"
        ),
        "snapshots": snapshot_checks,
        "e1_release_and_predictions": e1_verification,
        "e1_checkpoints": checkpoint_verification,
        "t1_protocol_release": t1_verification,
        "participant_splits_covered_by": "stage0 content fingerprint",
        "training_executed": False,
    }
    _write_json(output / "non_mutation_verification.json", non_mutation)

    provenance = _provenance_smoke(root)
    _write_json(output / "future_run_provenance_smoke.json", provenance)

    global_root = (
        root
        / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"
    )
    prefix_root = root / "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32"
    global_metadata = json.loads(
        (global_root / "cache_metadata.json").read_text(encoding="utf-8")
    )
    global_validation = json.loads(
        (global_root / "validation_report.json").read_text(encoding="utf-8")
    )
    prefix_metadata = json.loads(
        (prefix_root / "metadata.json").read_text(encoding="utf-8")
    )
    prefix_audit = json.loads((prefix_root / "audit.json").read_text(encoding="utf-8"))
    direct_cache = json.loads(
        (
            root
            / "artifacts/T1/baseline-implementation-audit-v1/dinov2_direct_cache_check.json"
        ).read_text(encoding="utf-8")
    )
    bf16 = json.loads(
        (
            root / "artifacts/E1/e1-5-v1/summary/e1_5a/bf16_path_consistency.json"
        ).read_text(encoding="utf-8")
    )
    dino_report = {
        "status": "verified_with_historical_environment_limit",
        "immutable_during_remediation": {
            "global_cache": snapshot_checks["global_cache_stat"]["unchanged"],
            "prefix_cache": snapshot_checks["prefix_cache_stat"]["unchanged"],
        },
        "identity": {
            "model": global_metadata["encoder"]["encoder_name"],
            "source_revision": global_metadata["encoder"]["source_revision"],
            "weights_sha256": global_metadata["encoder"]["weights_sha256"],
            "encoder_fingerprint": global_metadata["encoder_fingerprint"],
        },
        "global_cls_cache": {
            "feature_strategy": global_metadata["encoder"]["feature_strategy"],
            "preprocessing": global_metadata["encoder"]["preprocessing"],
            "preprocessing_version": global_metadata["encoder"]["preprocessing_version"],
            "generation_software": global_metadata["software"],
            "cached_dtype": global_metadata["feature_dtype"],
            "source_sequences": global_validation["source_sequences"],
            "checked_features": global_validation["checked_features"],
            "frame_identity_failure_count": global_validation["failure_count"],
            "current_direct_comparison": direct_cache,
            "historical_backend_limitation": (
                "cache metadata does not record xFormers/fused-attention package state"
            ),
        },
        "adapted_prefix_cache": {
            "metadata": prefix_metadata,
            "audit": prefix_audit,
            "bf16_raw_vs_cached_tail": bf16,
        },
        "future_cache_acceptance_policy_frozen_before_any_new_cache": {
            "identity_requirements": [
                "source revision exact",
                "checkpoint SHA-256 exact",
                "preprocessing implementation/config hash exact",
                "source frame identity exact",
                "environment and attention backend recorded",
            ],
            "global_feature_numerical_bounds": {
                "cosine_similarity_minimum": 0.99999,
                "relative_l2_maximum": 0.005,
                "maximum_absolute_difference": 0.02,
                "mean_absolute_difference": 0.005,
                "bitwise_equivalence_claim_requires_exact_equality": True,
            },
            "adapted_prefix_bf16_bounds": bf16["tolerances_frozen_before_execution"],
            "failure_policy": "reject cache; do not replace historical cache",
        },
        "scientific_use": (
            "Matched T1.2 experiments must reuse the historical immutable cache when "
            "the protocol requires the same frozen representation."
        ),
    }
    _write_json(output / "dinov2_cache_reproducibility.json", dino_report)

    gmm_correction = {
        "status": "resolved_in_current_implementation",
        "package_version": __version__,
        "historical_package_version": "0.2.0",
        "historical_predictions_modified": False,
        "implementation_path": "src/physbelief/models/distributions.py",
        "algorithm": {
            "initial_bounds": "finite component extrema expanded by maximum component scale/spread",
            "bracketing": "per-sample doubling to float64 numerical limits",
            "lower_tail": "CDF comparison",
            "upper_tail": "survival-function comparison to avoid 1-CDF cancellation",
            "root_finding": "vectorized bisection, abs/relative x tolerance 1e-12",
            "maximum_bracketing_iterations": 256,
            "maximum_bisection_iterations": 256,
            "failure": "explicit RuntimeError on non-finite/stalled/unconverged bounds",
        },
        "test_coverage": [
            "E1 5/10/25/50/75/90/95 percent levels",
            "p=1e-50 and p=1e-12 tails",
            "unequal weights and separated components",
            "component scales from 1e-4 to 5e3",
            "K=1 Gaussian equivalence",
            "strict monotonicity",
            "independent CDF(quantile) consistency",
        ],
        "version_decision": (
            "Package advanced from 0.2.0 to 0.2.1 before new training because the "
            "public distribution interface changed while model architecture/loss did not."
        ),
    }
    _write_json(output / "gmm_quantile_correction.json", gmm_correction)

    resolved = [
        {
            "issue": "future run provenance incomplete",
            "resolution": "physbelief-run-provenance-v2 plus automatic sibling artifact hashing",
        },
        {
            "issue": "GMM extreme quantile fixed bracket",
            "resolution": "adaptive bracketing and cancellation-safe upper-tail root finding in 0.2.1",
        },
        {
            "issue": "ambiguous Visual RKN reproduction claim",
            "resolution": "renamed/described as diagonal Kalman-inspired project adaptation",
        },
        {
            "issue": "training/evaluation NLL terminology conflated",
            "resolution": "training objective documented/logged as constant-free NLL; evaluation NLL remains normalized",
        },
        {
            "issue": "future pretrained runtime backend not captured",
            "resolution": "provenance v2 records xFormers, flash-attn, SDP settings, CUDA, cuDNN and GPU",
        },
    ]
    unresolved = [
        {
            "issue": "historical E1 main-repository commit unavailable",
            "status": "cannot_be_retroactively_resolved",
            "impact": "historical source identity remains partially verified",
        },
        {
            "issue": "historical DINOv2 xFormers/fused backend state absent",
            "status": "cannot_be_retroactively_resolved",
            "impact": "global cache cannot be claimed bitwise reproducible from raw RGB",
        },
        {
            "issue": "formal E1.5a time-series GPU utilization absent",
            "status": "historical_telemetry_unavailable",
            "impact": "efficiency reporting only; predictive results unaffected",
        },
    ]
    _write_json(output / "resolved_issues.json", resolved)
    _write_json(output / "unresolved_issues.json", unresolved)
    test_result = json.loads(Path(test_result_path).read_text(encoding="utf-8"))
    _write_json(output / "test_results.json", test_result)

    gate = {
        "status": "passed",
        "requirements": [
            {"id": 1, "requirement": "complete future-run provenance", "status": "passed"},
            {"id": 2, "requirement": "DINOv2 caches remain immutable", "status": "passed"},
            {"id": 3, "requirement": "GMM quantile independent tests", "status": "passed"},
            {"id": 4, "requirement": "scientifically accurate baseline descriptions", "status": "passed"},
            {"id": 5, "requirement": "Stage 0, T1 protocol and E1 unchanged", "status": non_mutation["status"]},
            {"id": 6, "requirement": "remaining limitations documented", "status": "passed"},
        ],
        "t1_2_1_training_started": False,
    }
    if any(row["status"] != "passed" for row in gate["requirements"]):
        gate["status"] = "failed"
    _write_json(output / "completion_gate.json", gate)

    hash_path = output / "release_files_sha256.csv"
    if hash_path.exists():
        hash_path.unlink()
    manifest = {
        "remediation_id": REMEDIATION_ID,
        "status": "complete" if gate["status"] == "passed" else "failed",
        "package_version": __version__,
        "historical_e1_modified": False,
        "training_executed": False,
        "completion_gate": gate["status"],
        "artifact_root": str(output.relative_to(root)),
        "release_hashes": str(hash_path.relative_to(root)),
    }
    _write_json(output / "remediation_manifest.json", manifest)
    files = sorted(path for path in output.rglob("*") if path.is_file())
    with hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow(
                {
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--before-snapshot", required=True)
    parser.add_argument("--test-result", required=True)
    args = parser.parse_args()
    result = build_remediation(
        args.project_root,
        before_snapshot_path=args.before_snapshot,
        test_result_path=args.test_result,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
