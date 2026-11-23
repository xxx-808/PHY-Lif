"""Resolve recorded numerical diagnostics and freeze the official E2 protocol."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from physbelief.experiments.e2_benchmark import matrix
from physbelief.experiments.provenance import capture_source_provenance, sha256_file
from physbelief.training.e1_visual import _write_json

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / "artifacts/E2/e2-formal-readiness-v1"
RELEASE = ROOT / "artifacts/E2/e2-reference-trajectory-protocol-v1"
AMP = ROOT / "artifacts/E2/e2-trajectory-integration-v1/models/vjepa21/dev_fold_00/seed_0_integration"
FP32 = READY / "fp32/models/vjepa21/dev_fold_00/seed_0_integration"


def summarize():
    precision = []
    for name, directory in [("amp_fp16", AMP), ("fp32", FP32)]:
        history = json.loads((directory / "training_history.json").read_text())["epochs"]
        result = json.loads((directory / "result.json").read_text())
        conditions, eigenvalues, nll = [], [], []
        for split in ("validation", "calibration"):
            table = pq.read_table(directory / f"{split}_raw.parquet")
            lower = np.zeros((table.num_rows, 9, 9))
            from physbelief.models.trajectory import TRIL
            lower[:, TRIL[0], TRIL[1]] = np.asarray(table["cholesky_lower_N"].to_pylist())
            ev = np.linalg.eigvalsh(lower @ lower.swapaxes(-1, -2))
            eigenvalues.extend(ev[:, 0])
            conditions.extend(ev[:, -1] / ev[:, 0])
            nll.extend(table["joint_nll"].to_pylist())
        precision.append({"precision": name, "result": result, "telemetry": json.loads((directory / "precision.json").read_text()),
            "first_training_loss": history[0]["constant_free_joint_nll"],
            "last_training_loss": history[-1]["constant_free_joint_nll"],
            "condition_median_p99_max": np.quantile(conditions, [.5, .99, 1]).tolist(),
            "minimum_eigenvalue_N2": float(np.min(eigenvalues)),
            "joint_nll_p99_max": np.quantile(nll, [.99, 1]).tolist(),
            "attempted_updates": sum(x["attempted_steps"] for x in history)})
    assert precision[1]["result"]["nonfinite_gradient_skips"] == 0
    assert precision[1]["result"]["optimizer_steps"] == 5850
    _write_json(READY / "precision_comparison.json", {"status": "pass", "runs": precision,
        "selected": "fp32", "reason": "finite gradients with all attempted updates applied, avoids loss scaling; chosen uniformly despite slightly worse ES than AMP",
        "diagnostic_provenance_write_repair": "FP32 training/predictions completed; final cache-audit path reference repaired and record completed without changing numbers"})
    rows, summaries = [], []
    for label, pattern in [("shared_bank", "mc_replica_*.json"), ("physical_cutoff_independent", "independent_replica_*.json")]:
        paths = list(READY.glob(pattern))
        assert len(paths) == (16 if label == "shared_bank" else 8)
        selected = [dict(row, sampling=label) for path in paths for row in json.loads(path.read_text())["rows"]]
        rows.extend(selected)
        for model in ("amp", "fp32"):
            for draws in (256, 1024, 4096):
                scores = [r["episode_macro_energy_score"] for r in selected if r["precision"] == model and r["draws"] == draws]
                summaries.append({"sampling": label, "precision": model, "draws": draws,
                    "replicas": len(scores), "mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
                    "min": float(np.min(scores)), "max": float(np.max(scores))})
    checkpoints = json.loads((READY / "checkpoint_mc_stability.json").read_text())
    assert set(checkpoints["best_epochs"].values()) == {25}
    assert all(r["std"] < .005 for r in summaries if r["sampling"] == "physical_cutoff_independent" and r["draws"] == 1024)
    _write_json(READY / "energy_precision_decision.json", {"status": "pass", "summaries": summaries,
        "selected": {"draws": 1024, "seed": 20261123, "sampling": "physical_cutoff_independent"},
        "reason": "same ES definition; independent physical-cutoff streams remove correlated integration error, 1024 provides a conservative 4x margin over 256 with fold SD below .005 N and unchanged best checkpoint vs 4096",
        "limits": "MC remains approximate; precision assessed on the V-JEPA fold00 diagnostics, not a proof for every future model",
        "checkpoint_best_epochs": checkpoints["best_epochs"],
        "last_five_epoch_improvement_N": checkpoints["rows"][-5]["energy_1024"] - checkpoints["rows"][-1]["energy_1024"],
        "budget_decision": "retain common E1 max25/patience5; ongoing single-fold improvement is reported as budget-limited, no per-model extension"})
    pq.write_table(pa.Table.from_pylist(rows), READY / "mc_precision_replicates.parquet")
    pq.write_table(pa.Table.from_pylist(summaries), READY / "mc_precision_summary.parquet")


def freeze():
    if RELEASE.exists():
        raise FileExistsError(RELEASE)
    summarize()
    config = yaml.safe_load((ROOT / "configs/experiments/e2_trajectory.yaml").read_text())
    config["status"] = "e2_reference_trajectory_protocol_v1_frozen"
    config["training"]["precision_mode"] = "fp32"
    config["training"]["numerical_precision"] = {"cuda_features": "float32_no_autocast",
        "gaussian_loss": "float32_outside_autocast", "target_metrics": "float64",
        "grad_scaler": "disabled", "tf32": "disabled", "float32_matmul_precision": "highest"}
    config["evaluation"]["energy"]["draws"] = 1024
    config["evaluation"]["energy"]["sampling"] = "physical_cutoff_independent"
    config["evaluation"]["energy"]["random_stream"] = "PCG64(SHA256(seed:physical_cutoff_id)[:16] as little-endian uint128)"
    config["run"] = {"seeds": [0, 1, 2], "artifact_root": "artifacts/E2/e2-reference-trajectory-v1",
        "formal_training_allowed": True, "protocol_frozen_before_training": True,
        "provenance_schema": "physbelief-run-provenance-v2",
        "cache_reuse_audit_path": "artifacts/E2/e2-trajectory-integration-v1/engineering/e1_cache_reuse_audit.json"}
    path = ROOT / "configs/experiments/e2_formal.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    RELEASE.mkdir(parents=True)
    from physbelief.experiments.protocols import load_experiment_protocol
    protocol = load_experiment_protocol(path)
    models = list(yaml.safe_load((ROOT / config["input"]["model_registry"]).read_text())) + ["time_only", "prior"]
    _write_json(RELEASE / "matrix.json", {"expected_runs": 196, "runs": matrix(models)})
    source = capture_source_provenance(ROOT)
    _write_json(RELEASE / "source_provenance.json", source)
    inputs = [ROOT / "artifacts/E2/e2-trajectory-targets-v1/release_manifest.json",
              ROOT / config["input"]["task_manifest"], ROOT / "02_benchmark_samples/splits.json",
              ROOT / "02_benchmark_samples/forecast_manifest.parquet",
              ROOT / config["input"]["model_registry"], ROOT / config["run"]["cache_reuse_audit_path"]]
    items = [path, *inputs, READY / "precision_comparison.json", READY / "energy_precision_decision.json",
             READY / "diagnostic_plan.json", READY / "checkpoint_mc_stability.json",
             RELEASE / "matrix.json", RELEASE / "source_provenance.json",
             ROOT / "scripts/freeze_e2_protocol.py", ROOT / "scripts/check_e2_formal_readiness.py"]
    items.extend([READY / "regression_tests.xml", AMP / "run.json", AMP / "best.pt",
                  AMP / "validation_raw.parquet", FP32 / "run.json", FP32 / "best.pt",
                  FP32 / "validation_raw.parquet", READY / "fp32_comparison.yaml"])
    items.extend(sorted((FP32 / "diagnostic_epochs").glob("*.pt")))
    _write_json(RELEASE / "release_manifest.json", {"frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": protocol.status, "configuration_hash": protocol.config_hash,
        "source_snapshot_hash": source["snapshot_hash"], "expected_runs": 196,
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in items]})
    print(json.dumps({"frozen": protocol.status, "configuration_hash": protocol.config_hash,
                      "source_snapshot_hash": source["snapshot_hash"]}), flush=True)


if __name__ == "__main__":
    freeze()
