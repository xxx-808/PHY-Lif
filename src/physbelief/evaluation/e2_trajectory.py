"""Read-only independent reconstruction of the E2 integration predictions and metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.data.dataset import Stage0Dataset
from physbelief.data.e2_trajectory import TARGET_ROOT, TrajectoryTargets
from physbelief.evaluation.trajectory import METRICS, aggregate
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models.trajectory import TRIL
from physbelief.training.e1_visual import _write_json
from physbelief.training.e2_trajectory import make_evaluator


def audit_run(root, directory, protocol):
    root, directory = Path(root), Path(directory)
    record = json.loads((directory / "run.json").read_text())
    artifacts = record["reproducibility"]["artifacts"]
    # Reuse the production artifact verifier; evaluate never rewrites the source Run.
    from physbelief.evaluation.t1_nonvisual import _verify_run_artifacts
    failures = _verify_run_artifacts(root, directory)
    if failures:
        raise ValueError(f"run artifact hash failures: {failures}")
    if record["reproducibility"]["configuration"]["canonical_hash"] != protocol.config_hash:
        raise ValueError("configuration changed since integration training")
    target_store = TrajectoryTargets(root / TARGET_ROOT)
    evaluator = make_evaluator(protocol)
    scores, tables = {}, {}
    for split in ("validation", "calibration"):
        table = pq.read_table(directory / f"{split}_raw.parquet")
        frame = table.to_pandas()
        expected = Stage0Dataset(root, root).for_fold(record["participant_fold"]).forecast_samples(split)
        if table["sample_id"].to_pylist() != expected["sample_id"].to_pylist():
            raise ValueError("prediction/manifest sample IDs or order differ")
        for key in ("participant", "sequence", "fold_id", "split", "cutoff_frame",
                    "history_start_frame", "history_end_frame", "target_start_frame", "target_end_frame"):
            if table[key].to_pylist() != expected[key].to_pylist():
                raise ValueError(f"prediction identity changed: {key}")
        if set(frame["model_fold_id"]) != {record["participant_fold"]} or frame["calibrated"].any():
            raise ValueError("invalid fold provenance or recalibration")
        authoritative = target_store.join(expected)
        y = np.asarray(table["target_trajectory_N"].to_pylist())
        if not np.array_equal(y, authoritative):
            raise ValueError("trajectory labels changed or lost precision")
        mu = np.asarray(table["mean_trajectory_N"].to_pylist())
        lower = np.zeros((len(mu), 9, 9), dtype=np.float64)
        lower[:, TRIL[0], TRIL[1]] = np.asarray(table["cholesky_lower_N"].to_pylist())
        values = evaluator.score(mu, lower, y, table["physical_cutoff_id"].to_pylist())
        errors = {key: float(np.max(np.abs(frame[key].to_numpy() - values[key]))) for key in METRICS}
        if any(value > 1e-10 for value in errors.values()):
            raise ValueError(f"stored scores differ: {errors}")
        covariance = lower @ np.swapaxes(lower, -1, -2)
        # Independent normalized Gaussian oracle (separate torch implementation).
        import torch
        oracle = torch.distributions.MultivariateNormal(torch.from_numpy(mu),
            scale_tril=torch.from_numpy(lower)).log_prob(torch.from_numpy(y))
        nll_error = float(np.max(np.abs(values["joint_nll"] + oracle.numpy())))
        if nll_error > 1e-8:
            raise ValueError("independent joint NLL oracle failed")
        scores[split] = {"rows": len(mu), "maximum_score_errors": errors,
                        "independent_joint_nll_max_error": nll_error,
                        "minimum_covariance_eigenvalue_N2": float(np.linalg.eigvalsh(covariance).min()),
                        "identity_failures": 0}
        tables[split] = frame
    summary = aggregate(tables["validation"])
    return {"status": "pass", "integration_only": True, "artifact_hashes": artifacts,
            "splits": scores, "calibration_rows_in_primary": 0}, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/experiments/e2_trajectory.yaml")
    parser.add_argument("--run-dir", default="artifacts/E2/e2-trajectory-integration-v1/models/vjepa21/dev_fold_00/seed_0_integration")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(root / args.config)
    result, summaries = audit_run(root, root / args.run_dir, protocol)
    output = root / protocol.run["artifact_root"] / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in summaries.items():
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), output / f"{name}_metrics.parquet")
    _write_json(output / "integration_evaluation_audit.json", result)
    _write_json(output / "release_manifest.json", {"integration_only": True, "files": [
        {"path": path.name, "sha256": sha256_file(path)}
        for path in sorted(output.iterdir()) if path.name != "release_manifest.json"]})
    print(json.dumps({"status": result["status"], "splits": result["splits"]}), flush=True)


if __name__ == "__main__":
    main()
