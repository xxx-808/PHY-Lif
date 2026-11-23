"""Independent full-row audit and participant-macro release of formal E2 predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.special import ndtr

from physbelief.data.common import stable_id
from physbelief.data.dataset import Stage0Dataset
from physbelief.data.e2_trajectory import TARGET_ROOT, TrajectoryTargets
from physbelief.evaluation.t1_nonvisual import _verify_run_artifacts
from physbelief.evaluation.trajectory import METRICS
from physbelief.experiments.e2_benchmark import PROTOCOL_RELEASE, matrix, verify_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.models.trajectory import TRIL, TrajectoryStandardizer
from physbelief.training.e1_visual import _write_json
from physbelief.training.e2_trajectory import make_head
from physbelief.training.trajectory_data import feature_store, registry, time_feature_provider

RELEASE = "artifacts/E2/e2-reference-trajectory-release-v1"
DISPLAY = {"prior": "Gaussian Prior", "time_only": "Causal Time-only",
    "resnet50": "ResNet-50 Static", "dinov2": "DINOv2 Static", "r2plus1d18": "R(2+1)D-18",
    "tsm_resnet50": "TSM-ResNet50", "slowfast_r50": "SlowFast R50", "mvit_v2_s": "MViT v2-S",
    "videomae": "VideoMAE ViT-B", "vjepa21": "V-JEPA 2.1"}


def independent_scores(mean, lower, y, keys, *, draws=1024, seed=20261123):
    """Independent NumPy/SciPy/Torch oracle; never calls production score helpers."""
    result = {k: [] for k in METRICS}
    i, j = np.triu_indices(9, 1)
    w = 1 / (j - i)
    for start in range(0, len(mean), 128):
        mu, chol, target = [x[start:start + 128] for x in (mean, lower, y)]
        z = np.empty((2, len(mu), draws, 9))
        for row, key in enumerate(keys[start:start + len(mu)]):
            entropy = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:16], "little")
            z[:, row] = np.random.Generator(np.random.PCG64(entropy)).standard_normal((2, draws, 9))
        x = mu[:, None] + np.matmul(z[0], chol.swapaxes(-1, -2))
        xp = mu[:, None] + np.matmul(z[1], chol.swapaxes(-1, -2))
        es = np.sqrt(np.square(x - target[:, None]).sum(-1)).mean(-1)
        es -= .5 * np.sqrt(np.square(x - xp).sum(-1)).mean(-1)
        result["energy_score"].extend(es)
        std = np.sqrt(np.square(chol).sum(-1))
        t = (target - mu) / std
        crps = std * (t * (2 * ndtr(t) - 1) + 2 * np.exp(-t*t/2) / np.sqrt(2*np.pi) - 1/np.sqrt(np.pi))
        result["mean_frame_crps"].extend(crps.mean(1))
        result["mean_frame_median_mae"].extend(np.abs(target - mu).mean(1))
        delta = mu[:, i] - mu[:, j]
        sigma = np.sqrt(np.square(chol[:, i] - chol[:, j]).sum(-1))
        d = delta / sigma
        expected = 2 * sigma * np.exp(-d*d/2) / np.sqrt(2*np.pi) + delta * (2*ndtr(d)-1)
        vs = (w * np.square(np.abs(target[:, i] - target[:, j]) - expected)).sum(1) / w.sum()
        result["variogram_score"].extend(vs)
        distribution = torch.distributions.MultivariateNormal(torch.from_numpy(mu), scale_tril=torch.from_numpy(chol))
        result["joint_nll"].extend(-distribution.log_prob(torch.from_numpy(target)).numpy())
    values = {k: np.asarray(v) for k, v in result.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("independent score contains nonfinite values")
    return values


def audit_model(root, model, device):
    protocol = verify_protocol(root)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = root / RELEASE / "model_audits" / model
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((root / PROTOCOL_RELEASE / "release_manifest.json").read_text())["source_snapshot_hash"]
    target_store = TrajectoryTargets(root / TARGET_ROOT)
    entry = registry(root, protocol).get(model)
    store = feature_store(root, entry) if entry else None
    stage0 = Stage0Dataset(root, root)
    run_rows, episode_rows, audits, prediction_index = [], [], [], []
    for name, fold, seed in matrix([model]):
        directory = root / protocol.run["artifact_root"] / "models" / name / fold / f"seed_{seed}"
        failures = _verify_run_artifacts(root, directory)
        if failures:
            raise ValueError(f"artifact failure: {directory}: {failures}")
        run = json.loads((directory / "run.json").read_text())
        res = json.loads((directory / "result.json").read_text())
        if (res["integration_only"] or not res["official_benchmark_result"] or res["status"] != "pass"
                or run["reproducibility"]["source"]["snapshot_hash"] != source
                or run["reproducibility"]["configuration"]["canonical_hash"] != protocol.config_hash
                or res["calibration_used_for_fitting_or_selection"]):
            raise ValueError("formal Run provenance/selection mismatch")
        checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location=device)
        normalizer = TrajectoryStandardizer(**checkpoint["target_standardizer"])
        train = stage0.for_fold(fold).forecast_samples("train")
        train_y = target_store.join(train)
        np.testing.assert_allclose(normalizer.mean_N, train_y.mean(0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(normalizer.scale_N, train_y.std(0), rtol=0, atol=1e-12)
        if model == "prior":
            # Independent weighted population moments: one total weight per episode.
            episode_ids = [f"{r['participant']}/{r['sequence']}" for r in train.to_pylist()]
            _, group, counts = np.unique(episode_ids, return_inverse=True, return_counts=True)
            weights = 1.0 / (len(counts) * counts[group])
            prior_mean = (weights[:, None] * train_y).sum(0)
            centered = train_y - prior_mean
            prior_cov = (centered * weights[:, None]).T @ centered
            jitter = protocol.model["prior_covariance_floor"] * max(float(np.trace(prior_cov) / 9), 1.)
            prior_cov += np.eye(9) * jitter
            cp_mean = checkpoint["prior_mean_N"].cpu().numpy()
            cp_lower = checkpoint["prior_lower_N"].cpu().numpy()
            np.testing.assert_allclose(cp_mean, prior_mean, atol=1e-11, rtol=1e-12)
            np.testing.assert_allclose(cp_lower @ cp_lower.T, prior_cov, atol=1e-10, rtol=1e-12)
        if model != "prior":
            network = make_head(protocol, entry["dimension"] if entry else 8, time_only=model == "time_only").to(device)
            network.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if not all(torch.isfinite(x).all() for x in network.state_dict().values()):
                raise ValueError("nonfinite checkpoint parameter")
            precision = json.loads((directory / "precision.json").read_text())
            if precision["scaler_enabled"] or precision["autocast_dtype"] != "float32" or res["nonfinite_gradient_skips"]:
                raise ValueError("neural Run violates common FP32 protocol")
            network.eval()
        file_audits = []
        for split in ("validation", "calibration"):
            path = directory / f"{split}_raw.parquet"
            table = pq.read_table(path)
            expected = stage0.for_fold(fold).forecast_samples(split)
            for key in ("sample_id", "participant", "sequence", "fold_id", "split", "cutoff_frame",
                        "history_start_frame", "history_end_frame", "target_start_frame", "target_end_frame", "target_force_N"):
                if table[key].to_pylist() != expected[key].to_pylist():
                    raise ValueError(f"identity mismatch: {path}: {key}")
            if (table["calibrated"].to_pylist() != [False] * len(table)
                    or set(table["support"].to_pylist()) != {"natural"}
                    or set(table["task_id"].to_pylist()) != {"ref_h09_w09_trajectory"}
                    or set(table["model_fold_id"].to_pylist()) != {fold}
                    or set(table["model"].to_pylist()) != {model}
                    or set(table["seed"].to_pylist()) != {seed}):
                raise ValueError("prediction model/fold/split provenance mismatch")
            physical = [stable_id("e2-trajectory-v1", r["participant"], r["sequence"], r["cutoff_frame"])
                        for r in expected.to_pylist()]
            if table["physical_cutoff_id"].to_pylist() != physical or len(set(physical)) != len(physical):
                raise ValueError("physical cutoff identity mismatch")
            y = np.asarray(table["target_trajectory_N"].to_pylist())
            if not np.array_equal(y, target_store.join(expected)):
                raise ValueError("trajectory target changed")
            mu = np.asarray(table["mean_trajectory_N"].to_pylist())
            lower = np.zeros((len(mu), 9, 9))
            lower[:, TRIL[0], TRIL[1]] = np.asarray(table["cholesky_lower_N"].to_pylist())
            if not np.isfinite(mu).all() or not np.isfinite(lower).all() or (np.diagonal(lower, axis1=1, axis2=2) <= 0).any():
                raise ValueError("invalid distribution")
            covariance = lower @ lower.swapaxes(-1, -2)
            np.linalg.cholesky(covariance)
            values = independent_scores(mu, lower, y, table["physical_cutoff_id"].to_pylist(),
                draws=protocol.evaluation["energy"]["draws"], seed=protocol.evaluation["energy"]["seed"])
            errors = {k: float(np.abs(np.asarray(table[k]) - values[k]).max()) for k in METRICS}
            if any(v > (2e-7 if k == "joint_nll" else 2e-8) for k, v in errors.items()):
                raise ValueError(f"stored score outside frozen tolerance: {path}: {errors}")
            prediction_index.append({"model": model, "fold": fold, "seed": seed, "split": split,
                "path": str(path.relative_to(root)), "rows": len(table), "sha256": sha256_file(path)})
            if split == "validation":
                # Recover first full inference batch, preserving E1 batch size.
                batch = int(run["model_configuration"]["effective_training"]["batch_size"])
                samples = expected.slice(0, min(batch, len(expected))).to_pylist()
                if model == "prior":
                    pm = checkpoint["prior_mean_N"].cpu().numpy()
                    pl = checkpoint["prior_lower_N"].cpu().numpy()
                    np.testing.assert_allclose(mu, np.broadcast_to(pm, mu.shape), atol=0, rtol=0)
                    np.testing.assert_allclose(lower, np.broadcast_to(pl, lower.shape), atol=0, rtol=0)
                    inference_error = 0.0
                else:
                    if entry:
                        x = np.stack([store.history(r["participant"], r["sequence"], r["history_start_frame"],
                                                   r["history_end_frame"])[-1] for r in samples])
                    else:
                        provider = time_feature_provider(root, protocol)
                        normal = {k: np.asarray(v) for k, v in checkpoint["time_normalizer"].items()}
                        x, _ = provider._time_features(expected.slice(0, len(samples)), normal)
                    with torch.inference_mode():
                        pred_mu, pred_l = network(torch.as_tensor(x, device=device, dtype=torch.float32))
                    a, b = normalizer.inverse_distribution(pred_mu.cpu().numpy(), pred_l.cpu().numpy())
                    inference_error = float(max(np.abs(a - mu[:len(a)]).max(), np.abs(b - lower[:len(b)]).max()))
                    if inference_error > 1e-4:
                        raise ValueError(f"checkpoint prediction recovery mismatch: {inference_error}")
                frame = pd.DataFrame({"sequence": table["sequence"].to_pylist(), **values})
                episodes = frame.groupby("sequence")[list(METRICS)].mean().reset_index()
                for row in episodes.to_dict("records"):
                    episode_rows.append({"model": model, "fold_id": fold, "seed": seed,
                        "participant": expected["participant"][0].as_py(), **row})
                run_rows.append({"model": model, "fold_id": fold, "seed": seed,
                    "participant": expected["participant"][0].as_py(),
                    **{k: float(episodes[k].mean()) for k in METRICS},
                    "best_epoch": res["best_epoch"], "epochs_completed": res["epochs_completed"],
                    "optimizer_steps": res["optimizer_steps"], "skips": res["nonfinite_gradient_skips"],
                    "stop_reason": res["stop_reason"], "elapsed_seconds": res["elapsed_seconds"],
                    "inference_max_error_N": inference_error})
            ev = np.linalg.eigvalsh(covariance)
            file_audits.append({"split": split, "rows": len(table), "maximum_score_error": errors,
                "minimum_covariance_eigenvalue_N2": float(ev.min()),
                "max_condition_number": float((ev[:, -1] / ev[:, 0]).max()), "identity_failures": 0})
        audits.append({"model": model, "fold": fold, "seed": seed, "status": "pass", "files": file_audits})
        print(json.dumps({"audited": [model, fold, seed]}), flush=True)
    for name, rows in [("run_metrics", run_rows), ("episode_metrics", episode_rows), ("prediction_index", prediction_index)]:
        pq.write_table(pa.Table.from_pylist(rows), output / f"{name}.parquet")
    _write_json(output / "audit.json", {"status": "pass", "runs": audits})


def build(root):
    protocol = verify_protocol(root)
    output = root / RELEASE
    output.mkdir(parents=True, exist_ok=True)
    models = list(registry(root, protocol)) + ["time_only", "prior"]
    expected = set(matrix(models))
    actual = set()
    for path in (root / protocol.run["artifact_root"] / "models").glob("*/*/seed_*/run.json"):
        record = json.loads(path.read_text())
        actual.add((path.parents[2].name, record["participant_fold"], record["seed"]))
    if actual != expected:
        _write_json(output / "completeness.json", {"status": "fail", "missing": sorted(expected-actual),
                                                   "unexpected": sorted(actual-expected)})
        raise RuntimeError("official matrix is incomplete; missing Runs retained in completeness audit")
    pending, running, completed = models.copy(), {}, []
    logs = output / "audit_logs"
    logs.mkdir(exist_ok=True)
    while pending or running:
        for i in range(8):
            if i not in running and pending:
                model = pending.pop(0)
                handle = (logs / f"{model}.log").open("w")
                env = {**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
                child = subprocess.Popen([sys.executable, "-m", "physbelief.evaluation.e2_benchmark", "audit-model",
                    "--model", model, "--device", f"cuda:{i}"], cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT)
                running[i] = (model, child, handle)
        for i, (model, child, handle) in list(running.items()):
            if child.poll() is not None:
                handle.close()
                completed.append({"model": model, "exit_code": child.returncode})
                del running[i]
                print(json.dumps(completed[-1]), flush=True)
        if pending or running:
            time.sleep(2)
    if any(r["exit_code"] for r in completed):
        _write_json(output / "completeness.json", {"status": "fail", "audit_workers": completed})
        raise RuntimeError("independent E2 audit failed; see retained audit logs")
    runs = pd.concat([pq.read_table(output / "model_audits" / m / "run_metrics.parquet").to_pandas() for m in models])
    episodes = pd.concat([pq.read_table(output / "model_audits" / m / "episode_metrics.parquet").to_pandas() for m in models])
    predictions = pd.concat([pq.read_table(output / "model_audits" / m / "prediction_index.parquet").to_pandas() for m in models])
    participants = runs.groupby(["model", "fold_id", "participant"])[list(METRICS)].mean().reset_index()
    summary = participants.groupby("model")[list(METRICS)].mean().reset_index()
    summary["display_name"] = summary.model.map(DISPLAY)
    for name, frame in [("run_metrics", runs), ("episode_metrics", episodes), ("participant_metrics", participants),
                         ("model_summary", summary), ("prediction_index", predictions)]:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), output / f"{name}.parquet")
    summary.to_csv(output / "model_summary.csv", index=False)
    _write_json(output / "completeness.json", {"status": "pass", "expected_runs": 196, "complete_runs": len(runs),
        "failed_runs": 0, "integration_substitutions": 0, "prediction_files": len(predictions),
        "validation_rows": int(predictions.loc[predictions.split == "validation", "rows"].sum()),
        "calibration_rows_in_primary": 0, "audit_workers": completed})
    report = ["# E2 official nine-frame trajectory development benchmark", "", "Seven-participant development cross-validation; no independent final test.", "",
        "| Model | Energy Score (N) | Mean frame CRPS (N) | Mean frame Median MAE (N) | Variogram Score (N²) | Joint NLL |",
        "|---|---:|---:|---:|---:|---:|"]
    for m in models:
        row = summary.loc[summary.model == m].iloc[0]
        report.append("| " + row.display_name + " | " + " | ".join(f"{row[k]:.4f}" for k in METRICS) + " |")
    report.extend(["", "All 196 official Runs are independently audited; no integration-only substitution.",
        "FP32 heads, TF32/GradScaler/autocast disabled; binary64 metrics, 1024 iid paired draws keyed by physical cutoff.",
        "Sample → episode → seed → Validation participant → participant macro. Calibration excluded.",
        f"Neural optimizer skips: {int(runs.skips.sum())}. Runs reaching max budget: {int((runs.stop_reason == 'maximum_epochs_completed').sum())}.",
        "Monte Carlo precision is approximate and was measured on V-JEPA readiness predictions; close differences require caution."])
    (output / "comparison_report.md").write_text("\n".join(report) + "\n")
    paths = [p for p in output.rglob("*") if p.is_file() and p.name != "release_manifest.json"]
    _write_json(output / "release_manifest.json", {"release_id": "e2-reference-trajectory-release-v1", "status": "pass",
        "development_only": True, "files": [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size,
                                               "sha256": sha256_file(p)} for p in sorted(paths)]})
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "audit-model", "verify"))
    parser.add_argument("--model")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "audit-model":
        audit_model(root, args.model, args.device)
    elif args.command == "build":
        build(root)
    else:
        output = root / RELEASE
        manifest = json.loads((output / "release_manifest.json").read_text())
        for row in manifest["files"]:
            if sha256_file(output / row["path"]) != row["sha256"]:
                raise ValueError(f"release hash mismatch: {row['path']}")
        for row in pq.read_table(output / "prediction_index.parquet").to_pylist():
            if sha256_file(root / row["path"]) != row["sha256"]:
                raise ValueError(f"prediction hash mismatch: {row['path']}")
        print(json.dumps({"status": "pass", "release_files": len(manifest["files"]), "prediction_files": 392}))


if __name__ == "__main__":
    main()
