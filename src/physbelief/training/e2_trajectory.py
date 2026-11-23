"""Trajectory-specific loss/selection adapter over existing E1 data and run utilities."""

from __future__ import annotations

import copy
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from physbelief.data.common import stable_id
from physbelief.data.dataset import Stage0Dataset
from physbelief.data.e2_trajectory import TARGET_ROOT, TrajectoryTargets
from physbelief.evaluation.trajectory import METRICS, TrajectoryEvaluator, aggregate
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models.trajectory import (
    TRIL,
    TrajectoryGaussianHead,
    TrajectoryStandardizer,
    episode_balanced_prior,
    multivariate_gaussian_nll,
)
from physbelief.training.e1_visual import E1VisualTrainer, _set_seed, _write_json
from physbelief.training.trajectory_data import (
    TrajectoryFeatureDataset,
    feature_store,
    inherited_training,
    registry,
    time_feature_provider,
)


def make_head(protocol, dimension, *, time_only=False):
    options = protocol.model["time_only"] if time_only else protocol.model
    return TrajectoryGaussianHead(dimension, options["hidden_dimensions"],
        dropout=options["dropout"],
        minimum_scale=protocol.model["minimum_standardized_cholesky_diagonal"])


def make_evaluator(protocol, device="cpu", *, final=False):
    energy = protocol.evaluation["energy"]
    return TrajectoryEvaluator(draws=energy.get("final_draws", energy["draws"]) if final else energy["draws"],
                               seed=energy["seed"], device=str(device),
                               sampling=energy.get("sampling", "shared_bank"))


def predict(model, dataset, normalizer, device, batch_size, *, amp=True):
    locations, lowers, order = [], [], []
    model.eval()
    with torch.inference_mode():
        for features, _, indices in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda" and amp):
                mean, lower = model(features.to(device))
            locations.append(mean.cpu().numpy())
            lowers.append(lower.cpu().numpy())
            order.extend(indices.tolist())
    if order != list(range(len(dataset))):
        raise RuntimeError("prediction order differs from authoritative manifest")
    return normalizer.inverse_distribution(np.concatenate(locations), np.concatenate(lowers))


def prediction_table(dataset, mean, lower, *, model, fold, seed, model_id, evaluator):
    scores = evaluator.score(mean, lower, dataset.targets, dataset.sample_keys)
    rows = []
    for index, source in enumerate(dataset.rows):
        rows.append({**source, "task_id": "ref_h09_w09_trajectory", "support": "natural",
                     "physical_cutoff_id": stable_id("e2-trajectory-v1", source["participant"],
                                                     source["sequence"], source["cutoff_frame"]),
                     "source_id": source["sample_id"], "model": model, "model_id": model_id,
                     "model_fold_id": fold, "seed": seed, "calibrated": False,
                     "distribution": "multivariate_gaussian_9",
                     "target_trajectory_N": dataset.targets[index].tolist(),
                     "mean_trajectory_N": mean[index].tolist(),
                     "cholesky_lower_N": lower[index][TRIL].tolist(),
                     **{key: float(scores[key][index]) for key in METRICS}})
    return pa.Table.from_pylist(rows)


class E2TrajectoryTrainer:
    """Same E1 optimizer/data/seed conventions; only joint loss and ES selection differ."""

    # The existing seeded DataLoader implementation is distribution-agnostic.
    _loader = E1VisualTrainer._loader

    def __init__(self, root, protocol, *, device="cuda:0"):
        self.project_root = Path(root).resolve()
        self.protocol = protocol
        self.device = torch.device(device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.stage0 = Stage0Dataset(self.project_root, self.project_root)
        self.targets = TrajectoryTargets(self.project_root / TARGET_ROOT)
        self.evaluator = make_evaluator(protocol, self.device)
        energy = protocol.evaluation["energy"]
        self.final_evaluator = (self.evaluator if energy.get("final_draws", energy["draws"]) == energy["draws"]
                                else make_evaluator(protocol, self.device, final=True))
        self._stores = {}

    def fit(self, name, fold_id, seed, *, integration=True):
        protocol, root = self.protocol, self.project_root
        if not integration and not protocol.run.get("formal_training_allowed", False):
            raise ValueError("formal E2 matrix is not enabled by the integration protocol")
        if seed not in protocol.run["seeds"]:
            raise ValueError("undeclared seed")
        if name == "prior" and seed != 0:
            raise ValueError("Gaussian Prior has one deterministic fit per fold (seed 0)")
        suffix = "_integration" if integration else ""
        directory = root / protocol.run["artifact_root"] / "models" / name / fold_id / f"seed_{seed}{suffix}"
        if directory.exists():
            raise FileExistsError(f"refusing to overwrite existing Run {directory}")
        directory.mkdir(parents=True)
        shutil.copy2(protocol.config_path, directory / "configuration.yaml")
        started = time.perf_counter()
        _set_seed(seed)
        tables = {split: self.stage0.for_fold(fold_id).forecast_samples(split)
                  for split in ("train", "validation", "calibration")}
        assignments = json.loads((root / "02_benchmark_samples/splits.json").read_text())
        assignment = next(f["assignments"] for f in assignments["folds"] if f["fold_id"] == fold_id)
        if any(r["split"] != assignment[r["participant"]] for t in tables.values() for r in t.to_pylist()):
            raise ValueError("participant role mismatch")
        entries = registry(root, protocol)
        entry = entries.get(name)
        store, time_normalizer, provider = None, None, None
        if entry:
            if name not in self._stores:
                self._stores[name] = feature_store(root, entry)
            store = self._stores[name]
        elif name == "time_only":
            provider = time_feature_provider(root, protocol)
        elif name != "prior":
            raise ValueError("unregistered E1 model")
        datasets = {}
        for split, table in tables.items():
            if name == "prior":
                # No model-visible feature; placeholder only implements the dataset interface.
                features = np.zeros((table.num_rows, 8), dtype=np.float32)
            elif provider:
                features, fitted = provider._time_features(table, time_normalizer)
                if split == "train":
                    time_normalizer = fitted
            else:
                features = None
            datasets[split] = TrajectoryFeatureDataset(table, self.targets, store=store,
                reader=entry["reader"] if entry else "clip", time_features=features)
        train = datasets["train"]
        normalizer = TrajectoryStandardizer.fit(train.targets)
        training = inherited_training(root, entry, protocol, name) if name != "prior" else dict(protocol.training)
        _write_json(directory / "frozen_protocol.json", {
            "protocol_hash": protocol.config_hash, "task_hash": protocol.task_config_hash,
            "integration_only": integration, "training": training, "evaluation": protocol.evaluation,
            "target_standardizer": asdict(normalizer), "configuration": str(protocol.config_path),
        })
        model_id = f"e2-{name}-{fold_id}-seed{seed}{suffix}"
        if name == "prior":
            mean, lower, jitter = episode_balanced_prior(train.targets,
                [f"{r['participant']}/{r['sequence']}" for r in train.rows],
                covariance_floor=protocol.model["prior_covariance_floor"])
            _write_json(directory / "parameters.json", {"mean_N": mean.tolist(), "lower_N": lower.tolist(),
                "diagonal_jitter_N2": jitter, "fit_split": "train", "episode_equal": True})
            checkpoint = {"model_name": name, "model_id": model_id, "fold_id": fold_id,
                "seed": seed, "best_epoch": None, "prior_mean_N": torch.from_numpy(mean),
                "prior_lower_N": torch.from_numpy(lower), "target_standardizer": asdict(normalizer),
                "protocol_hash": protocol.config_hash, "integration_only": integration}
            torch.save(checkpoint, directory / "best.pt")
            loaded = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
            if not (torch.equal(loaded["prior_mean_N"], checkpoint["prior_mean_N"]) and
                    torch.equal(loaded["prior_lower_N"], checkpoint["prior_lower_N"])):
                raise RuntimeError("Prior checkpoint roundtrip changed moments")
            mean, lower = loaded["prior_mean_N"].numpy(), loaded["prior_lower_N"].numpy()
            _write_json(directory / "precision.json", {"dtype": "float64_closed_form_moments",
                "scaler_enabled": False, "optimizer_steps": 0, "autocast_enabled": False})
            history, best_epoch, steps, skipped, stop_reason = [], None, 0, [], "closed_form_prior"
            restored = True
            predict_split = lambda ds: (np.broadcast_to(mean, (len(ds), 9)),
                                       np.broadcast_to(lower, (len(ds), 9, 9)))
            parameter_count = 0
        else:
            dimension = entry["dimension"] if entry else 8
            model = make_head(protocol, dimension, time_only=name == "time_only").to(self.device)
            parameter_count = sum(p.numel() for p in model.parameters())
            batch_size = int(training["batch_size"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]),
                                         weight_decay=float(training["weight_decay"]))
            amp = training["precision_mode"] == "amp_fp16"
            if training["precision_mode"] not in {"amp_fp16", "fp32"}:
                raise ValueError("unknown shared head precision")
            scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda" and amp)
            loader = self._loader(train, batch_size=batch_size, shuffle=True, seed=seed)
            means = torch.tensor(normalizer.mean_N, device=self.device, dtype=torch.float32)
            scales = torch.tensor(normalizer.scale_N, device=self.device, dtype=torch.float32)
            best, best_epoch, stale, history, steps, skipped = float("inf"), None, 0, [], 0, []
            best_state = None
            initial_scale = float(scaler.get_scale())
            min_scale = max_scale = initial_scale
            stop_reason = "maximum_epochs_completed"
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            for epoch in range(1, int(training["max_epochs"]) + 1):
                model.train()
                total_loss, seen, epoch_steps, attempts, max_norm = 0.0, 0, 0, 0, 0.0
                for features, targets_N, _ in loader:
                    attempts += 1
                    optimizer.zero_grad(set_to_none=True)
                    target = (targets_N.to(self.device) - means) / scales
                    with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                        enabled=self.device.type == "cuda" and amp):
                        mean, lower = model(features.to(self.device))
                    loss = multivariate_gaussian_nll(mean, lower, target)
                    if not torch.isfinite(loss):
                        raise RuntimeError("nonfinite trajectory training loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    if not grads:
                        raise RuntimeError("head produced no gradients")
                    finite = all(bool(torch.isfinite(g).all()) for g in grads)
                    scale_before = float(scaler.get_scale())
                    if finite:
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]),
                                                             error_if_nonfinite=True)
                        max_norm = max(max_norm, float(norm))
                        steps += 1
                        epoch_steps += 1
                    elif not scaler.is_enabled():
                        raise RuntimeError("nonfinite unscaled gradient without GradScaler")
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = float(scaler.get_scale())
                    min_scale, max_scale = min(min_scale, scale_after), max(max_scale, scale_after)
                    if not finite:
                        skipped.append({"epoch": epoch, "attempt": attempts,
                                        "scale_before": scale_before, "scale_after": scale_after})
                    total_loss += float(loss.detach()) * len(features)
                    seen += len(features)
                mu, chol = predict(model, datasets["validation"], normalizer, self.device, batch_size, amp=amp)
                scores = {"energy_score": self.evaluator.energy_score(mu, chol, datasets["validation"].targets,
                                                                    datasets["validation"].sample_keys)}
                validation = pd.DataFrame(datasets["validation"].rows)[["participant", "sequence"]]
                validation["energy_score"] = scores["energy_score"]
                es = float(validation.groupby(["participant", "sequence"])["energy_score"].mean().mean())
                history.append({"epoch": epoch, "constant_free_joint_nll": total_loss / seen,
                                "validation_episode_macro_energy_score": es, "attempted_steps": attempts,
                                "optimizer_steps": epoch_steps, "skips": attempts - epoch_steps,
                                "max_preclip_gradient_norm": max_norm, "grad_scaler_scale": scale_after})
                print(json.dumps({"epoch": epoch, "validation_energy_score": es, "optimizer_steps": steps}), flush=True)
                if training.get("diagnostic_save_epochs"):
                    epochs_dir = directory / "diagnostic_epochs"
                    epochs_dir.mkdir(exist_ok=True)
                    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "target_standardizer": asdict(normalizer)}, epochs_dir / f"epoch_{epoch:02d}.pt")
                if es < best - float(training["early_stopping_min_delta"]):
                    best, best_epoch, stale = es, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                    if stale >= int(training["early_stopping_patience"]):
                        stop_reason = "early_stopping_patience_exhausted"
                        break
            if best_state is None or steps == 0:
                raise RuntimeError("no valid optimized checkpoint")
            checkpoint = {"model_state_dict": best_state, "model_id": model_id,
                "model_name": name, "fold_id": fold_id, "seed": seed, "best_epoch": best_epoch,
                "target_standardizer": asdict(normalizer), "time_normalizer": None if time_normalizer is None else
                {key: value.tolist() for key, value in time_normalizer.items()},
                "protocol_hash": protocol.config_hash, "distribution": "multivariate_gaussian_9",
                "integration_only": integration, "feature_dimension": dimension}
            torch.save(checkpoint, directory / "best.pt")
            loaded = torch.load(directory / "best.pt", map_location=self.device, weights_only=True)
            model = make_head(protocol, dimension, time_only=name == "time_only").to(self.device)
            model.load_state_dict(loaded["model_state_dict"], strict=True)
            restored = all(torch.equal(value, model.state_dict()[key]) for key, value in best_state.items())
            if not restored:
                raise RuntimeError("checkpoint parameters changed on reload")
            normalizer = TrajectoryStandardizer(**loaded["target_standardizer"])
            predict_split = lambda ds: predict(model, ds, normalizer, self.device, batch_size, amp=amp)
            _write_json(directory / "precision.json", {"autocast_dtype": "float16" if self.device.type == "cuda" and amp else "float32",
                "joint_loss": "float32_outside_autocast", "scaler_enabled": scaler.is_enabled(),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "initial_scale": initial_scale, "final_scale": float(scaler.get_scale()),
                "min_scale": min_scale, "max_scale": max_scale, "skip_events": skipped})
        validation_table = None
        min_eigenvalue = float("inf")
        for split in ("validation", "calibration"):
            dataset = datasets[split]
            mu, chol = predict_split(dataset)
            if split == "validation":
                repeat_mu, repeat_chol = predict_split(dataset)
                if not np.array_equal(mu, repeat_mu) or not np.array_equal(chol, repeat_chol):
                    raise RuntimeError("restored checkpoint inference is not deterministic")
            covariance = chol @ np.swapaxes(chol, -1, -2)
            min_eigenvalue = min(min_eigenvalue, float(np.linalg.eigvalsh(covariance).min()))
            table = prediction_table(dataset, mu, chol, model=name, fold=fold_id, seed=seed,
                                     model_id=model_id, evaluator=self.final_evaluator)
            pq.write_table(table, directory / f"{split}_raw.parquet", compression="zstd")
            if split == "validation":
                validation_table = table
        aggregated = aggregate(validation_table.to_pandas())
        for level, frame in aggregated.items():
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), directory / f"{level}_metrics.parquet")
        result = {"status": "pass", "integration_only": integration, "official_benchmark_result": not integration,
            "model": name, "fold_id": fold_id, "seed": seed, "best_epoch": best_epoch,
            "epochs_completed": len(history), "stop_reason": stop_reason, "optimizer_steps": steps,
            "nonfinite_gradient_skips": len(skipped), "minimum_covariance_eigenvalue_N2": min_eigenvalue,
            "checkpoint_strict_reload_exact": restored, "train_rows": len(train),
            "validation_rows": len(datasets["validation"]), "calibration_rows": len(datasets["calibration"]),
            "trainable_parameters": parameter_count, "elapsed_seconds": time.perf_counter() - started,
            "validation_diagnostic_metrics": aggregated["summary"].to_dict("records")[0],
            "calibration_used_for_fitting_or_selection": False}
        _write_json(directory / "training_history.json", {"epochs": history})
        _write_json(directory / "result.json", result)
        # Run record last so checkpoint, scores and diagnostics all enter the shared artifact hash set.
        record = build_run_record(protocol, project_root=root, fold_id=fold_id, seed=seed,
            run_id=model_id, model_configuration={"model": name, "distribution": "multivariate_gaussian_9",
                "target_standardizer": asdict(normalizer), "effective_training": training,
                "integration_only": integration, "backbone_trainable_parameters": 0})
        record.reproducibility["frozen_feature_cache"] = entry
        if entry:
            from physbelief.experiments.provenance import sha256_file
            cache_root = root / entry["cache"]
            record.reproducibility["frozen_feature_cache_identity"] = {
                "metadata_sha256": sha256_file(cache_root / "cache_metadata.json"),
                "reuse_audit_sha256": sha256_file(root / protocol.run.get("cache_reuse_audit_path",
                    "artifacts/E2/e2-trajectory-integration-v1/engineering/e1_cache_reuse_audit.json")),
            }
        record.reproducibility["actual_precision"] = (
            json.loads((directory / "precision.json").read_text()) if name != "prior" else {"dtype": "float64"})
        write_run_record(directory / "run.json", record)
        return result
