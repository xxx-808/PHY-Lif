"""Controlled precision comparison and frozen-prediction Monte Carlo audit."""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from physbelief.evaluation.trajectory import TrajectoryEvaluator
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models.trajectory import TRIL, TrajectoryStandardizer
from physbelief.training.e1_visual import _write_json
from physbelief.training.e2_trajectory import E2TrajectoryTrainer, make_head, predict
from physbelief.training.trajectory_data import (
    TrajectoryFeatureDataset,
    feature_store,
    inherited_training,
    registry,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/E2/e2-formal-readiness-v1"
AMP = ROOT / "artifacts/E2/e2-trajectory-integration-v1/models/vjepa21/dev_fold_00/seed_0_integration"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/experiments/e2_trajectory.yaml").read_text())
    config["run"]["artifact_root"] = "artifacts/E2/e2-formal-readiness-v1/fp32"
    config["training"]["precision_mode"] = "fp32"
    config["training"]["diagnostic_save_epochs"] = True
    config["training"]["numerical_precision"] = {
        "cuda_features": "float32_no_autocast", "gaussian_loss": "float32_outside_autocast",
        "target_metrics": "float64", "grad_scaler": "disabled"}
    path = OUT / "fp32_comparison.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    _write_json(OUT / "diagnostic_plan.json", {
        "precision_comparison": "same fold00/seed0, same data, init/head/optimizer/budget, only AMP vs FP32",
        "budget": {"max_epochs": 25, "patience": 5},
        "mc_draws": [256, 1024, 4096], "independent_replicates": 16,
        "mc_seeds": list(range(20261200, 20261216)),
        "precision_selection_rule": "prefer FP32 if all updates/parameters/distributions finite; no per-model precision exceptions",
        "mc_selection_rule": "precision and paired-difference reproducibility, never lowest ES; reject 256 if aggregate SD exceeds 0.02 N or checkpoint order unstable",
        "final_mc_rule": "choose largest tested M=4096 if smaller M fails; use common independent-bank ensemble if aggregate MC error remains material",
        "budget_rule": "inspect last-five-epoch improvement and precision effects; no budget increase solely because best epoch is at cap"})


def decode(path):
    frame = pq.read_table(path).to_pandas()
    mu = np.stack(frame.mean_trajectory_N)
    y = np.stack(frame.target_trajectory_N)
    lower = np.zeros((len(mu), 9, 9))
    lower[:, TRIL[0], TRIL[1]] = np.stack(frame.cholesky_lower_N)
    codes, names = frame.sequence.factorize(sort=True)
    counts = np.bincount(codes)
    weights = 1 / (len(names) * counts[codes])
    return frame, mu, lower, y, weights


def mc(device, replica, independent=False):
    started = time.perf_counter()
    seed = 20261200 + replica
    rows = []
    fp32 = OUT / "fp32/models/vjepa21/dev_fold_00/seed_0_integration"
    for label, directory in [("amp", AMP), ("fp32", fp32)]:
        if not (directory / "validation_raw.parquet").exists():
            continue
        frame, mu, lower, y, weights = decode(directory / "validation_raw.parquet")
        for draws in (256, 1024, 4096):
            evaluator = TrajectoryEvaluator(draws=draws, seed=seed, device=device,
                sampling="physical_cutoff_independent" if independent else "shared_bank")
            es = evaluator.energy_score(mu, lower, y, frame.physical_cutoff_id.tolist())
            rows.append({"precision": label, "draws": draws, "replica": replica, "seed": seed,
                         "episode_macro_energy_score": float(weights @ es),
                         "row_mean_energy_score": float(es.mean()),
                         "row_p99_energy_score": float(np.quantile(es, .99))})
            del evaluator
            torch.cuda.empty_cache()
    prefix = "independent" if independent else "mc"
    _write_json(OUT / f"{prefix}_replica_{replica:02d}.json", {"rows": rows, "seconds": time.perf_counter() - started})
    print(json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "fp32", "mc", "mc-all", "complete-fp32-record", "epochs"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "prepare":
        prepare()
    elif args.command == "fp32":
        protocol = load_experiment_protocol(OUT / "fp32_comparison.yaml")
        print(json.dumps(E2TrajectoryTrainer(ROOT, protocol, device=args.device).fit("vjepa21", "dev_fold_00", 0)), flush=True)
    elif args.command == "mc-all":
        def run(replica):
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "mc", "--device",
                f"cuda:{replica % 8}", "--replica", str(replica)] +
                (["--independent"] if args.independent else []), cwd=ROOT, capture_output=True, text=True, check=False)
            if result.returncode:
                raise RuntimeError(result.stderr)
            print(f"MC replicate {replica} complete", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(run, range(8 if args.independent else 16)))
    elif args.command == "epochs":
        protocol = load_experiment_protocol(OUT / "fp32_comparison.yaml")
        trainer = E2TrajectoryTrainer(ROOT, protocol, device=args.device)
        table = trainer.stage0.for_fold("dev_fold_00").forecast_samples("validation")
        store = feature_store(ROOT, registry(ROOT, protocol)["vjepa21"])
        ds = TrajectoryFeatureDataset(table, trainer.targets, store=store)
        evaluators = {m: TrajectoryEvaluator(draws=m, device=args.device,
                     sampling="physical_cutoff_independent") for m in (256, 1024, 4096)}
        _, _, _, _, weights = decode(AMP / "validation_raw.parquet")
        rows = []
        model = make_head(protocol, 768).to(args.device)
        for path in sorted((OUT / "fp32/models/vjepa21/dev_fold_00/seed_0_integration/diagnostic_epochs").glob("*.pt")):
            ckpt = torch.load(path, weights_only=True, map_location=args.device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            mu, lower = predict(model, ds, TrajectoryStandardizer(**ckpt["target_standardizer"]),
                                torch.device(args.device), 512, amp=False)
            row = {"epoch": ckpt["epoch"]}
            for m, evaluator in evaluators.items():
                row[f"energy_{m}"] = float(weights @ evaluator.energy_score(mu, lower, ds.targets, ds.sample_keys))
            rows.append(row)
            print(json.dumps(row), flush=True)
        _write_json(OUT / "checkpoint_mc_stability.json", {"rows": rows,
            "best_epochs": {str(m): min(rows, key=lambda r:r[f"energy_{m}"])["epoch"] for m in evaluators}})
    elif args.command == "complete-fp32-record":
        protocol = load_experiment_protocol(OUT / "fp32_comparison.yaml")
        directory = OUT / "fp32/models/vjepa21/dev_fold_00/seed_0_integration"
        checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
        entry = registry(ROOT, protocol)["vjepa21"]
        record = build_run_record(protocol, project_root=ROOT, fold_id="dev_fold_00", seed=0,
            run_id=checkpoint["model_id"], model_configuration={"model": "vjepa21",
                "distribution": "multivariate_gaussian_9", "target_standardizer": checkpoint["target_standardizer"],
                "effective_training": inherited_training(ROOT, entry, protocol, "vjepa21"),
                "integration_only": True, "backbone_trainable_parameters": 0})
        record.reproducibility["actual_precision"] = json.loads((directory / "precision.json").read_text())
        record.reproducibility["frozen_feature_cache"] = entry
        record.reproducibility["completion_note"] = (
            "Training/predictions completed. Original final provenance write failed because the diagnostic "
            "directory lacked a copied cache audit. Cache-audit reference fallback was repaired; "
            "this record was completed without training or changing frozen numerical outputs.")
        write_run_record(directory / "run.json", record)
        print((directory / "result.json").read_text())
    else:
        mc(args.device, args.replica, args.independent)


if __name__ == "__main__":
    main()
