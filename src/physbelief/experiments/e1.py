"""E1 baseline and visual Gaussian experiment runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.evaluation.e1_runs import summarize_e1_runs
from physbelief.evaluation.e1_trust import audit_e1_trust
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_baselines import E1BaselineTrainer
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import FrameFeatureStore

VISUAL_MODELS = ("static_rgb", "temporal_gru")
BASELINE_MODELS = ("prior", "time_only")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "baseline-fold",
            "baseline-all",
            "smoke",
            "train-fold",
            "train-all",
            "summarize",
            "audit-trust",
        ),
    )
    parser.add_argument("--config", default="configs/experiments/e1.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", choices=VISUAL_MODELS, default=VISUAL_MODELS)
    parser.add_argument(
        "--baselines", nargs="+", choices=BASELINE_MODELS, default=BASELINE_MODELS
    )
    parser.add_argument("--sample-limit", type=int, default=512)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(project_root / args.config)
    if protocol.status != "e1_protocol_v1_frozen":
        raise RuntimeError("E1 training requires the frozen e1_protocol_v1 configuration")
    if args.command == "summarize":
        print(json.dumps(summarize_e1_runs(project_root, protocol), indent=2, sort_keys=True))
        return
    if args.command == "audit-trust":
        print(json.dumps(audit_e1_trust(project_root, protocol), indent=2, sort_keys=True))
        return
    split_protocol = json.loads(
        (project_root / "02_benchmark_samples/splits.json").read_text(encoding="utf-8")
    )
    all_folds = [fold["fold_id"] for fold in split_protocol["folds"]]
    if args.command in {"baseline-fold", "baseline-all"}:
        trainer = E1BaselineTrainer(
            project_root,
            Path(args.raw_data_root).resolve(),
            protocol,
            device=args.device,
        )
        folds = all_folds if args.command == "baseline-all" else [args.fold]
        results = []
        for fold_id in folds:
            if "prior" in args.baselines:
                result = trainer.fit_prior(fold_id)
                results.append(asdict(result))
                print(json.dumps(asdict(result), sort_keys=True), flush=True)
            if "time_only" in args.baselines:
                seeds = list(protocol.run["seeds"]) if args.command == "baseline-all" else [args.seed]
                for seed in seeds:
                    result = trainer.fit_time_only(fold_id, seed)
                    results.append(asdict(result))
                    print(json.dumps(asdict(result), sort_keys=True), flush=True)
        print(json.dumps({"runs": results}, indent=2, sort_keys=True))
        return

    feature_cache = Path(protocol.input["feature_cache"])
    if not feature_cache.is_absolute():
        feature_cache = project_root / feature_cache
    store = FrameFeatureStore(feature_cache)
    visual_trainer = E1VisualTrainer(
        project_root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
    )
    if args.command == "train-all":
        folds = all_folds
        seeds = list(protocol.run["seeds"])
        sample_limit = None
        artifact_suffix = None
    elif args.command == "train-fold":
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = None
        artifact_suffix = None
    else:
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = args.sample_limit
        artifact_suffix = "smoke"
    results = []
    for fold_id in folds:
        for model_name in args.models:
            for seed in seeds:
                result = visual_trainer.fit(
                    model_name,
                    fold_id,
                    seed,
                    sample_limit=sample_limit,
                    max_epochs=args.epochs,
                    artifact_suffix=artifact_suffix,
                )
                results.append(asdict(result))
                print(json.dumps(asdict(result), sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
