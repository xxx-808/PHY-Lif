"""Run the frozen matched Temporal GRU + K=3 GMM E1.4b protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.evaluation.e1_4b import summarize_e1_4b
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_gmm import E1GMMTrainer
from physbelief.training.forecast_data import FrameFeatureStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("smoke", "train-fold", "train-all", "summarize")
    )
    parser.add_argument("--config", default="configs/experiments/e1_4b_gmm.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=512)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(project_root / args.config)
    if protocol.status != "e1_4b_gmm_protocol_v1_frozen":
        raise RuntimeError("E1.4b requires the frozen GMM protocol")
    if args.command == "summarize":
        print(json.dumps(summarize_e1_4b(project_root, protocol), indent=2, sort_keys=True))
        return
    split_protocol = json.loads(
        (project_root / "02_benchmark_samples/splits.json").read_text(encoding="utf-8")
    )
    all_folds = [row["fold_id"] for row in split_protocol["folds"]]
    cache_root = Path(protocol.input["feature_cache"])
    if not cache_root.is_absolute():
        cache_root = project_root / cache_root
    trainer = E1GMMTrainer(
        project_root,
        Path(args.raw_data_root).resolve(),
        protocol,
        FrameFeatureStore(cache_root),
        device=args.device,
    )
    if args.command == "train-all":
        folds = all_folds
        seeds = list(protocol.run["seeds"])
        sample_limit = None
        suffix = None
    elif args.command == "train-fold":
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = None
        suffix = None
    else:
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = args.sample_limit
        suffix = "smoke"
    results = []
    for fold_id in folds:
        for seed in seeds:
            result = trainer.fit(
                fold_id,
                seed,
                sample_limit=sample_limit,
                max_epochs=args.epochs,
                artifact_suffix=suffix,
            )
            results.append(asdict(result))
            print(json.dumps(asdict(result), sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
