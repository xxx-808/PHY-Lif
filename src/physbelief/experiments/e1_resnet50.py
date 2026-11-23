"""Formal E1 ResNet-50 static RGB Gaussian experiment runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import FrameFeatureStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("smoke", "train-fold", "train-fold-all", "train-all")
    )
    parser.add_argument("--config", default="configs/experiments/e1_resnet50_static.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=512)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-formal-training", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(root / args.config)
    if protocol.status != "e1_resnet50_static_protocol_v1_frozen":
        raise RuntimeError("ResNet-50 training requires the frozen protocol")
    if args.command != "smoke" and not args.allow_formal_training:
        raise RuntimeError("formal training requires --allow-formal-training")
    cache = Path(protocol.input["feature_cache"])
    if not cache.is_absolute():
        cache = root / cache
    store = FrameFeatureStore(cache)
    if store.feature_dim != 2048:
        raise RuntimeError(f"ResNet-50 cache feature dimension is {store.feature_dim}, expected 2048")
    trainer = E1VisualTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
    )
    split = json.loads((root / "02_benchmark_samples/splits.json").read_text())
    folds = [row["fold_id"] for row in split["folds"]]
    if args.command == "train-all":
        selected_folds = folds
        seeds = list(protocol.run["seeds"])
        limit = None
        suffix = None
    elif args.command in {"train-fold", "train-fold-all"}:
        selected_folds = [args.fold]
        seeds = (
            list(protocol.run["seeds"])
            if args.command == "train-fold-all"
            else [args.seed]
        )
        limit = None
        suffix = None
    else:
        selected_folds = [args.fold]
        seeds = [args.seed]
        limit = args.sample_limit
        suffix = "smoke"
    results = []
    for fold in selected_folds:
        for seed in seeds:
            result = trainer.fit(
                "static_rgb",
                fold,
                seed,
                sample_limit=limit,
                max_epochs=args.epochs,
                artifact_suffix=suffix,
            )
            results.append(asdict(result))
            print(json.dumps(asdict(result), sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
