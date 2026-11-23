"""Formal E1 official SlowFast R50 frozen-video Gaussian experiment runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import CutoffClipFeatureStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "train-fold", "train-fold-all", "train-all"))
    parser.add_argument("--config", default="configs/experiments/e1_slowfast_r50_video.yaml")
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
    if protocol.status != "e1_slowfast_r50_video_protocol_v1_frozen":
        raise RuntimeError("SlowFast R50 training requires the frozen protocol")
    if args.command != "smoke" and not args.allow_formal_training:
        raise RuntimeError("formal training requires --allow-formal-training")
    cache = root / protocol.input["feature_cache"]
    store = CutoffClipFeatureStore(cache)
    if store.feature_dim != 2304:
        raise RuntimeError(f"SlowFast feature dimension is {store.feature_dim}, expected 2304")
    if store.metadata.get("cache_id") != "slowfast_r50_k400_fast16_slow4_gap_fp32_v1":
        raise RuntimeError("SlowFast cache identity mismatch")
    if store.metadata.get("unique_physical_cutoffs") != 167_123:
        raise RuntimeError("SlowFast cache is incomplete")
    trainer = E1VisualTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
    )
    parameter_count = sum(parameter.numel() for parameter in trainer._model("video_pooled").parameters())
    if parameter_count != 623_234:
        raise RuntimeError(f"unexpected Gaussian head parameter count: {parameter_count}")
    split = json.loads((root / "02_benchmark_samples/splits.json").read_text())
    folds = [row["fold_id"] for row in split["folds"]]
    if args.command == "train-all":
        selected_folds = folds
        seeds = list(protocol.run["seeds"])
        limit = suffix = None
    elif args.command in {"train-fold", "train-fold-all"}:
        selected_folds = [args.fold]
        seeds = list(protocol.run["seeds"]) if args.command == "train-fold-all" else [args.seed]
        limit = suffix = None
    else:
        selected_folds = [args.fold]
        seeds = [args.seed]
        limit = args.sample_limit
        suffix = "smoke"
    results = []
    for fold in selected_folds:
        for seed in seeds:
            result = trainer.fit(
                "video_pooled",
                fold,
                seed,
                sample_limit=limit,
                max_epochs=args.epochs,
                artifact_suffix=suffix,
            )
            row = asdict(result)
            results.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
