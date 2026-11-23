"""Versioned T1.2.1 runner reusing the validated E1 baseline trainers."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_baselines import E1BaselineTrainer
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import FrameFeatureStore

BASELINES = ("prior", "time_only")
VISUAL = ("static_rgb", "temporal_gru")


def _require_training_authorization(args: argparse.Namespace, protocol) -> None:
    if not args.allow_formal_training:
        raise RuntimeError("formal T1 training requires --allow-formal-training")
    if not protocol.run.get("formal_training_allowed", False):
        raise RuntimeError("this configuration is compatibility-only and forbids retraining")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "train-fold", "train-all"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", choices=BASELINES + VISUAL, default=BASELINES + VISUAL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-formal-training", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    protocol = load_experiment_protocol(config)
    if protocol.experiment_id != "T1.2.1":
        raise RuntimeError("T1.2.1 runner requires a T1.2.1 configuration")
    task_id = str(protocol.task["task_id"])
    source = T1TrainingDataSource(root, task_id)
    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "status": "ready_for_explicit_training",
                    "task": source.task,
                    "config_hash": protocol.config_hash,
                    "formal_training_allowed": bool(
                        protocol.run.get("formal_training_allowed", False)
                    ),
                    "natural_manifest": str(source.natural_manifest_path),
                    "common_manifest": str(source.common_manifest_path),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    _require_training_authorization(args, protocol)
    folds = [row["fold_id"] for row in source.dataset.fold_roles["folds"]]
    selected_folds = folds if args.command == "train-all" else [args.fold]
    seeds = list(protocol.run["seeds"]) if args.command == "train-all" else [args.seed]
    raw_root = Path(args.raw_data_root).resolve()
    results = []

    if any(model in args.models for model in BASELINES):
        trainer = E1BaselineTrainer(
            root,
            raw_root,
            protocol,
            device=args.device,
            data_source=source,
        )
        for fold_id in selected_folds:
            if "prior" in args.models:
                results.append(asdict(trainer.fit_prior(fold_id)))
            if "time_only" in args.models:
                for seed in seeds:
                    results.append(asdict(trainer.fit_time_only(fold_id, seed)))

    if any(model in args.models for model in VISUAL):
        cache = Path(protocol.input["feature_cache"])
        if not cache.is_absolute():
            cache = root / cache
        store = FrameFeatureStore(cache)
        trainer = E1VisualTrainer(
            root,
            raw_root,
            protocol,
            store,
            device=args.device,
            data_source=source,
        )
        for fold_id in selected_folds:
            for model in VISUAL:
                if model not in args.models:
                    continue
                for seed in seeds:
                    results.append(asdict(trainer.fit(model, fold_id, seed)))

    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
