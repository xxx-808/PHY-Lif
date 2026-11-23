"""Run the frozen T1.2.2-A matched Temporal GRU GMM K=3 protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_gmm import E1GMMTrainer
from physbelief.training.forecast_data import FrameFeatureStore


def _training_authorized(args: argparse.Namespace, protocol) -> None:
    if not args.allow_formal_training:
        raise RuntimeError("formal T1.2.2-A training requires --allow-formal-training")
    if not protocol.run.get("formal_training_allowed", False):
        raise RuntimeError("this T1.2.2-A configuration forbids formal training")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "pilot", "train-fold", "train-all"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-formal-training", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    protocol = load_experiment_protocol(config)
    if protocol.experiment_id != "T1.2.2-A":
        raise RuntimeError("T1.2.2-A runner requires its own experiment configuration")
    if protocol.status != "t1_2_2a_gmm_protocol_v1_frozen":
        raise RuntimeError("T1.2.2-A runner requires the frozen GMM protocol")

    task_id = str(protocol.task["task_id"])
    source = T1TrainingDataSource(root, task_id)
    cache_root = Path(protocol.input["feature_cache"])
    if not cache_root.is_absolute():
        cache_root = root / cache_root
    store = FrameFeatureStore(cache_root)
    trainer = E1GMMTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
        data_source=source,
    )
    parameter_count = sum(parameter.numel() for parameter in trainer._model().parameters())
    if parameter_count != 921_865:
        raise RuntimeError(f"unexpected matched GMM parameter count: {parameter_count}")

    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "status": "ready",
                    "task": source.task,
                    "config_hash": protocol.config_hash,
                    "components": trainer.components,
                    "parameter_count": parameter_count,
                    "feature_cache": str(cache_root),
                    "formal_training_allowed": bool(
                        protocol.run.get("formal_training_allowed", False)
                    ),
                    "pilot_allowed": bool(protocol.run.get("pilot_allowed", False)),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.command == "pilot":
        if not protocol.run.get("pilot_allowed", False):
            raise RuntimeError("pilot command requires an isolated pilot configuration")
        folds = ["dev_fold_00"]
        seeds = [0]
    else:
        _training_authorized(args, protocol)
        all_folds = [row["fold_id"] for row in source.dataset.fold_roles["folds"]]
        folds = all_folds if args.command == "train-all" else [args.fold]
        seeds = list(protocol.run["seeds"]) if args.command == "train-all" else [args.seed]

    results = []
    for fold_id in folds:
        for seed in seeds:
            result = trainer.fit(fold_id, seed)
            results.append(asdict(result))
            print(json.dumps(asdict(result), sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
