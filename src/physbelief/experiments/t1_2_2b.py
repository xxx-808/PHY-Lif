"""Run the frozen T1.2.2-B adapted DINOv2 GRU Gaussian protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_adapted_prefix import E1PrefixAdaptedTrainer


def _training_authorized(args: argparse.Namespace, protocol) -> None:
    if not args.allow_formal_training:
        raise RuntimeError("formal T1.2.2-B training requires --allow-formal-training")
    if not protocol.run.get("formal_training_allowed", False):
        raise RuntimeError("this T1.2.2-B configuration forbids formal training")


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
    if protocol.experiment_id != "T1.2.2-B":
        raise RuntimeError("T1.2.2-B runner requires its own experiment configuration")
    if protocol.status != "t1_2_2b_adapted_protocol_v1_frozen":
        raise RuntimeError("T1.2.2-B runner requires the frozen adapted protocol")

    source = T1TrainingDataSource(root, str(protocol.task["task_id"]))
    trainer = E1PrefixAdaptedTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        device=args.device,
        data_source=source,
    )
    model = trainer._model()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tail = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    predictor = sum(p.numel() for p in model.temporal.parameters() if p.requires_grad)
    if (trainable, tail, predictor) != (4_472_194, 3_551_232, 920_962):
        raise RuntimeError(
            f"unexpected adapted parameter inventory: {(trainable, tail, predictor)}"
        )

    if args.command == "inspect":
        print(json.dumps({
            "status": "ready",
            "task": source.task,
            "config_hash": protocol.config_hash,
            "trainable_parameters": trainable,
            "trainable_tail_parameters": tail,
            "trainable_predictor_parameters": predictor,
            "frozen_prefix_parameters": 18_505_344,
            "full_model_parameters": 22_977_538,
            "autocast_dtype": protocol.training["adapted_gru"]["autocast_dtype"],
            "grad_scaler_enabled": False,
            "prefix_cache": str(trainer.prefix_store.cache_root),
            "formal_training_allowed": bool(protocol.run.get("formal_training_allowed", False)),
            "pilot_allowed": bool(protocol.run.get("pilot_allowed", False)),
        }, indent=2, sort_keys=True))
        return

    if args.command == "pilot":
        if not protocol.run.get("pilot_allowed", False):
            raise RuntimeError("pilot command requires an isolated pilot configuration")
        folds, seeds = ["dev_fold_00"], [0]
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
