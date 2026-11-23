"""Run staged E1.5 visual representation and temporal modeling experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.data.dataset import Stage0Dataset
from physbelief.evaluation.e1_5 import (
    audit_e1_5a_results,
    normalize_adapted_prediction_targets,
    summarize_e1_5,
)
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_adapted import E1AdaptedTrainer
from physbelief.training.e1_adapted_prefix import E1PrefixAdaptedTrainer
from physbelief.training.e1_temporal import E1TemporalTrainer
from physbelief.training.forecast_data import FrameFeatureStore
from physbelief.vision.adaptation_validation import (
    audit_e1_5a_resources,
    validate_bf16_adaptation_consistency,
)
from physbelief.vision.cli import load_feature_config
from physbelief.vision.dinov2 import DinoV2Config
from physbelief.vision.prefix_cache import (
    DinoPrefixCacheBuilder,
    audit_dinov2_prefix_cache,
)


def _run_pairs(
    folds: list[str],
    seeds: list[int],
    *,
    shard_count: int,
    shard_index: int,
) -> list[tuple[str, int]]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid formal run shard selection")
    return [
        pair
        for index, pair in enumerate((fold, seed) for fold in folds for seed in seeds)
        if index % shard_count == shard_index
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "prefix-build",
            "prefix-audit",
            "adaptation-consistency",
            "adaptation-resource-audit",
            "audit-a-results",
            "adapted-smoke",
            "adapted-fold",
            "adapted-all",
            "adapted-prefix-smoke",
            "adapted-prefix-fold",
            "adapted-prefix-all",
            "transformer-smoke",
            "transformer-fold",
            "transformer-all",
            "rkn-smoke",
            "rkn-fold",
            "rkn-all",
            "summarize",
            "summarize-a",
            "summarize-b",
            "summarize-c",
            "normalize-a-targets",
        ),
    )
    parser.add_argument("--config", default="configs/experiments/e1_5.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=128)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sequence-limit", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--run-shard-count", type=int, default=1)
    parser.add_argument("--run-shard-index", type=int, default=0)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(project_root / args.config)
    if args.command == "audit-a-results":
        result = audit_e1_5a_results(project_root, protocol)
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["status"] != "passed":
            raise SystemExit(1)
        return
    if args.command == "adaptation-consistency":
        result = validate_bf16_adaptation_consistency(
            project_root,
            Path(args.raw_data_root).resolve(),
            protocol,
            fold_id=args.fold,
            sample_index=args.sample_index,
            device=args.device,
        )
        output = (
            project_root
            / protocol.run["artifact_root"]
            / "summary/e1_5a/bf16_path_consistency.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["status"] != "passed":
            raise SystemExit(1)
        return
    if args.command == "adaptation-resource-audit":
        result = audit_e1_5a_resources(project_root, protocol)
        output = (
            project_root
            / protocol.run["artifact_root"]
            / "summary/e1_5a/resource_audit.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["status"] != "passed":
            raise SystemExit(1)
        return
    if args.command == "normalize-a-targets":
        print(
            json.dumps(
                normalize_adapted_prediction_targets(project_root, protocol),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.command.startswith("summarize"):
        selection = {
            "summarize": (
                "adapted_temporal_gru_gaussian",
                "temporal_transformer",
                "visual_rkn",
            ),
            "summarize-a": ("adapted_temporal_gru_gaussian",),
            "summarize-b": ("temporal_transformer",),
            "summarize-c": ("visual_rkn",),
        }[args.command]
        summary_id = {
            "summarize": "e1_5",
            "summarize-a": "e1_5a",
            "summarize-b": "e1_5b",
            "summarize-c": "e1_5c",
        }[args.command]
        print(
            json.dumps(
                summarize_e1_5(
                    project_root,
                    protocol,
                    models=selection,
                    summary_id=summary_id,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.command == "prefix-audit":
        cache_root = Path(protocol.input["prefix_token_cache"])
        if not cache_root.is_absolute():
            cache_root = project_root / cache_root
        result = audit_dinov2_prefix_cache(
            Stage0Dataset(project_root, Path(args.raw_data_root).resolve()),
            cache_root,
        )
        audit_path = cache_root / "audit.json"
        audit_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.command == "prefix-build":
        feature_path = Path(protocol.input["encoder_config"])
        if not feature_path.is_absolute():
            feature_path = project_root / feature_path
        feature_config = load_feature_config(feature_path)
        dino = DinoV2Config.from_mapping(
            feature_config["encoder"], Path(feature_config["_project_root"])
        )
        dino = DinoV2Config(**{**dino.__dict__, "device": args.device})
        cache_root = Path(protocol.input["prefix_token_cache"])
        if not cache_root.is_absolute():
            cache_root = project_root / cache_root
        builder = DinoPrefixCacheBuilder(
            Stage0Dataset(project_root, Path(args.raw_data_root).resolve()),
            dino,
            cache_root,
            prefix_blocks=10,
        )
        print(
            json.dumps(
                builder.build(
                    sequence_limit=args.sequence_limit,
                    shard_count=args.shard_count,
                    shard_index=args.shard_index,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return
    split_protocol = json.loads(
        (project_root / "02_benchmark_samples/splits.json").read_text(encoding="utf-8")
    )
    all_folds = [row["fold_id"] for row in split_protocol["folds"]]
    if args.command.startswith(("transformer-", "rkn-")):
        feature_cache = Path(protocol.input["feature_cache"])
        if not feature_cache.is_absolute():
            feature_cache = project_root / feature_cache
        trainer = E1TemporalTrainer(
            project_root,
            Path(args.raw_data_root).resolve(),
            protocol,
            FrameFeatureStore(feature_cache),
            device=args.device,
        )
        model_name = (
            "temporal_transformer"
            if args.command.startswith("transformer-")
            else "visual_rkn"
        )
        if args.command.endswith("-all"):
            folds = all_folds
            seeds = list(protocol.run["seeds"])
            sample_limit = None
            suffix = None
        elif args.command.endswith("-fold"):
            folds = [args.fold]
            seeds = [args.seed]
            sample_limit = None
            suffix = None
        else:
            folds = [args.fold]
            seeds = [args.seed]
            sample_limit = args.sample_limit
            suffix = "pilot"
        results = []
        pairs = _run_pairs(
            folds,
            seeds,
            shard_count=args.run_shard_count,
            shard_index=args.run_shard_index,
        )
        for fold_id, seed in pairs:
            result = trainer.fit(
                model_name,
                fold_id,
                seed,
                sample_limit=sample_limit,
                max_epochs=args.epochs,
                artifact_suffix=suffix,
            )
            results.append(asdict(result))
            print(json.dumps(asdict(result), sort_keys=True), flush=True)
        print(json.dumps({"runs": results}, indent=2, sort_keys=True))
        return
    trainer_class = (
        E1PrefixAdaptedTrainer
        if args.command.startswith("adapted-prefix-")
        else E1AdaptedTrainer
    )
    trainer = trainer_class(
        project_root,
        Path(args.raw_data_root).resolve(),
        protocol,
        device=args.device,
    )
    if args.command in {"adapted-all", "adapted-prefix-all"}:
        folds = all_folds
        seeds = list(protocol.run["seeds"])
        sample_limit = None
        suffix = None
    elif args.command in {"adapted-fold", "adapted-prefix-fold"}:
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = None
        suffix = None
    else:
        folds = [args.fold]
        seeds = [args.seed]
        sample_limit = args.sample_limit
        suffix = "pilot"
    results = []
    pairs = _run_pairs(
        folds,
        seeds,
        shard_count=args.run_shard_count,
        shard_index=args.run_shard_index,
    )
    for fold_id, seed in pairs:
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
