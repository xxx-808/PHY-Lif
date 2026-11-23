"""Train the shared Gaussian head on the frozen VideoMAE clip cache."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import sha256_file
from physbelief.experiments.run_record import RunRecord, write_run_record
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import CutoffClipFeatureStore
from physbelief.vision.videomae_cache import ARTIFACT, CACHE_ID


def complete_provenance(root: Path, directory: Path, metadata: dict) -> None:
    """Supply model-specific implementation identity to the shared v2 run record."""
    path = directory / "run.json"
    row = json.loads(path.read_text())
    record = row["reproducibility"]["pretrained_model"]
    implementation = "src/physbelief/vision/videomae.py"
    record["implementation"] = {
        "path": implementation,
        "bytes": (root / implementation).stat().st_size,
        "sha256": sha256_file(root / implementation),
    }
    record["transformers_runtime"] = metadata["encoder"]["runtime"]
    record["encoder_loading_audit"] = metadata["encoder"]["loading_audit"]
    record["model_files_sha256"] = metadata["encoder"]["model_files_sha256"]
    record["source_files_sha256"] = metadata["encoder"]["source_files_sha256"]
    write_run_record(path, RunRecord(**row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "train-fold", "train-fold-all", "train-all"])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--config", default="configs/experiments/e1_videomae_vitb_video.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-limit", type=int, default=512)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--allow-formal-training", action="store_true")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    protocol = load_experiment_protocol(root / args.config)
    if protocol.status != "e1_videomae_vitb_video_protocol_v1_frozen":
        raise RuntimeError("VideoMAE requires its frozen E1 protocol")
    formal = args.command != "smoke"
    if formal and (not args.allow_formal_training or not protocol.run["formal_training_allowed"]):
        raise RuntimeError("formal VideoMAE training requires authorization and completed gates")
    if formal and args.epochs is not None:
        raise ValueError("formal training budget is fixed by the protocol")
    store = CutoffClipFeatureStore(root / protocol.input["feature_cache"])
    if (
        store.feature_dim != 768
        or store.metadata.get("cache_id") != CACHE_ID
        or store.metadata.get("unique_physical_cutoffs") != 167123
    ):
        raise RuntimeError("VideoMAE cache identity/dimension/completeness mismatch")
    if formal:
        comparison = json.loads((store.cache_root / "direct_cache_comparison.json").read_text())
        gates = json.loads((root / ARTIFACT / "engineering/readiness.json").read_text())
        if (
            comparison["status"] != "pass"
            or gates["status"] != "pass"
            or gates["config_hash"] != protocol.config_hash
        ):
            raise RuntimeError("VideoMAE numerical/readiness gates have not passed")
    trainer = E1VisualTrainer(
        root, Path(args.raw_data_root).resolve(), protocol, store, device=args.device
    )
    if sum(p.numel() for p in trainer._model("video_pooled").parameters()) != 230018:
        raise RuntimeError("unexpected shared Gaussian head")
    splits = json.loads((root / "02_benchmark_samples/splits.json").read_text())
    folds = [x["fold_id"] for x in splits["folds"]] if args.command == "train-all" else [args.fold]
    seeds = (
        protocol.run["seeds"] if args.command in ["train-all", "train-fold-all"] else [args.seed]
    )
    for fold in folds:
        for seed in seeds:
            result = trainer.fit(
                "video_pooled",
                fold,
                seed,
                sample_limit=None if formal else args.sample_limit,
                max_epochs=args.epochs,
                artifact_suffix=None if formal else "smoke",
            )
            complete_provenance(root, Path(result.artifact_dir), store.metadata)
            print(json.dumps(asdict(result)), flush=True)


if __name__ == "__main__":
    main()
