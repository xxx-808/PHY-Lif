"""Run the frozen T1.2.3-B official DINOv3 forecasting protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.evaluation.t1_gmm import _verify_hash_release
from physbelief.evaluation.t1_nonvisual import _verify_run_artifacts
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import FrameFeatureStore

FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
SEEDS = (0, 1, 2)
FORMAL_STATUS = "t1_2_3b_dinov3_protocol_v1_frozen"
PILOT_STATUS = "t1_2_3b_dinov3_pilot_v1_frozen"
READINESS_RELEASE = "artifacts/T1/t1-2-3a-dinov3-readiness-v2"
CACHE = "artifacts/T1/shared/feature_cache/dinov3_vits16_lvd1689m_cls_fp32_v1"
ENCODER_FINGERPRINT = "605694af62b9b5a567c7cdc91b9f046976da060d42fe34ef3e7815ea1484bc7d"
WEIGHTS_SHA256 = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"


def verify_prerequisites(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    readiness = _verify_hash_release(root, READINESS_RELEASE)
    gate = json.loads(
        (root / READINESS_RELEASE / "completion_gate.json").read_text(encoding="utf-8")
    )
    cache_root = root / CACHE
    metadata = json.loads((cache_root / "cache_metadata.json").read_text(encoding="utf-8"))
    manifest = pq.read_table(
        cache_root / "feature_manifest.parquet",
        columns=["participant", "sequence", "expected_frames", "cached_frames", "status"],
    )
    rows = manifest.to_pylist()
    checks = {
        "readiness_release_hashes": readiness["status"] == "passed",
        "readiness_completion_gate": (
            gate.get("status") == "passed"
            and gate.get("passed") == 12
            and gate.get("failed") == 0
            and gate.get("ready_for_formal_training") is True
        ),
        "cache_version": metadata.get("cache_version") == "physbelief-frame-feature-cache-v1",
        "cache_encoder_fingerprint": metadata.get("encoder_fingerprint") == ENCODER_FINGERPRINT,
        "cache_weights": metadata["encoder"].get("weights_sha256") == WEIGHTS_SHA256,
        "cache_preprocessing": (
            metadata["encoder"].get("preprocessing_version")
            == "dinov3-lvd-square256-imagenet-v1"
        ),
        "cache_dtype_dimension": (
            metadata.get("feature_dtype") == "float32"
            and metadata["encoder"].get("feature_dim") == 384
        ),
        "cache_manifest_complete": (
            len(rows) == 434
            and sum(int(row["cached_frames"]) for row in rows) == 177_539
            and all(row["expected_frames"] == row["cached_frames"] for row in rows)
            and all(row["status"] == "complete" for row in rows)
        ),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "readiness": readiness,
        "cache_root": str(cache_root),
        "encoder_fingerprint": metadata.get("encoder_fingerprint"),
        "feature_rows": sum(int(row["cached_frames"]) for row in rows),
        "sequence_shards": len(rows),
    }


def _completed_result(root: Path, artifact_dir: Path) -> dict[str, Any] | None:
    required = {
        "best.pt",
        "validation_raw.parquet",
        "calibration_raw.parquet",
        "training_history.json",
        "metrics.json",
        "calibration.json",
        "result.json",
        "run.json",
    }
    if not all((artifact_dir / name).is_file() for name in required):
        return None
    failures = _verify_run_artifacts(root, artifact_dir)
    if failures:
        raise RuntimeError(f"existing run is incomplete or mismatched: {failures}")
    result = json.loads((artifact_dir / "result.json").read_text(encoding="utf-8"))
    result["existing_run_reused_after_hash_verification"] = True
    return result


def _artifact_dir(root: Path, protocol, fold_id: str, seed: int) -> Path:
    return (
        root
        / protocol.run["artifact_root"]
        / "models"
        / "temporal_gru"
        / fold_id
        / f"seed_{seed}"
    )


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
    if protocol.experiment_id != "T1.2.3-B":
        raise RuntimeError("T1.2.3-B runner requires its own experiment configuration")
    prerequisite = verify_prerequisites(root)
    if prerequisite["status"] != "passed":
        raise RuntimeError(f"T1.2.3-B prerequisites failed: {prerequisite['checks']}")
    is_pilot = protocol.status == PILOT_STATUS
    if not is_pilot and protocol.status != FORMAL_STATUS:
        raise RuntimeError("runner requires a frozen pilot or formal T1.2.3-B protocol")

    task_id = str(protocol.task["task_id"])
    source = T1TrainingDataSource(root, task_id)
    cache_root = root / protocol.input["feature_cache"]
    store = FrameFeatureStore(cache_root)
    trainer = E1VisualTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
        data_source=source,
    )
    parameter_count = sum(parameter.numel() for parameter in trainer._model("temporal_gru").parameters())
    if parameter_count != 920_962:
        raise RuntimeError(f"unexpected GRU/head parameter count: {parameter_count}")

    if args.command == "inspect":
        print(json.dumps({
            "status": "ready",
            "task": source.task,
            "config_hash": protocol.config_hash,
            "protocol_status": protocol.status,
            "parameter_count": parameter_count,
            "frozen_encoder_parameter_count": 21_601_152,
            "prerequisites": prerequisite,
            "formal_training_allowed": bool(protocol.run.get("formal_training_allowed")),
        }, indent=2, sort_keys=True))
        return

    if args.command == "pilot":
        if not is_pilot or not protocol.run.get("pilot_allowed", False):
            raise RuntimeError("pilot requires the isolated frozen pilot configuration")
        folds, seeds = ("dev_fold_00",), (0,)
    else:
        if is_pilot:
            raise RuntimeError("pilot configuration cannot run the formal matrix")
        if not args.allow_formal_training:
            raise RuntimeError("formal T1.2.3-B training requires --allow-formal-training")
        if not protocol.run.get("formal_training_allowed", False):
            raise RuntimeError("this configuration forbids formal training")
        folds = FOLDS if args.command == "train-all" else (args.fold,)
        seeds = SEEDS if args.command == "train-all" else (args.seed,)

    results: list[dict[str, Any]] = []
    for fold_id in folds:
        for seed in seeds:
            artifact_dir = _artifact_dir(root, protocol, fold_id, seed)
            existing = _completed_result(root, artifact_dir)
            if existing is not None:
                results.append(existing)
                print(json.dumps(existing, sort_keys=True), flush=True)
                continue
            result = trainer.fit("temporal_gru", fold_id, seed)
            row = asdict(result)
            results.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
