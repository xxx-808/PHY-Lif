"""Run the frozen T1.2.4-B V-JEPA 2.1 pooled-video forecasting protocol."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.evaluation.t1_gmm import _verify_hash_release
from physbelief.evaluation.t1_nonvisual import _verify_run_artifacts
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_visual import E1VisualTrainer
from physbelief.training.forecast_data import CutoffClipFeatureStore

FOLDS = tuple(f"dev_fold_{index:02d}" for index in range(7))
SEEDS = (0, 1, 2)
TASKS = ("ref_h09_w09", "h18_w09", "h30_w09", "h09_w01", "h09_w03")
FORMAL_STATUS = "t1_2_4b_vjepa21_protocol_v1_frozen"
CACHE_RELEASE = "artifacts/T1/t1-2-4b0-vjepa21-cache-v1"
CACHE = "artifacts/T1/shared/feature_cache/vjepa21_vitb384_clip16_meanpool_fp32_v1"
WEIGHTS_SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def verify_prerequisites(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    release = _verify_hash_release(root, CACHE_RELEASE)
    gate = json.loads((root / CACHE_RELEASE / "completion_gate.json").read_text())
    metadata = json.loads((root / CACHE / "cache_metadata.json").read_text())
    checks = {
        "cache_release_hashes": release["status"] == "passed",
        "cache_completion_gate": gate.get("status") == "passed"
        and gate.get("passed") == 14
        and gate.get("formal_training_performed") is False,
        "cache_complete": metadata.get("status") == "complete",
        "cache_identity": metadata.get("cache_id")
        == "vjepa21_vitb384_clip16_meanpool_fp32_v1",
        "cache_coverage": metadata.get("unique_physical_cutoffs") == 167_123
        and metadata.get("sequence_shards") == 434,
        "cache_dtype_dimension": metadata.get("feature_dtype") == "float32"
        and metadata.get("feature_dimension") == 768,
        "encoder_weights": metadata["encoder"].get("checkpoint_sha256")
        == WEIGHTS_SHA256,
        "encoder_frozen_eval": metadata["encoder"].get("frozen") is True
        and metadata["encoder"].get("eval_mode") is True,
        "source_histories": metadata.get("clip_frames") == 16
        and metadata.get("sampling_stride") == 1
        and metadata.get("temporal_order") == "chronological",
        "extraction_failures": metadata.get("failed_extractions") == 0,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "release": release,
        "cache_root": str(root / CACHE),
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
    result = json.loads((artifact_dir / "result.json").read_text())
    result["existing_run_reused_after_hash_verification"] = True
    return result


def _artifact_dir(root: Path, protocol, fold_id: str, seed: int) -> Path:
    return (
        root
        / protocol.run["artifact_root"]
        / "models"
        / "video_pooled"
        / fold_id
        / f"seed_{seed}"
    )


def _run_training(args: argparse.Namespace, root: Path) -> None:
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    protocol = load_experiment_protocol(config)
    if protocol.experiment_id != "T1.2.4-B" or protocol.status != FORMAL_STATUS:
        raise RuntimeError("runner requires the frozen formal T1.2.4-B protocol")
    prerequisite = verify_prerequisites(root)
    if prerequisite["status"] != "passed":
        raise RuntimeError(f"T1.2.4-B prerequisites failed: {prerequisite['checks']}")
    source = T1TrainingDataSource(root, str(protocol.task["task_id"]))
    store = CutoffClipFeatureStore(root / protocol.input["feature_cache"])
    trainer = E1VisualTrainer(
        root,
        Path(args.raw_data_root).resolve(),
        protocol,
        store,
        device=args.device,
        data_source=source,
    )
    parameter_count = sum(
        parameter.numel() for parameter in trainer._model("video_pooled").parameters()
    )
    if parameter_count != 230_018:
        raise RuntimeError(f"unexpected pooled-video head parameter count: {parameter_count}")
    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "status": "ready",
                    "task": source.task,
                    "config_hash": protocol.config_hash,
                    "protocol_status": protocol.status,
                    "parameter_count": parameter_count,
                    "frozen_encoder_parameter_count": 86_833_152,
                    "prerequisites": prerequisite,
                    "formal_training_allowed": bool(
                        protocol.run.get("formal_training_allowed")
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if not args.allow_formal_training:
        raise RuntimeError("formal T1.2.4-B training requires --allow-formal-training")
    if not protocol.run.get("formal_training_allowed", False):
        raise RuntimeError("this configuration forbids formal training")
    folds = FOLDS if args.command == "train-all" else (args.fold,)
    seeds = SEEDS if args.command == "train-all" else (args.seed,)
    results = []
    for fold_id in folds:
        for seed in seeds:
            artifact_dir = _artifact_dir(root, protocol, fold_id, seed)
            existing = _completed_result(root, artifact_dir)
            if existing is not None:
                results.append(existing)
                print(json.dumps(existing, sort_keys=True), flush=True)
                continue
            row = asdict(trainer.fit("video_pooled", fold_id, seed))
            results.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    print(json.dumps({"runs": results}, indent=2, sort_keys=True))


def _launch_all(args: argparse.Namespace, root: Path) -> None:
    if not args.allow_formal_training:
        raise RuntimeError("launch-all requires --allow-formal-training")
    prerequisite = verify_prerequisites(root)
    if prerequisite["status"] != "passed":
        raise RuntimeError(f"T1.2.4-B prerequisites failed: {prerequisite['checks']}")
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if len(devices) < len(TASKS):
        raise ValueError("launch-all requires at least five CUDA devices")
    launcher = root / "artifacts/T1/t1-2-4b/launcher"
    launcher.mkdir(parents=True, exist_ok=True)
    processes = []
    for task, device in zip(TASKS, devices, strict=True):
        config = root / f"configs/experiments/t1_2_4b/{task}.yaml"
        protocol = load_experiment_protocol(config)
        if not protocol.run.get("formal_training_allowed"):
            raise RuntimeError(f"formal training is not authorized for {task}")
        command = [
            sys.executable,
            "-m",
            "physbelief.experiments.t1_2_4b",
            "train-all",
            "--config",
            str(config),
            "--project-root",
            str(root),
            "--raw-data-root",
            str(Path(args.raw_data_root).resolve()),
            "--device",
            device,
            "--allow-formal-training",
        ]
        log_path = launcher / f"{task}.log"
        handle = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=root,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONPATH": str(root / "src")},
        )
        handle.close()
        processes.append(
            {
                "task": task,
                "device": device,
                "pid": process.pid,
                "log": str(log_path.relative_to(root)),
                "command": command,
            }
        )
    state = {
        "status": "started",
        "started_unix": time.time(),
        "protocol_status": FORMAL_STATUS,
        "planned_runs": len(TASKS) * len(FOLDS) * len(SEEDS),
        "processes": processes,
        "prerequisites": prerequisite,
    }
    _write_json_atomic(launcher / "launch_state.json", state)
    print(json.dumps(state, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("inspect", "train-fold", "train-all", "launch-all")
    )
    parser.add_argument("--config")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--raw-data-root", default="../Phy-data")
    parser.add_argument("--fold", default="dev_fold_00")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4")
    parser.add_argument("--allow-formal-training", action="store_true")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    if args.command == "launch-all":
        _launch_all(args, root)
    else:
        if not args.config:
            parser.error("--config is required unless command is launch-all")
        _run_training(args, root)


if __name__ == "__main__":
    main()
