from __future__ import annotations

import json
from pathlib import Path

from physbelief.evaluation.t1_vjepa21 import (
    FOLDS,
    SEEDS,
    TASKS,
    _formal_run_dir,
)
from physbelief.experiments.protocols import load_experiment_protocol

ROOT = Path(__file__).resolve().parents[2]


def test_all_formal_runs_have_complete_hashed_artifacts() -> None:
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
    count = 0
    for task in TASKS:
        protocol = load_experiment_protocol(
            ROOT / f"configs/experiments/t1_2_4b/{task}.yaml"
        )
        for fold in FOLDS:
            for seed in SEEDS:
                directory = _formal_run_dir(ROOT, task, fold, seed)
                assert required <= {path.name for path in directory.iterdir()}
                run = json.loads((directory / "run.json").read_text())
                assert run["experiment_id"] == "T1.2.4-B"
                assert run["reproducibility"]["configuration"]["canonical_hash"] == (
                    protocol.config_hash
                )
                assert run["reproducibility"]["artifacts"]["status"] == "complete"
                count += 1
    assert count == 105


def test_vjepa_protocol_preserves_raw_calibration_isolation() -> None:
    for task in TASKS:
        protocol = load_experiment_protocol(
            ROOT / f"configs/experiments/t1_2_4b/{task}.yaml"
        )
        assert protocol.calibration["method"] == "none"
        assert protocol.calibration["model_selection_access"] == "forbidden"
        assert protocol.training["checkpoint_metric"] == "validation_raw_crps"
