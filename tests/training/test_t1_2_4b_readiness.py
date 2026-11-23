from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.t1_2_4b import verify_prerequisites
from physbelief.models.visual import VideoPooledGaussian
from physbelief.training.forecast_data import (
    CutoffClipFeatureStore,
    ForecastFeatureDataset,
)

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


def test_formal_protocols_are_frozen() -> None:
    for task_id, offsets in TASKS.items():
        protocol = load_experiment_protocol(
            ROOT / f"configs/experiments/t1_2_4b/{task_id}.yaml"
        )
        assert protocol.experiment_id == "T1.2.4-B"
        assert protocol.status == "t1_2_4b_vjepa21_protocol_v1_frozen"
        assert (protocol.task["horizon_frames"], protocol.task["window_frames"]) == offsets
        assert protocol.run["formal_training_allowed"] is True
        assert protocol.run["protocol_frozen_before_training"] is True
        assert protocol.run["seeds"] == [0, 1, 2]


def test_b0_prerequisites_are_complete() -> None:
    result = verify_prerequisites(ROOT)
    assert result["status"] == "passed"
    assert all(result["checks"].values())


def test_video_head_parameter_count_and_positive_scale() -> None:
    model = VideoPooledGaussian()
    assert sum(parameter.numel() for parameter in model.parameters()) == 230_018
    location, scale = model(torch.randn(2, 1, 768), torch.ones(2, 1, dtype=torch.bool))
    assert torch.isfinite(location).all()
    assert torch.isfinite(scale).all()
    assert torch.all(scale > 0)


def test_cache_lookup_uses_authorized_physical_cutoff() -> None:
    source = T1TrainingDataSource(ROOT, "h30_w09")
    table = source.for_fold("dev_fold_00").forecast_samples("train").slice(0, 2)
    store = CutoffClipFeatureStore(
        ROOT
        / "artifacts/T1/shared/feature_cache/vjepa21_vitb384_clip16_meanpool_fp32_v1"
    )
    dataset = ForecastFeatureDataset(table, store, mode="video_pooled")
    features, _, _ = dataset[0]
    row = dataset.metadata(0)
    assert features.shape == (1, 768)
    assert np.isfinite(features).all()
    assert row["history_end_frame"] == row["cutoff_frame"]
    assert row["history_end_frame"] - row["history_start_frame"] + 1 == 16
    assert row["target_start_frame"] > row["cutoff_frame"]
