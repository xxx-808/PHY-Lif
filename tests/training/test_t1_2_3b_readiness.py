from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.t1_2_3b import verify_prerequisites
from physbelief.models.visual import TemporalGRUGaussian
from physbelief.training.forecast_data import ForecastFeatureDataset, FrameFeatureStore

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


@pytest.mark.parametrize(("task_id", "offsets"), TASKS.items())
def test_formal_protocol_is_frozen_and_authorized(task_id: str, offsets: tuple[int, int]) -> None:
    protocol = load_experiment_protocol(
        ROOT / f"configs/experiments/t1_2_3b/{task_id}.yaml"
    )
    assert protocol.experiment_id == "T1.2.3-B"
    assert protocol.status == "t1_2_3b_dinov3_protocol_v1_frozen"
    assert (protocol.task["horizon_frames"], protocol.task["window_frames"]) == offsets
    assert protocol.run["formal_training_allowed"] is True
    assert protocol.run["protocol_frozen_before_training"] is True
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.training["numerical_precision"]["cuda_features"] == "float16_autocast"
    assert protocol.training["numerical_precision"]["grad_scaler"] == "enabled_on_cuda"


def test_official_cache_prerequisites_are_complete() -> None:
    result = verify_prerequisites(ROOT)
    assert result["status"] == "passed"
    assert all(result["checks"].values())
    assert result["feature_rows"] == 177_539
    assert result["sequence_shards"] == 434


def test_matched_gru_parameter_count_and_positive_scale() -> None:
    model = TemporalGRUGaussian(
        384,
        256,
        2,
        dropout=0.1,
        head_hidden_dimension=128,
        minimum_scale=0.001,
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == 920_962
    location, scale = model(
        torch.randn(2, 16, 384), torch.ones(2, 16, dtype=torch.bool)
    )
    assert torch.isfinite(location).all()
    assert torch.isfinite(scale).all()
    assert torch.all(scale > 0)


def test_history_uses_only_authorized_ordered_frames() -> None:
    source = T1TrainingDataSource(ROOT, "h30_w09")
    table = source.for_fold("dev_fold_00").forecast_samples("train").slice(0, 2)
    store = FrameFeatureStore(
        ROOT / "artifacts/T1/shared/feature_cache/dinov3_vits16_lvd1689m_cls_fp32_v1"
    )
    dataset = ForecastFeatureDataset(table, store, mode="temporal_gru")
    features, _, _ = dataset[0]
    row = dataset.metadata(0)
    assert features.shape == (16, 384)
    assert row["history_end_frame"] == row["cutoff_frame"]
    assert row["history_end_frame"] - row["history_start_frame"] + 1 == 16
    assert row["target_start_frame"] > row["cutoff_frame"]


def test_pilot_protocol_cannot_authorize_formal_training() -> None:
    protocol = load_experiment_protocol(
        ROOT / "configs/experiments/t1_2_3b/pilot_ref_h09_w09.yaml"
    )
    assert protocol.status == "t1_2_3b_dinov3_pilot_v1_frozen"
    assert protocol.run["pilot_allowed"] is True
    assert protocol.run["formal_training_allowed"] is False


def test_cache_identity_matches_readiness_release() -> None:
    metadata = json.loads(
        (
            ROOT
            / "artifacts/T1/shared/feature_cache/dinov3_vits16_lvd1689m_cls_fp32_v1/cache_metadata.json"
        ).read_text()
    )
    assert metadata["feature_dtype"] == "float32"
    assert metadata["encoder"]["weights_sha256"] == (
        "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"
    )
    assert metadata["encoder"]["preprocessing_version"] == (
        "dinov3-lvd-square256-imagenet-v1"
    )
