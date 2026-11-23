from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.visual import VideoPooledGaussian
from physbelief.training.forecast_data import CutoffClipFeatureStore, ForecastFeatureDataset
from physbelief.vision.r2plus1d18 import R2Plus1D18Config, R2Plus1D18VideoEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config(device: str = "cpu") -> R2Plus1D18Config:
    import yaml

    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs/features/r2plus1d18_kinetics400_v1_video.yaml").read_text()
    )["encoder"]
    raw["device"] = device
    return R2Plus1D18Config.from_mapping(raw, PROJECT_ROOT)


def test_protocol_is_reference_natural_support_and_frozen_before_training() -> None:
    protocol = load_experiment_protocol(
        PROJECT_ROOT / "configs/experiments/e1_r2plus1d18_video.yaml"
    )
    assert protocol.task["task_id"] == "ref_h09_w09"
    assert protocol.task["history_frames"] == 16
    assert protocol.task["horizon_frames"] == 9
    assert protocol.task["window_frames"] == 9
    assert protocol.evaluation["support"] == "natural"
    assert protocol.calibration["method"] == "none"
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.run["protocol_frozen_before_training"] is True


def test_gaussian_head_shape_scale_gradient_and_parameter_count() -> None:
    model = VideoPooledGaussian(512, (256, 128), dropout=0.1, minimum_scale=0.001)
    assert sum(parameter.numel() for parameter in model.parameters()) == 164_482
    features = torch.randn(4, 1, 512)
    location, scale = model(features, torch.ones(4, 1, dtype=torch.bool))
    (location.square() + scale.square()).mean().backward()
    assert location.shape == scale.shape == (4,)
    assert bool(torch.isfinite(location).all() and torch.isfinite(scale).all())
    assert bool((scale > 0).all())


def test_official_encoder_load_classifier_removal_freeze_eval_and_determinism() -> None:
    config = _config("cpu")
    if not config.weights_path.is_file():
        pytest.skip("official R(2+1)D-18 checkpoint is not available at configured path")
    encoder = R2Plus1D18VideoEncoder(config)
    assert encoder.feature_dim == 512
    assert encoder._model.fc.__class__.__name__ == "Identity"
    assert encoder.runtime_metadata["model_training"] is False
    assert encoder.runtime_metadata["trainable_backbone_parameters"] == 0
    frames = [np.full((120, 180, 3), index, dtype=np.uint8) for index in range(16)]
    clip = encoder.preprocess(frames)
    assert clip.shape == (3, 16, 112, 112)
    first = encoder.encode([frames])
    running_before = {
        name: value.clone()
        for name, value in encoder._model.state_dict().items()
        if "running_" in name
    }
    second = encoder.encode([frames])
    running_after = encoder._model.state_dict()
    assert first.shape == (1, 512)
    assert np.array_equal(first, second)
    assert all(torch.equal(value, running_after[name]) for name, value in running_before.items())


def test_preprocess_is_ordered_and_rejects_wrong_length() -> None:
    config = _config("cpu")
    if not config.weights_path.is_file():
        pytest.skip("official R(2+1)D-18 checkpoint is not available at configured path")
    encoder = R2Plus1D18VideoEncoder(config)
    frames = [np.full((120, 180, 3), index * 8, dtype=np.uint8) for index in range(16)]
    forward = encoder.preprocess(frames)
    reverse = encoder.preprocess(list(reversed(frames)))
    assert not torch.equal(forward, reverse)
    try:
        encoder.preprocess(frames[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("wrong clip length was accepted")


def test_cutoff_store_supports_metadata_declared_512_dimension(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "features/p_001").mkdir(parents=True)
    feature = [float(index) for index in range(512)]
    pq.write_table(
        pa.Table.from_pylist(
            [{"cutoff_frame": 15, "history_start_frame": 0, "feature": feature}]
        ),
        cache / "features/p_001/s_001.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [{
                "participant": "p_001",
                "sequence": "s_001",
                "status": "complete",
                "shard_path": "features/p_001/s_001.parquet",
            }]
        ),
        cache / "shard_inventory.parquet",
    )
    (cache / "cache_metadata.json").write_text(
        json.dumps({"feature_dimension": 512, "index": {"sha256": "test"}})
    )
    store = CutoffClipFeatureStore(cache)
    assert store.feature_dim == 512
    assert store.history("p_001", "s_001", 0, 15).shape == (1, 512)


def test_dataset_enforces_history_cutoff_and_uses_one_clip_feature(tmp_path: Path) -> None:
    class Store:
        def history(self, participant, sequence, start, end):
            assert (participant, sequence, start, end) == ("p", "s", 0, 15)
            return np.zeros((1, 512), dtype=np.float32)

    table = pa.Table.from_pylist(
        [{
            "sample_id": "x",
            "participant": "p",
            "sequence": "s",
            "fold_id": "dev_fold_00",
            "split": "validation",
            "history_start_frame": 0,
            "history_end_frame": 15,
            "cutoff_frame": 15,
            "target_start_frame": 16,
            "target_end_frame": 24,
            "target_force_N": 1.0,
        }]
    )
    dataset = ForecastFeatureDataset(table, Store(), mode="video_pooled")
    feature, _, _ = dataset[0]
    assert feature.shape == (1, 512)
