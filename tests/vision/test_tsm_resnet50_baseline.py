from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.visual import VideoPooledGaussian
from physbelief.training.forecast_data import CutoffClipFeatureStore, ForecastFeatureDataset
from physbelief.vision.tsm_resnet50 import (
    TemporalShift,
    TSMResNet50Config,
    TSMResNet50VideoEncoder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config(device: str = "cpu") -> TSMResNet50Config:
    import yaml

    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs/features/tsm_resnet50_kinetics400_segment16.yaml").read_text()
    )["encoder"]
    raw["device"] = device
    return TSMResNet50Config.from_mapping(raw, PROJECT_ROOT)


def test_protocol_is_frozen_reference_natural_support() -> None:
    protocol = load_experiment_protocol(
        PROJECT_ROOT / "configs/experiments/e1_tsm_resnet50_video.yaml"
    )
    assert protocol.task["task_id"] == "ref_h09_w09"
    assert protocol.task["history_frames"] == 16
    assert protocol.task["horizon_frames"] == protocol.task["window_frames"] == 9
    assert protocol.evaluation["support"] == "natural"
    assert protocol.calibration["method"] == "none"
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.run["protocol_frozen_before_training"] is True


def test_temporal_shift_matches_official_bidirectional_reference() -> None:
    batch, segments, channels = 2, 4, 16
    values = torch.arange(batch * segments * channels, dtype=torch.float32).reshape(
        batch * segments, channels, 1, 1
    )
    observed = TemporalShift.shift(values, n_segment=segments, fold_div=8).reshape(
        batch, segments, channels, 1, 1
    )
    source = values.reshape(batch, segments, channels, 1, 1)
    expected = torch.zeros_like(source)
    fold = channels // 8
    expected[:, :-1, :fold] = source[:, 1:, :fold]
    expected[:, 1:, fold : 2 * fold] = source[:, :-1, fold : 2 * fold]
    expected[:, :, 2 * fold :] = source[:, :, 2 * fold :]
    assert torch.equal(observed, expected)
    assert torch.equal(observed[0], expected[0])
    assert torch.equal(observed[1], expected[1])
    assert not torch.equal(observed[0], observed[1])


def test_official_checkpoint_feature_model_freeze_bn_and_temporal_response() -> None:
    encoder = TSMResNet50VideoEncoder(_config("cpu"))
    assert encoder.feature_dim == 2048
    assert encoder.shift_module_count == 16
    assert encoder._model.fc.__class__.__name__ == "Identity"
    assert encoder.runtime_metadata["model_training"] is False
    assert encoder.runtime_metadata["trainable_backbone_parameters"] == 0
    frames = [np.full((120, 180, 3), index * 8, dtype=np.uint8) for index in range(16)]
    running_before = {
        name: value.clone()
        for name, value in encoder._model.state_dict().items()
        if "running_" in name
    }
    first = encoder.encode([frames])
    second = encoder.encode([frames])
    reverse = encoder.encode([list(reversed(frames))])
    running_after = encoder._model.state_dict()
    assert first.shape == (1, 2048)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, reverse)
    assert all(torch.equal(value, running_after[name]) for name, value in running_before.items())


def test_preprocess_layout_and_wrong_clip_length() -> None:
    encoder = TSMResNet50VideoEncoder(_config("cpu"))
    frames = [np.full((120, 180, 3), index, dtype=np.uint8) for index in range(16)]
    assert encoder.preprocess(frames).shape == (16, 3, 224, 224)
    try:
        encoder.preprocess(frames[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("wrong clip length was accepted")


def test_gaussian_head_shape_scale_gradient_and_parameter_count() -> None:
    model = VideoPooledGaussian(2048, (256, 128), dropout=0.1, minimum_scale=0.001)
    assert sum(parameter.numel() for parameter in model.parameters()) == 557_698
    features = torch.randn(4, 1, 2048)
    location, scale = model(features, torch.ones(4, 1, dtype=torch.bool))
    (location.square() + scale.square()).mean().backward()
    assert location.shape == scale.shape == (4,)
    assert bool(torch.isfinite(location).all() and torch.isfinite(scale).all())
    assert bool((scale > 0).all())
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_cutoff_store_supports_2048_dimension(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "features/p_001").mkdir(parents=True)
    feature = [float(index) for index in range(2048)]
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
        json.dumps({"feature_dimension": 2048, "index": {"sha256": "test"}})
    )
    store = CutoffClipFeatureStore(cache)
    assert store.feature_dim == 2048
    assert store.history("p_001", "s_001", 0, 15).shape == (1, 2048)


def test_dataset_enforces_cutoff_and_uses_one_clip_feature() -> None:
    class Store:
        def history(self, participant, sequence, start, end):
            assert (participant, sequence, start, end) == ("p", "s", 0, 15)
            return np.zeros((1, 2048), dtype=np.float32)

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
    feature, _, _ = ForecastFeatureDataset(table, Store(), mode="video_pooled")[0]
    assert feature.shape == (1, 2048)
