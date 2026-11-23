from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.visual import VideoPooledGaussian
from physbelief.training.forecast_data import CutoffClipFeatureStore, ForecastFeatureDataset
from physbelief.vision.slowfast_r50 import (
    SlowFastR50Config,
    SlowFastR50VideoEncoder,
    slow_indices,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _config() -> SlowFastR50Config:
    import yaml

    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs/features/slowfast_r50_kinetics400_video.yaml").read_text()
    )["encoder"]
    raw["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    raw["batch_autocast"] = torch.cuda.is_available()
    return SlowFastR50Config.from_mapping(raw, PROJECT_ROOT)


@lru_cache(maxsize=1)
def _encoder() -> SlowFastR50VideoEncoder:
    return SlowFastR50VideoEncoder(_config())


def test_protocol_is_frozen_reference_natural_support() -> None:
    protocol = load_experiment_protocol(
        PROJECT_ROOT / "configs/experiments/e1_slowfast_r50_video.yaml"
    )
    assert protocol.task["task_id"] == "ref_h09_w09"
    assert protocol.task["history_frames"] == 16
    assert protocol.task["horizon_frames"] == protocol.task["window_frames"] == 9
    assert protocol.evaluation["support"] == "natural"
    assert protocol.calibration["method"] == "none"
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.run["protocol_frozen_before_training"] is True


def test_pathway_packing_is_endpoint_inclusive_and_ordered() -> None:
    assert slow_indices(16, 4) == (0, 5, 10, 15)
    encoder = _encoder()
    fast = torch.arange(2 * 3 * 16, dtype=torch.float32).reshape(2, 3, 16, 1, 1)
    slow, packed_fast = encoder.pack_pathways(fast)
    assert torch.equal(packed_fast, fast)
    assert torch.equal(slow, fast[:, :, [0, 5, 10, 15]])
    assert not torch.equal(slow[0], slow[1])


def test_official_checkpoint_fusion_short_forward_and_freeze() -> None:
    encoder = _encoder()
    assert encoder.feature_dim == 2304
    assert encoder.backbone_parameter_count == 33_644_488
    assert encoder.fusion_module_count == 4
    assert encoder.runtime_metadata["trainable_backbone_parameters"] == 0
    observed = []
    handles = [module.register_forward_hook(lambda _m, _i, output: observed.append(
        [tuple(value.shape) for value in output]
    )) for module in encoder._fusion_modules]
    try:
        device = encoder._device
        with torch.inference_mode():
            pathways = encoder.final_pathway_features(torch.randn(2, 3, 16, 64, 64, device=device))
            pooled = encoder.pool_pathways(pathways)
    finally:
        for handle in handles:
            handle.remove()
    assert len(observed) == 4
    assert [shapes[0][2] for shapes in observed] == [4, 4, 4, 4]
    assert [shapes[1][2] for shapes in observed] == [16, 16, 16, 16]
    assert [shapes[0][1] for shapes in observed] == [80, 320, 640, 1280]
    assert [shapes[1][1] for shapes in observed] == [8, 32, 64, 128]
    assert tuple(pathways[0].shape[:3]) == (2, 2048, 4)
    assert tuple(pathways[1].shape[:3]) == (2, 256, 16)
    assert tuple(pooled.shape) == (2, 2304)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native verification needs GPU memory")
def test_native_32_8_adaptive_pool_matches_official_pool() -> None:
    encoder = _encoder()
    clips = torch.randn(1, 3, 32, 224, 224)
    assert encoder.native_pool_equivalence(clips) < 1e-5


def test_preprocess_layout_and_determinism() -> None:
    encoder = _encoder()
    frames = [np.full((120, 180, 3), index * 8, dtype=np.uint8) for index in range(16)]
    first = encoder.preprocess(frames)
    second = encoder.preprocess(frames)
    assert tuple(first.shape) == (3, 16, 256, 256)
    assert torch.equal(first, second)
    with pytest.raises(ValueError):
        encoder.preprocess(frames[:-1])


def test_gaussian_head_scale_gradient_and_parameter_count() -> None:
    model = VideoPooledGaussian(2304, (256, 128), dropout=0.1, minimum_scale=0.001)
    assert sum(parameter.numel() for parameter in model.parameters()) == 623_234
    features = torch.randn(4, 1, 2304)
    location, scale = model(features, torch.ones(4, 1, dtype=torch.bool))
    (location.square() + scale.square()).mean().backward()
    assert location.shape == scale.shape == (4,)
    assert bool(torch.isfinite(location).all() and torch.isfinite(scale).all())
    assert bool((scale > 0).all())
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_cutoff_store_and_dataset_preserve_one_authorized_clip(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "features/p_001").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{
            "cutoff_frame": 15,
            "history_start_frame": 0,
            "feature": [float(index) for index in range(2304)],
        }]),
        cache / "features/p_001/s_001.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{
            "participant": "p_001", "sequence": "s_001", "status": "complete",
            "shard_path": "features/p_001/s_001.parquet",
        }]),
        cache / "shard_inventory.parquet",
    )
    (cache / "cache_metadata.json").write_text(
        json.dumps({"feature_dimension": 2304, "index": {"sha256": "test"}})
    )
    store = CutoffClipFeatureStore(cache)
    table = pa.Table.from_pylist([{
        "sample_id": "x", "participant": "p_001", "sequence": "s_001",
        "fold_id": "dev_fold_00", "split": "validation",
        "history_start_frame": 0, "history_end_frame": 15, "cutoff_frame": 15,
        "target_start_frame": 16, "target_end_frame": 24, "target_force_N": 1.0,
    }])
    feature, _, _ = ForecastFeatureDataset(table, store, mode="video_pooled")[0]
    assert feature.shape == (1, 2304)
