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
from physbelief.vision.mvit_v2_s import MViTV2SConfig, MViTV2SVideoEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = PROJECT_ROOT / "artifacts/E1/shared/encoders/mvit_v2_s/weights/mvit_v2_s-ae3be167.pth"


def _config(device: str = "cpu") -> MViTV2SConfig:
    import yaml

    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs/features/mvit_v2_s_kinetics400_v1_video.yaml").read_text()
    )["encoder"]
    raw["device"] = device
    return MViTV2SConfig.from_mapping(raw, PROJECT_ROOT)


def test_protocol_is_reference_natural_support_and_frozen_before_training() -> None:
    protocol = load_experiment_protocol(PROJECT_ROOT / "configs/experiments/e1_mvit_v2_s_video.yaml")
    assert protocol.task["task_id"] == "ref_h09_w09"
    assert protocol.task["history_frames"] == 16
    assert protocol.task["horizon_frames"] == 9
    assert protocol.task["window_frames"] == 9
    assert protocol.evaluation["support"] == "natural"
    assert protocol.evaluation["aggregation"] == "episode_then_seed_then_validation_participant_macro"
    assert protocol.calibration["method"] == "none"
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.run["protocol_frozen_before_training"] is True


def test_gaussian_head_shape_scale_gradient_and_parameter_count() -> None:
    model = VideoPooledGaussian(768, (256, 128), dropout=0.1, minimum_scale=0.001)
    assert sum(parameter.numel() for parameter in model.parameters()) == 230_018
    features = torch.randn(4, 1, 768)
    location, scale = model(features, torch.ones(4, 1, dtype=torch.bool))
    (location.square() + scale.square()).mean().backward()
    assert location.shape == scale.shape == (4,)
    assert bool(torch.isfinite(location).all() and torch.isfinite(scale).all())
    assert bool((scale > 0).all())
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_official_encoder_strict_load_classifier_removal_freeze_and_head_identity() -> None:
    if not WEIGHTS.is_file():
        return
    encoder = MViTV2SVideoEncoder(_config("cpu"))
    assert encoder.feature_dim == 768
    assert isinstance(encoder._model.head, torch.nn.Identity)
    assert encoder.runtime_metadata["model_training"] is False
    assert encoder.runtime_metadata["trainable_backbone_parameters"] == 0
    assert sum(parameter.numel() for parameter in encoder._model.parameters()) == 34_230_144
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    assert torch.equal(encoder._classification_head[-1].weight, state["head.1.weight"])
    assert torch.equal(encoder._classification_head[-1].bias, state["head.1.bias"])
    features = np.arange(2 * 768, dtype=np.float32).reshape(2, 768) / 768.0
    reconstructed = encoder.reconstruct_logits(features)
    expected = torch.nn.functional.linear(
        torch.from_numpy(features), state["head.1.weight"], state["head.1.bias"]
    ).numpy()
    assert np.array_equal(reconstructed, expected)


def test_official_preprocess_shape_order_and_wrong_length() -> None:
    if not WEIGHTS.is_file():
        return
    encoder = MViTV2SVideoEncoder(_config("cpu"))
    frames = [np.full((240, 320, 3), index * 8, dtype=np.uint8) for index in range(16)]
    forward = encoder.preprocess(frames)
    reverse = encoder.preprocess(list(reversed(frames)))
    assert forward.shape == (3, 16, 224, 224)
    assert not torch.equal(forward, reverse)
    try:
        encoder.preprocess(frames[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("wrong clip length was accepted")


def test_cutoff_store_supports_metadata_declared_768_dimension(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "features/p_001").mkdir(parents=True)
    feature = [float(index) for index in range(768)]
    pq.write_table(
        pa.Table.from_pylist(
            [{"cutoff_frame": 15, "history_start_frame": 0, "feature": feature}]
        ),
        cache / "features/p_001/s_001.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "participant": "p_001",
                    "sequence": "s_001",
                    "status": "complete",
                    "shard_path": "features/p_001/s_001.parquet",
                }
            ]
        ),
        cache / "shard_inventory.parquet",
    )
    (cache / "cache_metadata.json").write_text(
        json.dumps({"feature_dimension": 768, "index": {"sha256": "test"}})
    )
    store = CutoffClipFeatureStore(cache)
    assert store.feature_dim == 768
    assert store.history("p_001", "s_001", 0, 15).shape == (1, 768)


def test_dataset_enforces_history_cutoff_and_uses_one_clip_feature() -> None:
    class Store:
        def history(self, participant, sequence, start, end):
            assert (participant, sequence, start, end) == ("p", "s", 0, 15)
            return np.zeros((1, 768), dtype=np.float32)

    table = pa.Table.from_pylist(
        [
            {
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
            }
        ]
    )
    dataset = ForecastFeatureDataset(table, Store(), mode="video_pooled")
    feature, _, _ = dataset[0]
    assert feature.shape == (1, 768)
