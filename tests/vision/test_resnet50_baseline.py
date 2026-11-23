from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.visual import StaticRGBGaussian
from physbelief.vision.cli import load_feature_config
from physbelief.vision.resnet50 import ResNet50Config, ResNet50ImageNetV2Encoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_resnet50_protocol_matches_static_training_contract() -> None:
    protocol = load_experiment_protocol(
        PROJECT_ROOT / "configs/experiments/e1_resnet50_static.yaml"
    )
    assert protocol.task["task_id"] == "ref_h09_w09"
    assert protocol.task["horizon_frames"] == 9
    assert protocol.task["window_frames"] == 9
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.calibration["method"] == "none"
    assert protocol.training["batch_size"]["static_rgb"] == 2048
    assert protocol.training["learning_rate"]["static_rgb"] == 0.001
    assert protocol.training["max_epochs"] == 25


def test_resnet50_gaussian_head_parameter_count_and_gradient() -> None:
    model = StaticRGBGaussian(2048, (256, 128), dropout=0.1, minimum_scale=0.001)
    assert sum(parameter.numel() for parameter in model.parameters()) == 557_698
    features = torch.randn(4, 1, 2048)
    location, scale = model(features, torch.ones(4, 1, dtype=torch.bool))
    loss = (location.square() + scale.square()).mean()
    loss.backward()
    assert torch.isfinite(location).all()
    assert torch.isfinite(scale).all()
    assert bool((scale > 0).all())
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )


def test_pinned_resnet50_encoder_is_frozen_and_finite() -> None:
    feature_config = load_feature_config(
        PROJECT_ROOT / "configs/features/resnet50_imagenet1k_v2_global.yaml"
    )
    config = ResNet50Config.from_mapping(
        feature_config["encoder"], Path(feature_config["_project_root"])
    )
    if not config.weights_path.is_file() or not torch.cuda.is_available():
        return
    encoder = ResNet50ImageNetV2Encoder(config)
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    first = encoder.encode([image])
    second = encoder.encode([image])
    assert first.shape == (1, 2048)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)
    assert encoder.runtime_metadata["model_training"] is False
    assert encoder.runtime_metadata["trainable_backbone_parameters"] == 0
