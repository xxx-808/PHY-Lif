from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.training.e1_adapted_prefix import E1PrefixAdaptedTrainer
from physbelief.training.prefix_forecast import PrefixForecastDataset
from physbelief.vision.prefix_cache import DinoPrefixStore

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


@pytest.mark.parametrize("task_id", TASKS)
def test_t1_2_2b_configuration_matches_frozen_adaptation_protocol(task_id: str) -> None:
    protocol = load_experiment_protocol(
        ROOT / f"configs/experiments/t1_2_2b/{task_id}.yaml"
    )
    horizon, window = TASKS[task_id]
    assert protocol.experiment_id == "T1.2.2-B"
    assert protocol.status == "t1_2_2b_adapted_protocol_v1_frozen"
    assert protocol.task["task_id"] == task_id
    assert protocol.task["horizon_frames"] == horizon
    assert protocol.task["window_frames"] == window
    assert protocol.model["adapted_gru"]["trainable_final_blocks"] == 2
    training = protocol.training["adapted_gru"]
    assert training["autocast_dtype"] == "bfloat16"
    assert training["encoder_learning_rate"] == 1e-5
    assert training["predictor_learning_rate"] == 3e-4
    assert training["window_block_size"] == 1024
    assert training["gradient_accumulation_blocks"] == 1
    assert protocol.training["max_epochs"] == 25
    assert protocol.training["early_stopping_patience"] == 5


def test_prefix_cache_identity_and_t1_authorization() -> None:
    root = ROOT / "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32"
    metadata = json.loads((root / "metadata.json").read_text())
    assert metadata["prefix_blocks"] == 10
    assert metadata["remaining_trainable_blocks"] == 2
    assert metadata["token_shape"] == [257, 384]
    assert metadata["token_dtype"] == "float32"
    assert metadata["generation_autocast_dtype"] == "float16"
    source = T1TrainingDataSource(ROOT, "h30_w09")
    table = source.for_fold("dev_fold_00").forecast_samples("train").slice(0, 2)
    dataset = PrefixForecastDataset(DinoPrefixStore(root), table)
    row = dataset.metadata(0)
    assert row["task_id"] == "h30_w09"
    assert row["physical_cutoff_id"]
    assert row["history_end_frame"] == row["cutoff_frame"]
    assert row["history_end_frame"] - row["history_start_frame"] + 1 == 16
    assert row["target_start_frame"] > row["cutoff_frame"]


def test_adapted_parameter_inventory_and_tail_gradient() -> None:
    protocol = load_experiment_protocol(
        ROOT / "configs/experiments/t1_2_2b/h18_w09.yaml"
    )
    source = T1TrainingDataSource(ROOT, "h18_w09")
    trainer = E1PrefixAdaptedTrainer(
        ROOT, ROOT.parent / "Phy-data", protocol, device="cpu", data_source=source
    )
    model = trainer._model()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4_472_194
    assert sum(p.numel() for p in model.backbone.parameters() if p.requires_grad) == 3_551_232
    assert sum(p.numel() for p in model.temporal.parameters() if p.requires_grad) == 920_962
    tokens = torch.randn(16, 257, 384)
    positions = torch.arange(16).reshape(1, 16)
    location, scale = model(tokens, positions)
    (location.mean() + scale.mean()).backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.backbone.parameters()
        if p.requires_grad
    )
    assert trainer.autocast_dtype == torch.bfloat16
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    assert not scaler.is_enabled()
