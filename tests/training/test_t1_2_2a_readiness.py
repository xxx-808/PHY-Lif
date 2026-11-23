from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models import GaussianMixtureDistribution, NormalDistribution
from physbelief.models.visual import TemporalGRUGaussianMixture

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


@pytest.mark.parametrize("task_id", TASKS)
def test_t1_2_2a_configuration_matches_frozen_gmm_protocol(task_id: str) -> None:
    protocol = load_experiment_protocol(
        ROOT / f"configs/experiments/t1_2_2/{task_id}.yaml"
    )
    horizon, window = TASKS[task_id]
    assert protocol.experiment_id == "T1.2.2-A"
    assert protocol.status == "t1_2_2a_gmm_protocol_v1_frozen"
    assert protocol.task["task_id"] == task_id
    assert protocol.task["horizon_frames"] == horizon
    assert protocol.task["window_frames"] == window
    assert protocol.model["components"] == 3
    assert protocol.model["temporal_gru"] == {
        "hidden_dimension": 256,
        "layers": 2,
        "dropout": 0.1,
        "head_hidden_dimension": 128,
    }
    assert protocol.training["batch_size"] == 512
    assert protocol.training["learning_rate"] == 0.0003
    assert protocol.training["max_epochs"] == 25
    assert protocol.training["early_stopping_patience"] == 5
    assert protocol.training["autocast_dtype"] == "float16"


def test_matched_gmm_parameter_count_and_output_constraints() -> None:
    model = TemporalGRUGaussianMixture(
        384,
        256,
        2,
        dropout=0.1,
        head_hidden_dimension=128,
        components=3,
        minimum_scale=0.001,
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == 921_865
    weights, locations, scales = model(
        torch.randn(2, 16, 384), torch.ones(2, 16, dtype=torch.bool)
    )
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert torch.isfinite(locations).all()
    assert torch.all(scales > 0)


def test_k1_gmm_matches_gaussian_in_newton_units() -> None:
    location = np.asarray([2.5, 7.0], dtype=np.float64)
    scale = np.asarray([0.8, 2.1], dtype=np.float64)
    target = np.asarray([1.2, 8.0], dtype=np.float64)
    gaussian = NormalDistribution(location, scale)
    mixture = GaussianMixtureDistribution(
        np.ones((2, 1)), location[:, None], scale[:, None]
    )
    np.testing.assert_allclose(mixture.crps(target), gaussian.crps(target), atol=1e-12)
    np.testing.assert_allclose(mixture.log_prob(target), gaussian.log_prob(target), atol=1e-12)


def test_t1_gmm_history_is_authorized_and_task_specific() -> None:
    source = T1TrainingDataSource(ROOT, "h30_w09")
    sample = source.for_fold("dev_fold_00").forecast_samples("train").slice(0, 1).to_pylist()[0]
    assert sample["history_end_frame"] == sample["cutoff_frame"]
    assert sample["history_end_frame"] - sample["history_start_frame"] + 1 == 16
    assert sample["target_start_frame"] > sample["history_end_frame"]
    assert sample["task_id"] == "h30_w09"
