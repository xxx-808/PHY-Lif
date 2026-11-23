"""Independent checks for T1.2.4-A V-JEPA 2.1 readiness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from physbelief.data.dataset import Stage0Dataset
from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.experiments.provenance import sha256_file
from physbelief.models.visual import VideoPooledGaussian, gaussian_nll
from physbelief.vision.vjepa21 import (
    VJepa21CheckpointUnavailableError,
    VJepa21Config,
    VJepa21VideoEncoder,
    build_official_vjepa21_encoder,
    official_vjepa21_preprocess,
    verify_vjepa21_source,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/features/vjepa21_vitb16_384_video.yaml"
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


def _config() -> VJepa21Config:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return VJepa21Config.from_mapping(raw["encoder"], ROOT)


@pytest.fixture(scope="module")
def encoder() -> VJepa21VideoEncoder:
    return VJepa21VideoEncoder(_config())


def test_official_source_is_pinned_and_clean() -> None:
    assert verify_vjepa21_source(_config()) == {
        "source_revision": "204698b45b3712590f06245fbfba32d3be539812",
        "source_worktree_clean": True,
    }


def test_official_checkpoint_identity() -> None:
    config = _config()
    assert config.weights_path.stat().st_size == 1_664_223_428
    digest = sha256_file(config.weights_path)
    assert digest == "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"


def test_missing_checkpoint_never_falls_back_to_random(tmp_path: Path) -> None:
    config = _config()
    missing = VJepa21Config(**{**config.__dict__, "weights_path": tmp_path / "missing.pt"})
    with pytest.raises(VJepa21CheckpointUnavailableError, match="checkpoint is missing"):
        build_official_vjepa21_encoder(missing, pretrained=True)


def test_strict_loaded_encoder_identity_and_freezing(encoder: VJepa21VideoEncoder) -> None:
    model = encoder._model
    assert sum(parameter.numel() for parameter in model.parameters()) == 86_833_152
    assert model.embed_dim == 768
    assert model.num_heads == 12
    assert len(model.blocks) == 12
    assert model.tubelet_size == 2
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_official_preprocessing_shape_range_and_temporal_order() -> None:
    values = [np.full((48, 64, 3), index, dtype=np.uint8) for index in range(16)]
    clip = official_vjepa21_preprocess(values, _config())
    assert tuple(clip.shape) == (3, 16, 384, 384)
    temporal = clip.mean(dim=(0, 2, 3))
    assert bool(torch.all(temporal[1:] > temporal[:-1]))
    assert torch.isfinite(clip).all()


def test_true_video_forward_and_frame_order_sensitivity(encoder: VJepa21VideoEncoder) -> None:
    frames = []
    for index in range(16):
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        frame[:, : 8 + index * 4] = (20 + index * 10) % 255
        frames.append(frame)
    normal = encoder.encode([frames])[0]
    reversed_feature = encoder.encode([list(reversed(frames))])[0]
    assert normal.shape == (768,)
    assert np.isfinite(normal).all()
    assert not np.array_equal(normal, reversed_feature)
    assert np.linalg.norm(normal - reversed_feature) > 0


@pytest.mark.parametrize("task_id,expected", TASKS.items())
def test_frozen_t1_target_offsets(task_id: str, expected: tuple[int, int]) -> None:
    horizon, window = expected
    table = pq.read_table(
        ROOT / f"artifacts/T1/t1-temporal-protocol-v2/manifests/natural/{task_id}.parquet",
        columns=[
            "cutoff_frame",
            "history_start_frame",
            "history_end_frame",
            "target_start_frame",
            "target_end_frame",
        ],
    )
    rows = table.slice(0, min(1024, table.num_rows)).to_pylist()
    assert rows
    for row in rows:
        assert row["history_end_frame"] == row["cutoff_frame"]
        assert row["history_end_frame"] - row["history_start_frame"] + 1 == 16
        assert row["target_start_frame"] - row["cutoff_frame"] == horizon - window + 1
        assert row["target_end_frame"] - row["cutoff_frame"] == horizon


@pytest.mark.parametrize("task_id", TASKS)
def test_rgb_authorization_and_fold_isolation(task_id: str) -> None:
    view = T1TrainingDataSource(ROOT, task_id).for_fold("dev_fold_00")
    sample = view.forecast_samples("validation").slice(0, 1).to_pylist()[0]
    model_input = view.fold.model_input(sample).as_dict()
    assert model_input["history_end_frame"] == model_input["observation_cutoff_frame"]
    assert model_input["history_end_frame"] - model_input["history_start_frame"] + 1 == 16
    assert "target_value_N" not in model_input
    roles = {
        role: set(view.forecast_samples(role)["participant_id"].to_pylist())
        for role in ("train", "validation", "calibration")
    }
    assert not roles["train"] & roles["validation"]
    assert not roles["train"] & roles["calibration"]
    assert not roles["validation"] & roles["calibration"]


def test_stage0_loader_returns_exact_authorized_clip() -> None:
    row = pq.read_table(
        ROOT / "artifacts/T1/t1-temporal-protocol-v2/manifests/natural/ref_h09_w09.parquet"
    ).slice(0, 1).to_pylist()[0]
    sample = {"participant": row["participant_id"], "sequence": row["sequence_id"], **row}
    frames = Stage0Dataset(ROOT, ROOT.parent / "Phy-data").load_rgb_history(sample)
    assert len(frames) == 16
    assert all(value.ndim == 3 and value.shape[2] == 3 for value in frames)


def test_forecasting_head_forward_backward() -> None:
    model = VideoPooledGaussian()
    assert sum(parameter.numel() for parameter in model.parameters()) == 230_018
    features = torch.randn(4, 768)
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    location, scale = model(features)
    loss = gaussian_nll(location, scale, target)
    loss.backward()
    assert location.shape == scale.shape == (4,)
    assert bool(torch.isfinite(location).all() and torch.isfinite(scale).all())
    assert bool((scale > 0).all())
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_readiness_config_has_all_tasks_and_disables_training() -> None:
    raw = yaml.safe_load(
        (ROOT / "configs/experiments/t1_2_4/vjepa21_readiness.yaml").read_text()
    )
    tasks = raw["task_protocol"]["tasks"]
    assert set(tasks) == set(TASKS)
    assert sum(7 * len(raw["future_training"]["seeds"]) for _ in tasks) == 105
    assert raw["future_training"]["formal_training_allowed"] is False
    assert raw["input"]["future_rgb"] == "forbidden"
    assert raw["input"]["sensor_history"] == "forbidden"


def test_cache_contract_is_clip_keyed_and_not_fold_expanded() -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    cache = raw["cache"]
    assert cache["key"] == ["participant", "sequence", "physical_observation_cutoff"]
    assert cache["history_frames"] == 16
    assert cache["fold_expansion_forbidden"] is True
    assert cache["task_duplication_forbidden"] is True
    assert cache["full_cache_status"] == "not_built_in_readiness_stage"
