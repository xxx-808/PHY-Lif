"""Independent T1.2.3-A checks that do not require gated model weights."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from torchvision.transforms import v2

from physbelief.data.t1_training import T1TrainingDataSource
from physbelief.evaluation.remediation import _snapshot_after
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.provenance import capture_pretrained_provenance
from physbelief.models.distributions import NormalDistribution
from physbelief.models.visual import TemporalGRUGaussian, gaussian_nll
from physbelief.training.batches import TargetStandardizer
from physbelief.vision.cache import FEATURE_SCHEMA
from physbelief.vision.dinov3 import (
    DinoV3CheckpointUnavailableError,
    DinoV3Config,
    DinoV3SmallGlobalEncoder,
    build_official_architecture_model,
    inspect_official_architecture,
    preprocess_dinov3_lvd_image,
)

ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "configs/features/dinov3_vits16_global.yaml"
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}


def _raw_config() -> dict:
    return yaml.safe_load(FEATURE_CONFIG.read_text())


def _config() -> DinoV3Config:
    return DinoV3Config.from_mapping(_raw_config()["encoder"], ROOT)


@pytest.fixture(scope="module")
def architecture() -> dict:
    return inspect_official_architecture(_config())


def test_official_model_initialization_and_identity(architecture: dict) -> None:
    assert architecture == {
        "variant": "dinov3_vits16",
        "parameter_count": 21_601_152,
        "embed_dim": 384,
        "patch_size": 16,
        "depth": 12,
        "storage_token_count": 4,
        "feature_interface": "forward_features()['x_norm_clstoken']",
    }


def test_checkpoint_guard_forbids_missing_checkpoint_fallback(tmp_path: Path) -> None:
    config = replace(_config(), weights_path=tmp_path / "missing_official_checkpoint.pth")
    with pytest.raises(DinoV3CheckpointUnavailableError, match="checkpoint is missing"):
        DinoV3SmallGlobalEncoder(config)


@pytest.mark.skipif(
    not (ROOT / "artifacts/T1/shared/encoders/dinov3_vits16/weights/dinov3_vits16_pretrain_lvd1689m.pth").is_file(),
    reason="authorized DINOv3 weights are not present in this checkout",
)
def test_authorized_checkpoint_strict_load_and_pretrained_direct_forward() -> None:
    encoder = DinoV3SmallGlobalEncoder(_config())
    values = encoder.encode([np.zeros((256, 256, 3), dtype=np.uint8)])
    assert values.shape == (1, 384)
    assert np.isfinite(values).all()
    assert all(not parameter.requires_grad for parameter in encoder._model.parameters())
    assert not encoder._model.training


def test_official_loader_source_uses_strict_state_loading() -> None:
    source = (
        _config().source_dir / "dinov3/hub/backbones.py"
    ).read_text(encoding="utf-8")
    implementation = (ROOT / "src/physbelief/vision/dinov3.py").read_text()
    assert "model.load_state_dict(state_dict, strict=True)" in source
    assert 'pretrained=True' in implementation and 'weights=str(config.weights_path)' in implementation


def test_random_architecture_feature_shapes_are_finite_and_tokens_separate() -> None:
    model = build_official_architecture_model(_config()).eval()
    with torch.inference_mode():
        output = model.forward_features(torch.zeros(2, 3, 256, 256))
        direct = model(torch.zeros(2, 3, 256, 256))
    assert output["x_norm_clstoken"].shape == (2, 384)
    assert output["x_storage_tokens"].shape == (2, 4, 384)
    assert output["x_norm_patchtokens"].shape == (2, 256, 384)
    assert torch.equal(direct, output["x_norm_clstoken"])
    assert torch.isfinite(direct).all()


def test_wrapper_freezes_backbone_and_sets_eval_after_official_load() -> None:
    source = (ROOT / "src/physbelief/vision/dinov3.py").read_text()
    assert "model.eval().to(self._device)" in source
    assert "parameter.requires_grad_(False)" in source


def test_preprocessing_matches_independent_official_reference() -> None:
    image = np.arange(37 * 59 * 3, dtype=np.uint8).reshape(37, 59, 3)
    reference = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((256, 256), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )(image).numpy()
    actual = preprocess_dinov3_lvd_image(image)
    np.testing.assert_array_equal(actual, reference)
    assert actual.shape == (3, 256, 256)


def test_cache_schema_preserves_source_frame_identity_and_encoder_identity() -> None:
    names = set(FEATURE_SCHEMA.names)
    assert {"participant", "sequence", "frame", "source_frame_reference"} <= names
    assert {"source_rgb_path", "source_rgb_row_group", "source_rgb_row_in_group"} <= names
    assert {"encoder_name", "encoder_version", "preprocessing_version"} <= names


def test_fp32_cache_roundtrip_is_bitwise_exact() -> None:
    values = np.random.default_rng(7).normal(size=(8, 384)).astype("<f4")
    restored = np.frombuffer(values.tobytes(), dtype="<f4").reshape(values.shape)
    assert np.array_equal(values, restored)
    assert values.tobytes() == restored.tobytes()


@pytest.mark.parametrize("task_id", TASKS)
def test_observation_cutoff_authorizes_exact_ordered_history(task_id: str) -> None:
    view = T1TrainingDataSource(ROOT, task_id).for_fold("dev_fold_00")
    sample = view.forecast_samples("validation").slice(0, 1).to_pylist()[0]
    model_input = view.fold.model_input(sample).as_dict()
    assert model_input["history_end_frame"] == model_input["observation_cutoff_frame"]
    assert model_input["history_end_frame"] - model_input["history_start_frame"] + 1 == 16
    assert model_input["target_start_offset"] > 0
    assert "target_value_N" not in model_input
    frame_table = pq.read_table(ROOT / sample["frame_table_path"], columns=["frame"])
    allowed = [
        int(value.as_py())
        for value in frame_table["frame"]
        if sample["history_start_frame"] <= value.as_py() <= sample["history_end_frame"]
    ]
    assert allowed == list(range(sample["history_start_frame"], sample["history_end_frame"] + 1))


def test_fold_roles_are_disjoint() -> None:
    fold = T1TrainingDataSource(ROOT, "ref_h09_w09").for_fold("dev_fold_00")
    participants = {
        role: set(fold.forecast_samples(role)["participant_id"].to_pylist())
        for role in ("train", "validation", "calibration")
    }
    assert participants["validation"] == {"p_003"}
    assert participants["calibration"] == {"p_001"}
    assert len(participants["train"]) == 5
    assert not any(participants[a] & participants[b] for a, b in (("train", "validation"), ("train", "calibration"), ("validation", "calibration")))


@pytest.mark.parametrize("task_id,expected", TASKS.items())
def test_five_task_configs_are_valid_but_training_is_disabled(
    task_id: str, expected: tuple[int, int]
) -> None:
    protocol = load_experiment_protocol(ROOT / f"configs/experiments/t1_2_3/{task_id}.yaml")
    assert (protocol.task["horizon_frames"], protocol.task["window_frames"]) == expected
    assert protocol.task["history_frames"] == 16
    assert protocol.input["support_policy"]["train"] == "natural"
    assert protocol.input["support_policy"]["cross_task_evaluation"] == "common"
    assert protocol.run["seeds"] == [0, 1, 2]
    assert protocol.run["formal_training_allowed"] is False


def test_gru_head_interface_and_backward_smoke() -> None:
    model = TemporalGRUGaussian(384, 256, 2, dropout=0.1, head_hidden_dimension=128)
    assert sum(parameter.numel() for parameter in model.parameters()) == 920_962
    features = torch.randn(3, 16, 384)
    mask = torch.ones(3, 16, dtype=torch.bool)
    target = torch.tensor([0.0, 1.0, -0.5])
    location, scale = model(features, mask)
    loss = gaussian_nll(location, scale, target)
    loss.backward()
    assert location.shape == scale.shape == (3,)
    assert torch.isfinite(location).all() and torch.isfinite(scale).all()
    assert bool((scale > 0).all()) and all(parameter.grad is not None for parameter in model.parameters())


def test_gaussian_unit_inverse_transform_is_complete() -> None:
    standardizer = TargetStandardizer(mean_N=5.0, scale_N=2.0)
    location, scale = standardizer.inverse_distribution(np.array([1.0]), np.array([0.5]))
    assert location.tolist() == [7.0]
    assert scale.tolist() == [1.0]
    distribution = NormalDistribution(location, scale)
    assert np.isfinite(distribution.crps(np.array([8.0]))).all()


def test_dinov3_provenance_records_verified_checkpoint() -> None:
    provenance = capture_pretrained_provenance(ROOT, FEATURE_CONFIG)
    assert provenance is not None
    assert provenance["variant"] == "dinov3_vits16"
    assert provenance["actual_source_revision"] == _config().source_revision
    assert provenance["source_worktree_clean"] is True
    assert provenance["actual_checkpoint_sha256"] == _config().weights_sha256
    assert provenance["checkpoint_hash_matches"] is True
    assert provenance["license_id"] == "DINOv3 License (2025-08-19)"


def test_historical_core_snapshots_remain_frozen() -> None:
    expected = {
        "stage0": "5356eeb010c80bd1c157352fa3f2f04004a85bb9cb7f04767422b7dca724e051",
        "e1_release": "b8e3510ea49b3a23a8c83868e4d9033df605c8bca69969ab62539372e96d96a5",
        "t1_protocol": "5c6aee4c2ff6642eb556b6bdeb63aa57de4dc7c228a9b6b0e447ecb4d2bfb3ff",
        "global_cache_stat": "ae2f92839975894d7480ebec74115111a0be6fab37e5a5e676928777299d395e",
        "prefix_cache_stat": "5ec91881cb5150ec8ffaaecb3a599c75683b9dea55edd111538b6e0f03c2af9f",
    }
    assert {key: value["fingerprint"] for key, value in _snapshot_after(ROOT).items()} == expected


@pytest.mark.parametrize(
    "release",
    ["t1-2-1b-nonvisual-v1", "t1-2-1c-visual-v1", "t1-2-2a-gmm-v1", "t1-2-2b-adapted-v1"],
)
def test_predecessor_release_hash_manifest_is_valid(release: str) -> None:
    directory = ROOT / "artifacts/T1" / release
    with (directory / "release_files_sha256.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        path = directory / row["path"]
        assert path.stat().st_size == int(row["bytes"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
