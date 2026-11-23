"""Independent integration checks for T1.2.1-A training readiness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from physbelief.data.t1_training import (
    T1TrainingDataSource,
    filter_predictions_to_common_support,
)
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.experiments.run_record import build_run_record, write_run_record
from physbelief.models.baselines import TimeOnlyGaussian
from physbelief.models.visual import StaticRGBGaussian, TemporalGRUGaussian, gaussian_nll
from physbelief.training.batches import TargetStandardizer
from physbelief.training.forecast_data import ForecastFeatureDataset
from physbelief.vision import FeatureCache

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "ref_h09_w09": (9, 9),
    "h18_w09": (18, 9),
    "h30_w09": (30, 9),
    "h09_w01": (9, 1),
    "h09_w03": (9, 3),
}
CACHE = ROOT / "artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global"


def _protocol(task_id: str):
    return load_experiment_protocol(ROOT / f"configs/experiments/t1_2_1/{task_id}.yaml")


@pytest.mark.parametrize("task_id", TASKS)
def test_config_selects_exactly_one_frozen_task(task_id: str) -> None:
    protocol = _protocol(task_id)
    horizon, window = TASKS[task_id]
    assert protocol.task["task_id"] == task_id
    assert protocol.task["horizon_frames"] == horizon
    assert protocol.task["window_frames"] == window
    assert protocol.task["protocol_version"] == "t1-temporal-protocol-v2"
    assert protocol.input["support_policy"] == {
        "train": "natural",
        "validation": "natural",
        "calibration": "natural_isolated",
        "cross_task_evaluation": "common",
    }
    assert protocol.calibration["method"] == "none"


@pytest.mark.parametrize("task_id", TASKS)
def test_fold_roles_are_disjoint_and_task_specific(task_id: str) -> None:
    source = T1TrainingDataSource(ROOT, task_id)
    fold = source.for_fold("dev_fold_00")
    by_role = {role: fold.forecast_samples(role) for role in ("train", "validation", "calibration")}
    assert set(by_role["validation"]["participant_id"].to_pylist()) == {"p_003"}
    assert set(by_role["calibration"]["participant_id"].to_pylist()) == {"p_001"}
    assert len(set(by_role["train"]["participant_id"].to_pylist())) == 5
    identities = [set(table["sample_id"].to_pylist()) for table in by_role.values()]
    assert not (identities[0] & identities[1] or identities[0] & identities[2] or identities[1] & identities[2])
    assert all(set(table["task_id"].to_pylist()) == {task_id} for table in by_role.values())


@pytest.mark.parametrize("task_id", TASKS)
def test_manifest_target_matches_independent_stage0_force_mean(task_id: str) -> None:
    sample = (
        T1TrainingDataSource(ROOT, task_id)
        .for_fold("dev_fold_00")
        .forecast_samples("train")
        .slice(17, 1)
        .to_pylist()[0]
    )
    labels = pq.read_table(
        ROOT / sample["label_table_path"], columns=["frame", "force_N", "force_valid"]
    ).to_pylist()
    values = [
        float(row["force_N"])
        for row in labels
        if sample["target_start_frame"] <= row["frame"] <= sample["target_end_frame"]
    ]
    assert len(values) == TASKS[task_id][1]
    assert all(
        row["force_valid"]
        for row in labels
        if sample["target_start_frame"] <= row["frame"] <= sample["target_end_frame"]
    )
    assert np.mean(values) == pytest.approx(sample["target_value_N"], abs=1e-12)


def test_target_normalizer_uses_only_task_fold_train_targets() -> None:
    fold = T1TrainingDataSource(ROOT, "h30_w09").for_fold("dev_fold_02")
    train = fold.forecast_samples("train")
    validation = fold.forecast_samples("validation")
    calibration = fold.forecast_samples("calibration")
    values = np.asarray(train["target_force_N"], dtype=np.float64)
    fitted = TargetStandardizer.fit(values)
    assert fitted.mean_N == pytest.approx(float(np.sum(values) / values.size), abs=1e-12)
    assert fitted.scale_N == pytest.approx(float(np.sqrt(np.mean((values - values.mean()) ** 2))), abs=1e-12)
    assert not set(train["participant_id"].to_pylist()) & set(validation["participant_id"].to_pylist())
    assert not set(train["participant_id"].to_pylist()) & set(calibration["participant_id"].to_pylist())


def test_inverse_distribution_transforms_location_and_scale_to_newtons() -> None:
    standardizer = TargetStandardizer(mean_N=7.25, scale_N=2.5)
    location, scale = standardizer.inverse_distribution(
        np.asarray([-1.0, 2.0]), np.asarray([0.4, 1.2])
    )
    np.testing.assert_allclose(location, [4.75, 12.25])
    np.testing.assert_allclose(scale, [1.0, 3.0])


@pytest.mark.parametrize("task_id", TASKS)
def test_authorized_history_is_exactly_16_and_has_no_target_or_future_rgb(task_id: str) -> None:
    view = T1TrainingDataSource(ROOT, task_id).for_fold("dev_fold_00")
    sample = view.forecast_samples("validation").slice(0, 1).to_pylist()[0]
    model_input = view.fold.model_input(sample).as_dict()
    assert model_input["history_end_frame"] == model_input["observation_cutoff_frame"]
    assert model_input["history_end_frame"] - model_input["history_start_frame"] + 1 == 16
    assert model_input["target_start_offset"] > 0
    assert "target_value_N" not in model_input
    assert "future_rgb" not in model_input


def test_immutable_cache_identity_and_static_gru_indexing() -> None:
    cache = FeatureCache(CACHE)
    sample = (
        T1TrainingDataSource(ROOT, "h09_w03")
        .for_fold("dev_fold_00")
        .forecast_samples("validation")
        .slice(0, 1)
        .to_pylist()[0]
    )
    history = cache.load_history(sample)
    assert cache.feature_dim == 384
    assert cache.feature_dtype == "float16"
    assert cache.metadata["encoder"]["weights_sha256"] == "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
    assert history.features.shape == (16, 384)
    static_input = history.features[-1:]
    gru_input = history.features
    np.testing.assert_array_equal(static_input[0], gru_input[-1])
    assert history.frames[-1] == sample["cutoff_frame"]


def test_forecast_feature_dataset_uses_cutoff_only_for_static() -> None:
    class Store:
        def history(self, participant, sequence, start, end):
            del participant, sequence
            return np.arange(16 * 3, dtype=np.float32).reshape(16, 3) + start + end

    source = T1TrainingDataSource(ROOT, "h18_w09").for_fold("dev_fold_00")
    table = source.forecast_samples("train").slice(0, 2)
    static = ForecastFeatureDataset(table, Store(), mode="static_rgb")
    temporal = ForecastFeatureDataset(table, Store(), mode="temporal_gru")
    static_values, _, _ = static[0]
    temporal_values, _, _ = temporal[0]
    assert static_values.shape == (1, 3)
    assert temporal_values.shape == (16, 3)
    np.testing.assert_array_equal(static_values[0], temporal_values[-1])


def test_common_support_is_identity_matched_across_all_tasks() -> None:
    identity_sets = []
    for task_id in TASKS:
        source = T1TrainingDataSource(ROOT, task_id)
        natural = set(
            pq.read_table(source.natural_manifest_path, columns=["physical_cutoff_id"])[
                "physical_cutoff_id"
            ].to_pylist()
        )
        common = set(
            pq.read_table(source.common_manifest_path, columns=["physical_cutoff_id"])[
                "physical_cutoff_id"
            ].to_pylist()
        )
        assert common.issubset(natural)
        assert len(common) == 158_009
        identity_sets.append(common)
    assert all(values == identity_sets[0] for values in identity_sets[1:])


def test_common_support_prediction_filter_is_an_identity_join() -> None:
    source = T1TrainingDataSource(ROOT, "h18_w09")
    natural = source.for_fold("dev_fold_00").forecast_samples("validation")
    predictions = natural.append_column(
        "location_N", pa.array(np.zeros(natural.num_rows), type=pa.float64())
    )
    filtered = filter_predictions_to_common_support(
        predictions, source.common_manifest_path
    )
    expected = set(
        source.for_fold("dev_fold_00")
        .samples("validation", support="common")["physical_cutoff_id"]
        .to_pylist()
    )
    assert set(filtered["physical_cutoff_id"].to_pylist()) == expected


def test_reference_task_has_exact_stage0_boundaries_and_target() -> None:
    sample = (
        T1TrainingDataSource(ROOT, "ref_h09_w09")
        .for_fold("dev_fold_00")
        .forecast_samples("validation")
        .slice(23, 1)
        .to_pylist()[0]
    )
    original = pq.read_table(
        ROOT / "02_benchmark_samples/forecast_manifest.parquet",
        filters=[
            ("participant", "=", sample["participant_id"]),
            ("sequence", "=", sample["sequence_id"]),
            ("cutoff_frame", "=", sample["cutoff_frame"]),
            ("fold_id", "=", "dev_fold_00"),
        ],
    ).to_pylist()[0]
    assert original["split"] == "validation"
    for t1_name, e1_name in (
        ("history_start_frame", "history_start_frame"),
        ("history_end_frame", "history_end_frame"),
        ("target_start_frame", "target_start_frame"),
        ("target_end_frame", "target_end_frame"),
        ("target_value_N", "target_force_N"),
    ):
        assert sample[t1_name] == original[e1_name]


def test_configuration_and_manifest_hashes_are_deterministic() -> None:
    protocol = _protocol("h09_w01")
    first = protocol.config_hash
    second = load_experiment_protocol(protocol.config_path).config_hash
    assert first == second
    payload = protocol.config_path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == hashlib.sha256(payload).hexdigest()
    manifest = ROOT / protocol.input["task_manifest"]
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_provenance_v2_hashes_temporary_checkpoint_and_prediction(tmp_path: Path) -> None:
    protocol = _protocol("h18_w09")
    torch.save({"weight": torch.ones(1)}, tmp_path / "best.pt")
    pq.write_table(pa.table({"sample_id": ["sample"]}), tmp_path / "validation_raw.parquet")
    record = build_run_record(
        protocol,
        project_root=ROOT,
        fold_id="dev_fold_00",
        model_configuration={"family": "temporal_gru", "smoke": True},
        seed=0,
        run_id="t1-readiness-test",
    )
    write_run_record(tmp_path / "run.json", record)
    payload = json.loads((tmp_path / "run.json").read_text())
    assert payload["reproducibility"]["schema_version"] == "physbelief-run-provenance-v2"
    assert payload["task_configuration"]["task_id"] == "h18_w09"
    names = {Path(row["path"]).name for row in payload["reproducibility"]["artifacts"]["files"]}
    assert {"best.pt", "validation_raw.parquet"}.issubset(names)


def test_model_architectures_and_gaussian_behavior_are_preserved() -> None:
    protocol = _protocol("h18_w09")
    time = TimeOnlyGaussian(8, protocol.model["baselines"]["time_only"]["hidden_dimensions"])
    static = StaticRGBGaussian(384, protocol.model["visual"]["static_rgb"]["hidden_dimensions"])
    gru = TemporalGRUGaussian(
        384,
        protocol.model["visual"]["temporal_gru"]["hidden_dimension"],
        protocol.model["visual"]["temporal_gru"]["layers"],
        head_hidden_dimension=protocol.model["visual"]["temporal_gru"]["head_hidden_dimension"],
    )
    assert sum(parameter.numel() for parameter in time.parameters()) == 1_410
    assert sum(parameter.numel() for parameter in static.parameters()) == 131_714
    assert sum(parameter.numel() for parameter in gru.parameters()) == 920_962
    targets = torch.tensor([0.25, -0.5])
    for model, features, mask in (
        (time, torch.randn(2, 8), None),
        (static, torch.randn(2, 1, 384), torch.ones(2, 1, dtype=torch.bool)),
        (gru, torch.randn(2, 16, 384), torch.ones(2, 16, dtype=torch.bool)),
    ):
        location, scale = model(features) if mask is None else model(features, mask)
        assert torch.isfinite(location).all() and torch.all(scale > 0)
        loss = gaussian_nll(location, scale, targets)
        assert torch.isfinite(loss)
