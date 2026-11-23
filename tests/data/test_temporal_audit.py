import numpy as np
import pytest

from physbelief.data.temporal_audit import (
    _aggregation_rows,
    _roles,
    _write_table,
    audit_content_hash,
    common_support_keys,
    generate_task_samples,
)


def _samples(horizon: int, window: int, *, start: int = 5, length: int = 60):
    frames = list(range(start, start + length))
    labels = {frame: float(frame) for frame in frames}
    return generate_task_samples(
        "p_001",
        "episode",
        frames,
        labels,
        history_frames=16,
        horizon_frames=horizon,
        window_frames=window,
    )


def test_reference_h09_w09_semantics_match_stage0_formula() -> None:
    sample = _samples(9, 9)[0]
    assert sample["cutoff_frame"] == 20
    assert (sample["history_start_frame"], sample["history_end_frame"]) == (5, 20)
    assert (sample["target_start_frame"], sample["target_end_frame"]) == (21, 29)
    assert sample["target_force_N"] == np.mean(np.arange(21, 30))


def test_actual_frame_offsets_work_for_nonzero_start() -> None:
    sample = _samples(18, 9, start=37)[0]
    assert sample["cutoff_frame"] == 52
    assert sample["history_start_frame"] == 37
    assert sample["target_start_frame"] == 62
    assert sample["target_end_frame"] == 70


@pytest.mark.parametrize(
    ("horizon", "window", "start_offset"),
    [(18, 9, 10), (30, 9, 22), (9, 1, 9), (9, 3, 7)],
)
def test_candidate_task_offsets(horizon: int, window: int, start_offset: int) -> None:
    sample = _samples(horizon, window)[0]
    assert sample["target_start_frame"] == sample["cutoff_frame"] + start_offset
    assert sample["target_end_frame"] == sample["cutoff_frame"] + horizon


def test_target_window_never_overlaps_visible_history() -> None:
    for horizon, window in ((9, 9), (18, 9), (30, 9), (9, 1), (9, 3)):
        for sample in _samples(horizon, window):
            assert sample["history_end_frame"] == sample["cutoff_frame"]
            assert sample["target_start_frame"] > sample["history_end_frame"]


def test_insufficient_future_window_is_rejected() -> None:
    samples = _samples(30, 9, length=45)
    assert samples == []


def test_common_support_is_exact_intersection_without_fold_replication() -> None:
    left = {("p_001", "s", frame): {} for frame in range(10)}
    right = {("p_001", "s", frame): {} for frame in range(4, 14)}
    third = {("p_001", "s", frame): {} for frame in range(7, 17)}
    common = common_support_keys({"a": left, "b": right, "c": third})
    assert common == {("p_001", "s", 7), ("p_001", "s", 8), ("p_001", "s", 9)}
    assert len(common) == len(set(common))


def test_stage0_fold_roles_remain_participant_independent() -> None:
    participants = [f"p_{index:03d}" for index in range(1, 8)]
    folds = []
    for index in range(7):
        validation = participants[index]
        calibration = participants[(index + 1) % 7]
        assignments = {
            participant: (
                "validation"
                if participant == validation
                else "calibration"
                if participant == calibration
                else "train"
            )
            for participant in participants
        }
        folds.append({"fold_id": f"dev_fold_{index:02d}", "assignments": assignments})
    role_map = _roles({"participants": participants, "folds": folds})
    assert all(len(role["train_fold_ids"]) == 5 for role in role_map.values())
    assert len({role["validation_fold_id"] for role in role_map.values()}) == 7
    assert len({role["calibration_fold_id"] for role in role_map.values()}) == 7


def test_aggregation_targets_and_units() -> None:
    frames = list(range(1, 61))
    labels = {frame: float(frame) for frame in frames}
    key = ("p_001", "s", 20)
    ref = {
        key: {
            "source_ref": "stable-cutoff",
        }
    }
    rows, pairs = _aggregation_rows(ref, {("p_001", "s"): labels})
    row = rows[0]
    assert row["target_w01_N"] == 29.0
    assert row["target_w03_N"] == 28.0
    assert row["target_w09_N"] == 25.0
    assert row["range_N"] == 8.0
    assert row["within_window_absolute_variation_N"] == 8.0
    assert isinstance(pairs, list)


def test_audit_content_hash_is_deterministic_and_input_sensitive() -> None:
    config_hash = "config"
    inputs = {"splits": "abc"}
    shards = {"labels/p001.parquet": "def"}
    first = audit_content_hash(config_hash, inputs, shards)
    assert first == audit_content_hash(config_hash, inputs, shards)
    assert first != audit_content_hash(config_hash, inputs, {**shards, "x": "1"})


def test_parquet_writer_preserves_later_diagnostic_fields_and_reproduces(
    tmp_path,
) -> None:
    import pyarrow.parquet as pq

    rows = [
        {"scope": "lag", "lag_frames": 1, "autocorrelation": 0.9},
        {"scope": "window", "window_frames": 3, "range_mean_N": 0.2},
    ]
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    _write_table(first, rows)
    _write_table(second, rows)

    first_table = pq.read_table(first)
    second_table = pq.read_table(second)
    assert "window_frames" in first_table.column_names
    assert first_table.to_pylist() == second_table.to_pylist()
