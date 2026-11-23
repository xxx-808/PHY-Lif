from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from physbelief.data.t1_protocol import (
    EXPECTED_COMMON_COUNT,
    EXPECTED_TASK_COUNTS,
    T1ModelInput,
    T1ProtocolDataset,
    _release_row,
    _sha256,
    _write_manifest,
    verify_t1_protocol,
)
from physbelief.tasks import TemporalAggregateLoadTask

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "artifacts/T1/t1-temporal-protocol-v2"


def _source_row(*, start: int = 5) -> dict:
    cutoff = start + 15
    return {
        "participant": "p_001",
        "sequence": "episode",
        "cutoff_frame": cutoff,
        "history_start_frame": start,
        "history_end_frame": cutoff,
        "target_start_frame": cutoff + 1,
        "target_end_frame": cutoff + 9,
        "target_force_N": 2.5,
        "source_ref": "source",
        "frame_table_path": "01_preprocessed/frames/p_001/episode.parquet",
        "rgb_row_group": 0,
        "rgb_row_in_group": 15,
        "validation_fold_id": "dev_fold_00",
        "calibration_fold_id": "dev_fold_06",
        "train_fold_ids": [f"dev_fold_{index:02d}" for index in range(1, 6)],
    }


@pytest.mark.parametrize(
    ("task_id", "horizon", "aggregation", "start_offset"),
    [
        ("ref_h09_w09", 9, 9, 1),
        ("h18_w09", 18, 9, 10),
        ("h30_w09", 30, 9, 22),
        ("h09_w01", 9, 1, 9),
        ("h09_w03", 9, 3, 7),
    ],
)
def test_all_five_t1_target_offsets(
    task_id: str, horizon: int, aggregation: int, start_offset: int
) -> None:
    task = TemporalAggregateLoadTask(task_id, horizon, aggregation)
    row = _source_row(start=37)
    cutoff = row["cutoff_frame"]
    row.update(
        {
            "task_id": task_id,
            "target_start_frame": cutoff + start_offset,
            "target_end_frame": cutoff + horizon,
        }
    )
    task.validate_row(row)
    assert task.target_start_offset == start_offset


def test_reference_release_row_is_backward_compatible_and_stable() -> None:
    task = TemporalAggregateLoadTask("ref_h09_w09", 9, 9)
    first = _release_row(_source_row(), task)
    second = _release_row(_source_row(), task)
    assert first == second
    assert first["target_value_N"] == 2.5
    assert first["history_start_frame"] == 5
    assert first["target_start_frame"] == 21


def test_nonzero_frame_start_is_preserved() -> None:
    row = _release_row(
        _source_row(start=37), TemporalAggregateLoadTask("ref_h09_w09", 9, 9)
    )
    assert row["history_start_frame"] == 37
    assert row["cutoff_frame"] == 52
    assert row["target_start_frame"] == 53


def test_model_input_contract_has_no_future_physical_target() -> None:
    model_input = T1ModelInput(
        source_id="source",
        physical_cutoff_id="physical",
        sample_id="sample",
        task_id="ref_h09_w09",
        participant_id="p_001",
        sequence_id="episode",
        fold_id="dev_fold_00",
        split="validation",
        support_view="natural",
        history_start_frame=5,
        history_end_frame=20,
        observation_cutoff_frame=20,
        target_start_offset=1,
        target_end_offset=9,
        horizon_frames=9,
        aggregation_frames=9,
        frame_table_path="frames.parquet",
        rgb_row_group=0,
        rgb_row_in_group=15,
    )
    fields = asdict(model_input)
    assert "target_value_N" not in fields
    assert "pressure" not in " ".join(fields)
    assert "future_rgb" not in fields


def test_manifest_serialization_is_deterministic(tmp_path: Path) -> None:
    row = _release_row(_source_row(), TemporalAggregateLoadTask("ref_h09_w09", 9, 9))
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    _write_manifest(first, [row])
    _write_manifest(second, [row])
    assert _sha256(first) == _sha256(second)


@pytest.mark.skipif(not RELEASE.is_dir(), reason="generated T1-v2 release is unavailable")
class TestMaterializedT1Protocol:
    def test_expected_natural_and_common_counts(self) -> None:
        for task_id, expected in EXPECTED_TASK_COUNTS.items():
            natural = pq.ParquetFile(RELEASE / f"manifests/natural/{task_id}.parquet")
            common = pq.ParquetFile(RELEASE / f"manifests/common/{task_id}.parquet")
            assert natural.metadata.num_rows == expected
            assert common.metadata.num_rows == EXPECTED_COMMON_COUNT

    def test_exact_participant_and_episode_coverage(self) -> None:
        table = pq.read_table(
            RELEASE / "manifests/natural/h30_w09.parquet",
            columns=["participant_id", "sequence_id"],
        )
        rows = table.to_pylist()
        assert len({row["participant_id"] for row in rows}) == 7
        assert len({(row["participant_id"], row["sequence_id"]) for row in rows}) == 434

    def test_common_support_is_an_identity_subset_of_every_natural_manifest(self) -> None:
        expected_common = None
        for task_id in EXPECTED_TASK_COUNTS:
            natural = set(
                pq.read_table(
                    RELEASE / f"manifests/natural/{task_id}.parquet",
                    columns=["physical_cutoff_id"],
                )["physical_cutoff_id"].to_pylist()
            )
            common = set(
                pq.read_table(
                    RELEASE / f"manifests/common/{task_id}.parquet",
                    columns=["physical_cutoff_id"],
                )["physical_cutoff_id"].to_pylist()
            )
            assert common.issubset(natural)
            assert common == expected_common if expected_common is not None else len(common) == EXPECTED_COMMON_COUNT
            expected_common = common

    def test_no_manifest_target_overlaps_history(self) -> None:
        for task_id in EXPECTED_TASK_COUNTS:
            table = pq.read_table(
                RELEASE / f"manifests/natural/{task_id}.parquet",
                columns=["history_start_frame", "history_end_frame", "target_start_frame"],
            )
            assert all(
                end - start + 1 == 16 and target_start > end
                for start, end, target_start in zip(
                    table["history_start_frame"].to_pylist(),
                    table["history_end_frame"].to_pylist(),
                    table["target_start_frame"].to_pylist(),
                )
            )

    def test_reference_stage0_compatibility_audit_is_exact(self) -> None:
        audit = json.loads((RELEASE / "validation_audit.json").read_text())
        assert audit["reference_target_max_abs_error_N"] == 0.0
        assert audit["failure_count"] == 0
        assert audit["status"] == "passed"

    def test_fold_scoped_access_and_prediction_provenance(self) -> None:
        view = T1ProtocolDataset(ROOT).for_fold("dev_fold_00")
        rows = view.samples("h18_w09", "validation", support="common")
        assert set(rows["participant_id"].to_pylist()) == {"p_003"}
        sample = rows.slice(0, 1).to_pylist()[0]
        provenance = view.prediction_provenance(sample, model_id="future-t1-model")
        assert provenance["fold_id"] == provenance["model_fold_id"] == "dev_fold_00"
        assert provenance["task_id"] == "h18_w09"
        assert provenance["physical_cutoff_id"] == sample["physical_cutoff_id"]

    def test_fold_model_input_and_target_are_separate(self) -> None:
        view = T1ProtocolDataset(ROOT).for_fold("dev_fold_00")
        sample = view.samples("h09_w03", "train").slice(0, 1).to_pylist()[0]
        model_input = view.model_input(sample).as_dict()
        target = view.target(sample)
        assert "target_value_N" not in model_input
        assert target.target_value_N == sample["target_value_N"]
        assert model_input["target_start_offset"] == 7

    def test_release_hashes_and_frozen_e1_release_verify(self) -> None:
        result = verify_t1_protocol(ROOT)
        assert result["status"] == "passed"
        assert result["e1_release_unchanged"] is True
        assert result["checked_release_files"] > 10

    def test_release_hash_manifest_is_self_consistent(self) -> None:
        rows = (RELEASE / "release_files_sha256.csv").read_text().splitlines()
        assert len(rows) > 10
        manifest_hash = hashlib.sha256((RELEASE / "release_manifest.json").read_bytes()).hexdigest()
        assert any(manifest_hash in row for row in rows)
