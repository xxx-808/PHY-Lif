from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.vision.vjepa21_cache import (
    FEATURE_SCHEMA,
    _source_identity,
    _validate_existing_shard,
    collect_authorized_cutoffs,
    group_cutoffs,
)

ROOT = Path(__file__).resolve().parents[2]


def test_five_task_union_has_unique_authorized_cutoffs() -> None:
    rows = collect_authorized_cutoffs(ROOT)
    identities = [row["physical_cutoff_id"] for row in rows]
    assert len(rows) == 167_123
    assert len(identities) == len(set(identities))
    assert all(row["history_end_frame"] == row["cutoff_frame"] for row in rows)
    assert all(
        row["history_end_frame"] - row["history_start_frame"] + 1 == 16
        for row in rows
    )
    assert set().union(*(set(row["task_ids"]) for row in rows)) == {
        "ref_h09_w09",
        "h18_w09",
        "h30_w09",
        "h09_w01",
        "h09_w03",
    }


def test_union_groups_to_all_sequences() -> None:
    groups = group_cutoffs(collect_authorized_cutoffs(ROOT))
    assert len(groups) == 434
    assert len({participant for participant, _ in groups}) == 7
    assert sum(len(rows) for rows in groups.values()) == 167_123


def test_source_identity_changes_with_row_reference() -> None:
    records = [
        {
            "frame": index,
            "rgb_path": "data/p/s/cam-d.color.parquet",
            "rgb_row_group": 0,
            "rgb_row_in_group": index,
        }
        for index in range(1, 17)
    ]
    original = _source_identity(records)
    changed = [dict(row) for row in records]
    changed[-1]["rgb_row_in_group"] = 999
    assert original != _source_identity(changed)


def test_existing_shard_resume_validation(tmp_path: Path) -> None:
    expected = [
        {
            "participant": "p_001",
            "sequence": "sequence",
            "physical_cutoff_id": "cutoff",
            "cutoff_frame": 16,
            "history_start_frame": 1,
            "history_end_frame": 16,
        }
    ]
    row = {
        "participant": "p_001",
        "sequence": "sequence",
        "physical_cutoff_id": "cutoff",
        "frame": 16,
        "cutoff_frame": 16,
        "history_start_frame": 1,
        "history_end_frame": 16,
        "history_frame_ids": list(range(1, 17)),
        "source_rgb_path": "data/p/s/cam-d.color.parquet",
        "source_row_groups": [0] * 16,
        "source_rows_in_group": list(range(16)),
        "source_history_sha256": "0" * 64,
        "feature": np.zeros(768, dtype=np.float32).tolist(),
    }
    path = tmp_path / "shard.parquet"
    pq.write_table(pa.Table.from_pylist([row], schema=FEATURE_SCHEMA), path)
    result = _validate_existing_shard(path, expected)
    assert result["status"] == "complete"
    assert result["cached_features"] == 1
    assert len(result["sha256"]) == 64
