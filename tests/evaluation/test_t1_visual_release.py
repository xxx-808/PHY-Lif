from __future__ import annotations

import pyarrow as pa

from physbelief.evaluation.t1_visual import _group_mask, _paired_summary


def test_load_groups_are_disjoint_and_cover_nonnegative_targets() -> None:
    table = pa.table({"target_force_N": [0.0, 0.25, 1.0, 1.0001, 5.0]})
    masks = [_group_mask(table, group) for group in ("exact_zero", "low_0_1N", "above_1N")]
    assert [int(mask.sum()) for mask in masks] == [1, 2, 2]
    assert all(sum(bool(mask[index]) for mask in masks) == 1 for index in range(5))


def test_paired_summary_uses_participants_as_cluster_units() -> None:
    rows = [
        {"task": "a", "comparison": "visual-minus-time", "delta_crps": value}
        for value in (-0.3, -0.2, 0.1)
    ]
    summary = _paired_summary(rows, ("task", "comparison"))[0]
    assert summary["participant_count"] == 3
    assert summary["visual_wins"] == 2
    assert abs(summary["mean_delta_crps"] - (-0.4 / 3.0)) < 1e-12
    assert summary["lopo_mean_min"] <= summary["lopo_mean_max"]
