from __future__ import annotations

import numpy as np
import pytest

from physbelief.evaluation.t1_visual_diagnostics import _scale_deciles, _tail_statistics


def test_tail_statistics_identifies_concentrated_nll_tail() -> None:
    nll = np.concatenate((np.ones(990), np.full(10, 101.0)))
    scale = np.ones_like(nll)
    error = np.ones_like(nll)

    result = _tail_statistics(nll, scale, error)

    assert result["rows"] == 1000
    assert result["nll_top_1pct_sum_fraction"] == pytest.approx(1010.0 / 2000.0)
    assert result["nll_fraction_gt_100"] == pytest.approx(0.01)
    assert result["nll_mean_without_top_1pct"] == pytest.approx(1.0)


def test_scale_deciles_preserve_order_and_measure_coverage() -> None:
    scale = np.arange(1.0, 101.0)
    error = np.full(100, 2.0)
    nll = np.arange(100, dtype=np.float64)

    rows = _scale_deciles(scale, error, nll)

    assert len(rows) == 10
    assert all(row["rows"] == 10 for row in rows)
    assert rows[0]["scale_min_N"] == 1.0
    assert rows[-1]["scale_max_N"] == 100.0
    assert rows[-1]["coverage_80"] == 1.0


def test_tail_statistics_reject_invalid_scale() -> None:
    with pytest.raises(ValueError, match="scale must be positive"):
        _tail_statistics(np.ones(2), np.array([1.0, 0.0]), np.ones(2))
