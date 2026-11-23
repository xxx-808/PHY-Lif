from __future__ import annotations

import numpy as np
import pyarrow as pa

from physbelief.evaluation.t1_gmm import (
    MODEL_NAME,
    _episode_metrics,
    _mixture_diagnostics,
    _prediction_checks,
    _release_hash_path,
)
from physbelief.models import GaussianMixtureDistribution


def _table() -> pa.Table:
    weights = np.asarray([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    locations = np.asarray([[1.0, 5.0, 9.0], [0.0, 2.0, 5.0]])
    scales = np.asarray([[0.5, 1.0, 2.0], [0.4, 0.8, 1.5]])
    target = np.asarray([1.25, 3.0])
    distribution = GaussianMixtureDistribution(weights, locations, scales)
    return pa.table(
        {
            "sample_id": ["s0", "s1"],
            "physical_cutoff_id": ["p0", "p1"],
            "participant": ["person", "person"],
            "sequence": ["episode", "episode"],
            "target_force_N": target,
            "component_weights": weights.tolist(),
            "component_locations_N": locations.tolist(),
            "component_scales_N": scales.tolist(),
            "crps": distribution.crps(target),
            "nll": -distribution.log_prob(target),
            "negative_mass": distribution.cdf(0.0),
        }
    )


def test_gmm_release_prediction_recomputation_is_exact() -> None:
    checks = _prediction_checks(_table())
    assert checks["finite"]
    assert checks["positive_scales"]
    assert checks["rows"] == checks["unique_sample_ids"] == 2
    assert checks["weight_sum_max_abs_error"] == 0.0
    assert checks["crps_max_abs_error"] == 0.0
    assert checks["nll_max_abs_error"] == 0.0
    assert checks["negative_mass_max_abs_error"] == 0.0


def test_gmm_episode_metrics_keep_episode_as_aggregation_unit() -> None:
    rows = _episode_metrics(
        _table(),
        task_id="task",
        fold_id="fold",
        seed=0,
        support="natural",
        source_release="test",
    )
    assert len(rows) == 1
    assert rows[0]["model_name"] == MODEL_NAME
    assert rows[0]["rows"] == 2
    assert 0.0 <= rows[0]["coverage_80"] <= 1.0
    assert rows[0]["width_80_N"] > 0.0
    assert np.isfinite(rows[0]["interval_score_80"])


def test_mixture_diagnostics_detect_component_dominance_without_collapsing() -> None:
    row = _mixture_diagnostics(
        _table(),
        task_id="task",
        fold_id="fold",
        participant_id="person",
        seed=0,
        support="natural",
        source_release="test",
    )
    assert row["all_parameters_finite"]
    assert 1.0 <= row["effective_components_mean"] <= 3.0
    assert row["maximum_weight_gt_0_95_fraction"] == 0.5
    assert row["component_scale_min_N"] == 0.4
    assert row["component_scale_max_N"] == 2.0


def test_release_hash_path_resolves_release_directory(tmp_path) -> None:
    release = tmp_path / "release"
    release.mkdir()
    manifest = release / "release_files_sha256.csv"
    manifest.write_text("path,bytes,sha256\n", encoding="utf-8")
    assert _release_hash_path(tmp_path, "release") == manifest
    assert _release_hash_path(tmp_path, "release/release_files_sha256.csv") == manifest
