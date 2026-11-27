"""Regression tests for the code-review fixes on debug/review-fixes."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import norm

from physbelief.evaluation.trajectory import TrajectoryEvaluator
from physbelief.experiments.provenance import _source_paths
from physbelief.models.distributions import (
    GaussianMixtureDistribution,
    _normal_cdf_array,
    _normal_survival_array,
)
from physbelief.training.selection import checkpoint_aggregation, episode_macro_mean


# --- Fix 2: exact normal CDF removes the T1.2.5 GMM CRPS discrepancy -------------------

def test_normal_cdf_and_survival_are_binary64_exact():
    x = np.linspace(-9.0, 9.0, 200_001)
    np.testing.assert_array_equal(_normal_cdf_array(x), ndtr(x))
    np.testing.assert_array_equal(_normal_survival_array(x), ndtr(-x))


def _independent_gmm_crps(w, m, s, y):
    def absolute(d, scale):
        t = d / scale
        return 2.0 * scale * norm.pdf(t) + d * (2.0 * ndtr(t) - 1.0)

    first = np.sum(w * absolute(y[:, None] - m, s), axis=1)
    pair_scale = np.sqrt(s[:, :, None] ** 2 + s[:, None, :] ** 2)
    second = 0.5 * np.sum(
        w[:, :, None] * w[:, None, :] * absolute(m[:, :, None] - m[:, None, :], pair_scale),
        axis=(1, 2),
    )
    return first - second


def test_gmm_crps_matches_independent_formula_far_below_audit_tolerance():
    rng = np.random.default_rng(20261124)
    n = 50_000
    w = rng.dirichlet(np.ones(3), n)
    m = rng.normal(8.0, 8.0, (n, 3))
    s = rng.uniform(0.5, 8.0, (n, 3))
    y = np.abs(rng.normal(8.0, 10.0, n))
    error = np.abs(GaussianMixtureDistribution(w, m, s).crps(y) - _independent_gmm_crps(w, m, s, y))
    # The polynomial CDF produced errors up to ~3e-6 N; the registered tolerance is 2e-6 N.
    assert error.max() < 1e-11


# --- Fix 1: checkpoint-selection aggregation ---------------------------------------------

def test_episode_macro_mean_weights_episodes_equally():
    values = [1.0, 1.0, 1.0, 4.0]
    participants = ["p1", "p1", "p1", "p1"]
    sequences = ["long", "long", "long", "short"]
    assert episode_macro_mean(values, participants, sequences) == pytest.approx(2.5)
    assert float(np.mean(values)) == pytest.approx(1.75)  # historical window-micro mean


def test_episode_macro_mean_separates_participants_with_same_sequence_name():
    assert episode_macro_mean([0.0, 2.0], ["a", "b"], ["s", "s"]) == pytest.approx(1.0)


def test_checkpoint_aggregation_defaults_to_historical_and_rejects_unknown():
    assert checkpoint_aggregation({}) == "window_micro"
    assert checkpoint_aggregation({"checkpoint_aggregation": "episode_macro"}) == "episode_macro"
    with pytest.raises(ValueError):
        checkpoint_aggregation({"checkpoint_aggregation": "participant"})
    with pytest.raises(ValueError):
        episode_macro_mean([1.0, np.nan], ["a", "a"], ["s", "s"])


# --- Fix 5c: per-batch Energy Score banks are identical and bounded --------------------

def _explicit_energy(mean, lower, targets, keys, draws, seed):
    output = []
    for mu, chol, y, key in zip(mean, lower, targets, keys, strict=True):
        entropy = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:16], "little")
        z = np.random.Generator(np.random.PCG64(entropy)).standard_normal((2, draws, 9))
        x, xp = mu + z[0] @ chol.T, mu + z[1] @ chol.T
        spread = np.linalg.norm(x - xp, axis=1).mean()
        output.append(np.linalg.norm(x - y, axis=1).mean() - 0.5 * spread)
    return np.asarray(output)


def test_independent_energy_score_is_batch_invariant_and_matches_explicit_sampler():
    rng = np.random.default_rng(3)
    n, draws = 23, 64
    mean = rng.normal(size=(n, 9))
    lower = np.tril(rng.normal(size=(n, 9, 9)) * 0.3)
    lower[:, np.arange(9), np.arange(9)] = rng.uniform(0.5, 2.0, (n, 9))
    targets = rng.normal(size=(n, 9))
    keys = [f"cutoff-{i}" for i in range(n)]
    scores = [
        TrajectoryEvaluator(draws=draws, seed=11, batch_size=size,
                            sampling="physical_cutoff_independent")
        .energy_score(mean, lower, targets, keys)
        for size in (1, 5, 256)
    ]
    np.testing.assert_array_equal(scores[0], scores[1])
    np.testing.assert_array_equal(scores[0], scores[2])
    np.testing.assert_allclose(scores[0], _explicit_energy(mean, lower, targets, keys, draws, 11),
                               rtol=0, atol=1e-12)


def test_independent_energy_score_rejects_bad_keys():
    evaluator = TrajectoryEvaluator(draws=8, sampling="physical_cutoff_independent")
    mean, y = np.zeros((2, 9)), np.zeros((2, 9))
    lower = np.broadcast_to(np.eye(9), (2, 9, 9)).copy()
    with pytest.raises(ValueError):
        evaluator.energy_score(mean, lower, y, ["a", "a"])
    with pytest.raises(ValueError):
        evaluator.energy_score(mean, lower, y, ["a"])
    with pytest.raises(ValueError):
        evaluator.energy_score(mean, lower, y, None)


# --- Fix 5a: private local configs do not change the source identity --------------------

def test_source_snapshot_ignores_private_local_configs(tmp_path):
    for relative in ("src/pkg/a.py", "configs/x.yaml", "configs/x.local.yaml",
                     "configs/x.local.yml", "configs/local/y.yaml", "configs/sub/z.yml"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value: 1\n")
    found = {path.relative_to(tmp_path).as_posix() for path in _source_paths(tmp_path)}
    assert found == {"src/pkg/a.py", "configs/x.yaml", "configs/sub/z.yml"}


# --- Fix 5b: interrupted E2 Runs are moved aside, complete Runs are never touched -------

def test_incomplete_e2_run_is_quarantined_and_complete_run_is_kept(tmp_path):
    pytest.importorskip("torch")
    from physbelief.experiments.e2_benchmark import quarantine_incomplete_run

    protocol = SimpleNamespace(run={"artifact_root": "artifacts/E2/run"})
    models = tmp_path / "artifacts/E2/run/models/dinov2/dev_fold_00"
    partial, complete = models / "seed_0", models / "seed_1"
    for directory in (partial, complete):
        directory.mkdir(parents=True)
        (directory / "best.pt").write_bytes(b"x")
    (complete / "run.json").write_text("{}")

    moved = quarantine_incomplete_run(tmp_path, protocol, partial, "dinov2", "dev_fold_00", 0,
                                      stamp="test")
    assert not partial.exists()
    assert moved == tmp_path / "artifacts/E2/run/failed_runs/dinov2/dev_fold_00/seed_0-test"
    assert (moved / "best.pt").read_bytes() == b"x"
    assert quarantine_incomplete_run(
        tmp_path, protocol, complete, "dinov2", "dev_fold_00", 1) is None
    assert (complete / "run.json").exists()
    assert quarantine_incomplete_run(
        tmp_path, protocol, partial, "dinov2", "dev_fold_00", 0) is None
