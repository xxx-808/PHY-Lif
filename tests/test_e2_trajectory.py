"""Independent oracles for E2 targets, covariance, scores and participant aggregation."""

import copy
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from physbelief.data.e2_trajectory import trajectory_for_sample
from physbelief.evaluation.trajectory import METRICS, TrajectoryEvaluator, aggregate
from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.trajectory import (
    TrajectoryGaussianHead,
    TrajectoryStandardizer,
    episode_balanced_prior,
    multivariate_gaussian_nll,
)
from physbelief.training.e2_trajectory import make_head
from physbelief.training.trajectory_data import inherited_training, registry


def test_head_gradient_shape_and_independent_joint_nll():
    torch.manual_seed(8)
    head = TrajectoryGaussianHead(768)
    mean, lower = head(torch.randn(7, 768))
    target = torch.randn(7, 9)
    assert mean.shape == (7, 9) and lower.shape == (7, 9, 9)
    assert head.output.out_features == 54
    assert sum(p.numel() for p in head.parameters()) == 236726
    torch.linalg.cholesky(lower @ lower.mT)
    loss = multivariate_gaussian_nll(mean, lower, target, normalized=True)
    oracle = -torch.distributions.MultivariateNormal(mean, scale_tril=lower).log_prob(target).mean()
    torch.testing.assert_close(loss, oracle)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_covariance_inverse_and_density_jacobian():
    rng = np.random.default_rng(17)
    train = rng.normal(size=(100, 9)) * np.arange(1, 10) + 4
    standardizer = TrajectoryStandardizer.fit(train)
    mean_z = np.zeros((2, 9))
    chol_z = np.broadcast_to(np.eye(9) + np.tril(np.ones((9, 9)), -1) * 0.1, (2, 9, 9))
    mean_N, chol_N = standardizer.inverse_distribution(mean_z, chol_z)
    diagonal = np.diag(standardizer.scale_N)
    np.testing.assert_allclose(chol_N[0] @ chol_N[0].T, diagonal @ chol_z[0] @ chol_z[0].T @ diagonal)
    y = train[:2]
    evaluate = TrajectoryEvaluator(draws=8)
    a = evaluate.score(mean_N, chol_N, y)["joint_nll"]
    b = evaluate.score(mean_z, chol_z, standardizer.transform(y))["joint_nll"]
    np.testing.assert_allclose(a - b, np.log(standardizer.scale_N).sum())


def fixture_sample():
    sample = {"participant": "p", "sequence": "s", "cutoff_frame": 16, "history_start_frame": 1,
        "history_end_frame": 16, "target_start_frame": 17, "target_end_frame": 25,
        "target_force_N": 21.0, "horizon_frames": 9, "window_frames": 9, "joint_segment_id": "s:0"}
    frames = {i: {"participant": "p", "sequence": "s", "frame": i, "joint_valid": True,
                  "joint_segment_id": "s:0"} for i in range(1, 26)}
    labels = {i: {"participant": "p", "sequence": "s", "frame": i, "force_valid": True,
        "force_N": float(i), "conversion_version": "egopressure_counts_sum_div_1736_v1"} for i in range(1, 26)}
    return sample, frames, labels


def test_authoritative_target_mean_and_boundaries():
    sample, frames, labels = fixture_sample()
    np.testing.assert_array_equal(trajectory_for_sample(sample, frames, labels), np.arange(17, 26))
    sample["target_force_N"] += 1e-5
    with pytest.raises(ValueError):
        trajectory_for_sample(sample, frames, labels)


@pytest.mark.parametrize("fault", ["missing", "nan", "invalid", "segment", "participant", "future"])
def test_target_failure_is_explicit(fault):
    sample, frames, labels = fixture_sample()
    if fault == "missing":
        del labels[25]
    elif fault == "nan":
        labels[21]["force_N"] = np.nan
    elif fault == "invalid":
        labels[21]["force_valid"] = False
    elif fault == "segment":
        frames[25]["joint_segment_id"] = "s:1"
    elif fault == "participant":
        labels[21]["participant"] = "other"
    else:
        sample["history_end_frame"] = 17
    with pytest.raises((ValueError, KeyError)):
        trajectory_for_sample(sample, frames, labels)


def test_energy_matches_explicit_sampler_and_is_batch_order_invariant():
    rng = np.random.default_rng(3)
    mean, target = rng.normal(size=(2, 4, 9))
    lower = np.broadcast_to(np.eye(9), (4, 9, 9)).copy()
    lower[:, 1, 0] = 0.5
    evaluator = TrajectoryEvaluator(draws=128, seed=11, batch_size=1)
    score = evaluator.score(mean, lower, target)
    for k in range(4):
        x = evaluator.z[0] @ lower[k].T + mean[k]
        xp = evaluator.z[1] @ lower[k].T + mean[k]
        oracle = np.linalg.norm(x - target[k], axis=1).mean() - 0.5 * np.linalg.norm(x - xp, axis=1).mean()
        assert score["energy_score"][k] == pytest.approx(oracle, abs=1e-12)
    reverse = TrajectoryEvaluator(draws=128, seed=11, batch_size=3).score(mean[::-1], lower[::-1], target[::-1])
    for name in METRICS:
        np.testing.assert_allclose(score[name], reverse[name][::-1], atol=1e-12)


def test_variogram_and_marginals_independent_normal_formula():
    evaluator = TrajectoryEvaluator(draws=8)
    mean, target = np.zeros((1, 9)), np.zeros((1, 9))
    lower = np.eye(9)[None]
    scores = evaluator.score(mean, lower, target)
    assert scores["variogram_score"][0] == pytest.approx(4 / pi)
    assert scores["mean_frame_crps"][0] == pytest.approx((np.sqrt(2) - 1) / np.sqrt(pi))
    assert scores["joint_nll"][0] == pytest.approx(4.5 * np.log(2 * pi))
    # Same marginals but correlated trajectory: VS and ES must change.
    correlated = np.linalg.cholesky(0.8 * np.ones((9, 9)) + 0.2 * np.eye(9))[None]
    other = evaluator.score(mean, correlated, target)
    np.testing.assert_allclose(other["mean_frame_crps"], scores["mean_frame_crps"])
    assert other["variogram_score"][0] < scores["variogram_score"][0]


def test_prior_episode_weighting_and_singular_stability():
    y = np.array([[0.0] * 9, [0.0] * 9, [6.0] * 9])
    mean, lower, jitter = episode_balanced_prior(y, ["a", "a", "b"])
    np.testing.assert_allclose(mean, 3)
    np.testing.assert_allclose(lower @ lower.T, np.full((9, 9), 9) + np.eye(9) * jitter)
    assert np.linalg.eigvalsh(lower @ lower.T).min() > 0


def test_aggregation_episode_then_seed_then_person_and_calibration_rejection():
    rows = []
    for person, values in [("p1", [0, 0, 0, 10]), ("p2", [20])]:
        for seed in (0, 1):
            for k, value in enumerate(values):
                rows.append(dict(model="m", fold_id=person, participant=person, seed=seed,
                    sample_id=f"s{k}", sequence="a" if k < 3 else "b", split="validation",
                    **{metric: value for metric in METRICS}))
    frame = pd.DataFrame(rows)
    assert aggregate(frame)["summary"]["energy_score"].iloc[0] == 12.5
    frame.loc[0, "split"] = "calibration"
    with pytest.raises(ValueError):
        aggregate(frame)


def test_protocol_compatibility_and_training_budget():
    root = Path(__file__).resolve().parents[1]
    protocol = load_experiment_protocol(root / "configs/experiments/e2_trajectory.yaml")
    old = load_experiment_protocol(root / "configs/experiments/e2.yaml")
    assert old.task["kind"] == "forecast_diagnostics"
    entries = registry(root, protocol)
    assert len(entries) == 8
    assert protocol.run["formal_training_allowed"] is False
    settings = inherited_training(root, entries["vjepa21"], protocol, "vjepa21")
    assert (settings["batch_size"], settings["learning_rate"], settings["max_epochs"]) == (512, 3e-4, 25)
    settings = inherited_training(root, None, protocol, "time_only")
    assert (settings["batch_size"], settings["learning_rate"]) == (4096, 1e-3)
    assert sum(p.numel() for p in make_head(protocol, 8, time_only=True).parameters()) == 3126
    bad = copy.deepcopy(protocol.task)
    bad["horizon_frames"] = 18
    from dataclasses import replace
    with pytest.raises(ValueError):
        replace(protocol, task=bad).validate()


def test_independent_sampling_is_keyed_and_order_invariant():
    mean = np.arange(27).reshape(3, 9) / 10
    lower = np.broadcast_to(np.eye(9), (3, 9, 9))
    target = np.ones((3, 9))
    a = TrajectoryEvaluator(draws=256, sampling="physical_cutoff_independent", batch_size=1)
    keys = ["physical_a", "physical_b", "physical_c"]
    es = a.energy_score(mean, lower, target, keys)
    b = TrajectoryEvaluator(draws=256, sampling="physical_cutoff_independent", batch_size=3)
    np.testing.assert_allclose(es, b.energy_score(mean[::-1], lower[::-1], target[::-1], keys[::-1])[::-1], atol=1e-12)
    with pytest.raises(ValueError):
        a.energy_score(mean, lower, target, ["duplicate"] * 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend comparison")
def test_cuda_binary64_sampling_equivalence():
    rng = np.random.default_rng(91)
    mu, y = rng.normal(size=(2, 8, 9))
    lower = np.broadcast_to(np.eye(9), (8, 9, 9)).copy()
    lower[:, 2, 0] = .3
    keys = [f"physical_{i}" for i in range(8)]
    for sampling in ("shared_bank", "physical_cutoff_independent"):
        cpu = TrajectoryEvaluator(draws=1024, sampling=sampling).score(mu, lower, y, keys)
        gpu = TrajectoryEvaluator(draws=1024, sampling=sampling, device="cuda:0").score(mu, lower, y, keys)
        for metric in METRICS:
            np.testing.assert_allclose(cpu[metric], gpu[metric], atol=2e-12, rtol=1e-12)


def test_formal_matrix_has_196_distinct_runs():
    from physbelief.experiments.e2_benchmark import matrix
    entries = matrix(["r50", "d2", "r21d", "tsm", "slowfast", "mvit", "mae", "vjepa", "time_only", "prior"])
    assert len(entries) == len(set(entries)) == 196
    assert sum(x[0] == "prior" for x in entries) == 7


def test_independent_formal_oracle_matches_all_five_scores():
    from physbelief.evaluation.e2_benchmark import independent_scores
    rng = np.random.default_rng(17)
    mean, y = rng.normal(size=(2, 11, 9))
    lower = np.tril(rng.normal(size=(11, 9, 9)) * .1)
    diagonal = np.arange(9)
    lower[:, diagonal, diagonal] = 1 + rng.random((11, 9))
    keys = [f"physical_{i}" for i in range(11)]
    expected = independent_scores(mean, lower, y, keys, draws=256)
    actual = TrajectoryEvaluator(draws=256, sampling="physical_cutoff_independent").score(mean, lower, y, keys)
    for metric in METRICS:
        np.testing.assert_allclose(actual[metric], expected[metric], atol=2e-11)
