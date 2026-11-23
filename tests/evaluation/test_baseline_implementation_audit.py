"""Independent numerical and architectural checks for the T1.2.0 audit.

These tests deliberately use simple formulas, numerical integration, Monte Carlo
identities, or hand-computed state updates instead of reusing the implementation
under test as its own oracle.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from physbelief.models.distributions import (
    GaussianMixtureDistribution,
    NormalDistribution,
)
from physbelief.models.visual import (
    AdaptedTemporalGRUGaussian,
    TemporalGRUGaussian,
    TemporalTransformerGaussian,
    VisualRKNGaussian,
    gaussian_mixture_nll,
    gaussian_nll,
)
from physbelief.training.batches import TargetStandardizer


def _normal_cdf(value: np.ndarray) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64).reshape(-1)
    output = np.fromiter(
        (NormalDist().cdf(float(item)) for item in values),
        dtype=np.float64,
        count=values.size,
    )
    return output.reshape(np.asarray(value).shape)


def _mixture_cdf(
    value: float, weights: np.ndarray, locations: np.ndarray, scales: np.ndarray
) -> float:
    standardized = (value - locations) / scales
    component_cdf = np.fromiter(
        (0.5 * math.erfc(-float(item) / math.sqrt(2.0)) for item in standardized),
        dtype=np.float64,
        count=standardized.size,
    )
    return float(np.sum(weights * component_cdf))


def test_gaussian_density_nll_and_crps_against_independent_oracles() -> None:
    location = np.array([-1.25, 2.0], dtype=np.float64)
    scale = np.array([0.7, 1.8], dtype=np.float64)
    targets = np.array([0.4, -0.5], dtype=np.float64)
    distribution = NormalDistribution(location, scale)

    expected_nll = (
        np.log(scale * math.sqrt(2.0 * math.pi))
        + 0.5 * np.square((targets - location) / scale)
    )
    np.testing.assert_allclose(-distribution.log_prob(targets), expected_nll, atol=1e-13)

    # CRPS = integral (F(x) - 1{x >= y})^2 dx.  A dense independent
    # quadrature over +/- 12 sigma makes the omitted tails negligible here.
    numeric = []
    for mu, sigma, target in zip(location, scale, targets, strict=True):
        grid = np.linspace(mu - 12.0 * sigma, mu + 12.0 * sigma, 240_001)
        cdf = _normal_cdf((grid - mu) / sigma)
        integrand = np.square(cdf - (grid >= target))
        numeric.append(float(np.trapezoid(integrand, grid)))
    np.testing.assert_allclose(distribution.crps(targets), numeric, atol=6e-5, rtol=0.0)

    tensor_nll = gaussian_nll(
        torch.tensor(location), torch.tensor(scale), torch.tensor(targets)
    )
    # Training loss omits only the parameter-independent normalization constant.
    expected_training = float(np.mean(expected_nll) - 0.5 * math.log(2.0 * math.pi))
    assert float(tensor_nll) == pytest.approx(expected_training, abs=1e-13)


def test_gmm_likelihood_crps_and_quantile_against_independent_oracles() -> None:
    weights = np.array([[0.2, 0.5, 0.3]], dtype=np.float64)
    locations = np.array([[-2.0, 0.75, 4.0]], dtype=np.float64)
    scales = np.array([[0.45, 1.2, 0.8]], dtype=np.float64)
    target = np.array([1.1], dtype=np.float64)
    distribution = GaussianMixtureDistribution(weights, locations, scales)

    component_density = (
        np.exp(-0.5 * np.square((target[:, None] - locations) / scales))
        / (scales * math.sqrt(2.0 * math.pi))
    )
    expected_log_prob = np.log(np.sum(weights * component_density, axis=1))
    np.testing.assert_allclose(distribution.log_prob(target), expected_log_prob, atol=1e-13)

    torch_loss = gaussian_mixture_nll(
        torch.tensor(weights),
        torch.tensor(locations),
        torch.tensor(scales),
        torch.tensor(target),
    )
    expected_training = -float(expected_log_prob[0]) - 0.5 * math.log(2.0 * math.pi)
    assert float(torch_loss) == pytest.approx(expected_training, abs=1e-13)

    # Independent Monte Carlo oracle for CRPS = E|X-y| - 0.5 E|X-X'|.
    rng = np.random.default_rng(20261110)
    count = 500_000
    first_component = rng.choice(3, size=count, p=weights[0])
    second_component = rng.choice(3, size=count, p=weights[0])
    first = rng.normal(locations[0, first_component], scales[0, first_component])
    second = rng.normal(locations[0, second_component], scales[0, second_component])
    monte_carlo = np.mean(np.abs(first - target[0])) - 0.5 * np.mean(
        np.abs(first - second)
    )
    assert distribution.crps(target)[0] == pytest.approx(monte_carlo, abs=0.006)

    # Independent bisection uses the exact standard-library normal CDF.
    probability = 0.8
    lower, upper = -20.0, 20.0
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if _mixture_cdf(midpoint, weights[0], locations[0], scales[0]) < probability:
            lower = midpoint
        else:
            upper = midpoint
    expected_quantile = 0.5 * (lower + upper)
    assert distribution.quantile(probability)[0] == pytest.approx(
        expected_quantile, abs=2e-6
    )


def test_k1_gmm_matches_gaussian_for_all_core_operations() -> None:
    location = np.array([-0.5, 3.25], dtype=np.float64)
    scale = np.array([0.9, 2.2], dtype=np.float64)
    targets = np.array([0.75, 1.0], dtype=np.float64)
    gaussian = NormalDistribution(location, scale)
    mixture = GaussianMixtureDistribution(
        np.ones((2, 1)), location[:, None], scale[:, None]
    )
    np.testing.assert_allclose(mixture.mean, gaussian.mean, atol=0.0)
    np.testing.assert_allclose(mixture.variance, gaussian.variance, atol=1e-14)
    np.testing.assert_allclose(mixture.log_prob(targets), gaussian.log_prob(targets), atol=1e-13)
    np.testing.assert_allclose(mixture.cdf(targets), gaussian.cdf(targets), atol=8e-8)
    np.testing.assert_allclose(mixture.crps(targets), gaussian.crps(targets), atol=2e-7)
    for probability in (0.05, 0.25, 0.5, 0.8, 0.95):
        np.testing.assert_allclose(
            mixture.quantile(probability), gaussian.quantile(probability), atol=2e-6
        )


def test_gmm_extreme_quantile_is_not_artificially_clipped() -> None:
    distribution = GaussianMixtureDistribution([[1.0]], [[0.0]], [[1.0]])
    probability = 1e-50
    expected = NormalDist().inv_cdf(probability)
    assert distribution.quantile(probability)[0] == pytest.approx(expected, abs=2e-10)


@pytest.mark.parametrize(
    "location,scale,probability",
    [
        (3.0, 1e-4, 1e-12),
        (-200.0, 100.0, 1e-12),
        (7.0, 5e3, 1.0 - 1e-12),
    ],
)
def test_k1_extreme_quantiles_match_standard_normal_reference(
    location: float, scale: float, probability: float
) -> None:
    distribution = GaussianMixtureDistribution([[1.0]], [[location]], [[scale]])
    expected = location + scale * NormalDist().inv_cdf(probability)
    assert distribution.quantile(probability)[0] == pytest.approx(
        expected, rel=2e-11, abs=max(1e-11, scale * 2e-10)
    )


def test_gmm_quantiles_are_monotonic_and_cdf_consistent_for_separated_components() -> None:
    weights = np.array([[1e-8, 0.2, 0.79999999]], dtype=np.float64)
    locations = np.array([[-1000.0, 0.0, 1000.0]], dtype=np.float64)
    scales = np.array([[1e-4, 10.0, 200.0]], dtype=np.float64)
    distribution = GaussianMixtureDistribution(weights, locations, scales)
    probabilities = (1e-9, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0 - 1e-9)
    quantiles = np.array(
        [distribution.quantile(probability)[0] for probability in probabilities]
    )
    assert np.all(np.diff(quantiles) > 0.0)
    for probability, quantile in zip(probabilities, quantiles, strict=True):
        exact_cdf = _mixture_cdf(quantile, weights[0], locations[0], scales[0])
        assert exact_cdf == pytest.approx(probability, abs=2e-7, rel=2e-7)


def test_gmm_quantile_reports_unrepresentable_float64_bounds() -> None:
    maximum = np.finfo(np.float64).max
    distribution = GaussianMixtureDistribution([[1.0]], [[maximum]], [[1.0]])
    with pytest.raises(RuntimeError, match="finite and ordered"):
        distribution.quantile(0.9)


@pytest.mark.parametrize("probability", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
def test_existing_e1_gmm_quantile_levels_match_independent_bisection(
    probability: float,
) -> None:
    weights = np.array([[0.03, 0.27, 0.70]], dtype=np.float64)
    locations = np.array([[-35.0, 1.5, 80.0]], dtype=np.float64)
    scales = np.array([[0.02, 3.0, 25.0]], dtype=np.float64)
    distribution = GaussianMixtureDistribution(weights, locations, scales)
    lower, upper = -100.0, 250.0
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        if _mixture_cdf(midpoint, weights[0], locations[0], scales[0]) < probability:
            lower = midpoint
        else:
            upper = midpoint
    expected = 0.5 * (lower + upper)
    assert distribution.quantile(probability)[0] == pytest.approx(expected, abs=2e-5)


def test_target_standardization_inverts_both_location_and_scale_to_newtons() -> None:
    standardizer = TargetStandardizer(mean_N=5.5, scale_N=2.25)
    location, scale = standardizer.inverse_distribution(
        np.array([-1.0, 0.5]), np.array([0.4, 1.2])
    )
    np.testing.assert_allclose(location, [3.25, 6.625], atol=0.0)
    np.testing.assert_allclose(scale, [0.9, 2.7], atol=0.0)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def test_visual_rkn_state_update_matches_hand_computed_diagonal_filter() -> None:
    model = VisualRKNGaussian(
        feature_dim=1,
        latent_dimension=1,
        observation_hidden_dimension=1,
        head_hidden_dimension=1,
        dropout=0.0,
        minimum_state_variance=1e-5,
    ).double()
    with torch.no_grad():
        first = model.observation[0]
        final = model.observation[3]
        first.weight.zero_()
        first.bias.zero_()
        final.weight.zero_()
        final.bias.copy_(torch.tensor([2.0, _inverse_softplus(0.7)], dtype=torch.float64))
        model.transition.weight.fill_(1.5)
        model.transition.bias.fill_(0.2)
        model.raw_process_variance.fill_(_inverse_softplus(0.4))
        model.initial_mean.fill_(0.5)
        model.raw_initial_variance.fill_(_inverse_softplus(0.8))

    features = torch.tensor([[[3.0], [-4.0]]], dtype=torch.float64)
    mask = torch.ones((1, 2), dtype=torch.bool)
    mean, variance, gains = model.belief_states(features, mask)

    minimum = model.minimum_state_variance
    observation_variance = 0.7 + minimum
    gain0 = 0.8 / (0.8 + observation_variance)
    mean0 = 0.5 + gain0 * (2.0 - 0.5)
    variance0 = (1.0 - gain0) * 0.8 + minimum
    predicted_mean1 = 1.5 * mean0 + 0.2
    predicted_variance1 = (1.5**2) * variance0 + 0.4
    gain1 = predicted_variance1 / (predicted_variance1 + observation_variance)
    mean1 = predicted_mean1 + gain1 * (2.0 - predicted_mean1)
    variance1 = (1.0 - gain1) * predicted_variance1 + minimum

    assert float(gains[0, 0, 0].detach()) == pytest.approx(gain0, abs=1e-12)
    assert float(gains[0, 1, 0].detach()) == pytest.approx(gain1, abs=1e-12)
    assert float(mean[0, 0].detach()) == pytest.approx(mean1, abs=1e-12)
    assert float(variance[0, 0].detach()) == pytest.approx(variance1, abs=1e-12)
    assert float(variance[0, 0].detach()) > 0.0


def test_visual_rkn_state_depends_on_observations() -> None:
    torch.manual_seed(14)
    model = VisualRKNGaussian(4, latent_dimension=3, dropout=0.0).eval()
    mask = torch.ones((1, 4), dtype=torch.bool)
    first_mean, first_variance, _ = model.belief_states(torch.zeros(1, 4, 4), mask)
    second_mean, second_variance, _ = model.belief_states(torch.ones(1, 4, 4), mask)
    assert not torch.allclose(first_mean, second_mean)
    assert not torch.allclose(first_variance, second_variance)
    assert bool((first_variance > 0).all() and (second_variance > 0).all())


@pytest.mark.parametrize(
    "model",
    [
        TemporalGRUGaussian(6, hidden_dimension=8, layers=2, dropout=0.0),
        TemporalTransformerGaussian(
            6,
            hidden_dimension=8,
            layers=2,
            attention_heads=2,
            feedforward_dimension=16,
            history_frames=16,
            dropout=0.0,
        ),
    ],
    ids=["gru", "transformer"],
)
def test_temporal_models_are_sensitive_to_sequence_order(model: torch.nn.Module) -> None:
    torch.manual_seed(9)
    model.eval()
    values = torch.arange(16 * 6, dtype=torch.float32).reshape(1, 16, 6) / 37.0
    mask = torch.ones((1, 16), dtype=torch.bool)
    forward = model(values, mask)
    reverse = model(values.flip(1), mask)
    maximum_difference = max(
        float(torch.max(torch.abs(left - right)).detach())
        for left, right in zip(forward, reverse, strict=True)
    )
    assert maximum_difference > 1e-5


class _ToyBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 4)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.linear(values.reshape(values.shape[0], 3))


def test_adapted_wrapper_preserves_gradient_path_into_trainable_tail() -> None:
    torch.manual_seed(22)
    backbone = _ToyBackbone()
    model = AdaptedTemporalGRUGaussian(
        backbone,
        feature_dim=4,
        hidden_dimension=5,
        layers=1,
        dropout=0.0,
        head_hidden_dimension=3,
    )
    pixels = torch.randn(16, 1, 1, 3)
    positions = torch.arange(16).reshape(1, 16)
    location, scale = model(pixels, positions)
    (location.sum() + scale.sum()).backward()
    assert backbone.linear.weight.grad is not None
    assert bool(torch.isfinite(backbone.linear.weight.grad).all())
    assert float(backbone.linear.weight.grad.norm()) > 0.0


def test_representative_gru_checkpoint_strict_reload_and_deterministic_inference() -> None:
    root = Path(__file__).resolve().parents[2]
    checkpoint_path = (
        root
        / "artifacts/E1/e1-protocol-v1/models/temporal_gru"
        / "dev_fold_00/seed_0/best.pt"
    )
    if not checkpoint_path.is_file():
        pytest.skip("frozen E1 checkpoint is not available")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    first = TemporalGRUGaussian(384, 256, 2, dropout=0.1, head_hidden_dimension=128)
    second = TemporalGRUGaussian(384, 256, 2, dropout=0.1, head_hidden_dimension=128)
    first.load_state_dict(checkpoint["model_state_dict"], strict=True)
    second.load_state_dict(checkpoint["model_state_dict"], strict=True)
    first.eval()
    second.eval()
    generator = torch.Generator().manual_seed(20261110)
    values = torch.randn((2, 16, 384), generator=generator)
    mask = torch.ones((2, 16), dtype=torch.bool)
    with torch.inference_mode():
        first_output = first(values, mask)
        repeated_output = first(values, mask)
        reloaded_output = second(values, mask)
    for original, repeated, reloaded in zip(
        first_output, repeated_output, reloaded_output, strict=True
    ):
        assert torch.equal(original, repeated)
        assert torch.equal(original, reloaded)

