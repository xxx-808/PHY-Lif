"""Shared nine-frame Gaussian head and training-only trajectory normalization."""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .visual import GaussianHead

DIMENSION = 9
TRIL = np.tril_indices(DIMENSION)


class TrajectoryGaussianHead(GaussianHead):
    """The E1 MLP, replacing only its output with 9 means and 45 Cholesky entries."""

    def __init__(self, input_dim, hidden_dimensions=(256, 128), *, dropout=0.1,
                 minimum_scale=1e-3):
        super().__init__(input_dim, hidden_dimensions, dropout=dropout,
                         minimum_scale=minimum_scale)
        self.output = nn.Linear(self.output.in_features, DIMENSION + len(TRIL[0]))

    def forward(self, features):
        if features.ndim != 2:
            raise ValueError("trajectory head expects [B,D] frozen features")
        parameters = self.output(self.backbone(features)).float()
        mean = parameters[:, :DIMENSION]
        lower = parameters.new_zeros((len(mean), DIMENSION, DIMENSION))
        lower[:, TRIL[0], TRIL[1]] = parameters[:, DIMENSION:]
        diagonal = torch.arange(DIMENSION, device=features.device)
        lower[:, diagonal, diagonal] = F.softplus(lower.diagonal(dim1=-2, dim2=-1).clone()) + self.minimum_scale
        return mean, lower


def multivariate_gaussian_nll(mean, lower, targets, *, normalized=False):
    """Mean joint NLL; triangular solve stays outside CUDA autocast."""
    if mean.shape != targets.shape or mean.shape[-1] != DIMENSION:
        raise ValueError("mean and target must be aligned [B,9]")
    if lower.shape != (*mean.shape, DIMENSION):
        raise ValueError("Cholesky factor must be [B,9,9]")
    with torch.autocast(device_type=mean.device.type, enabled=False):
        residual = (targets.float() - mean.float()).unsqueeze(-1)
        solved = torch.linalg.solve_triangular(lower.float(), residual, upper=False)
        value = lower.float().diagonal(dim1=-2, dim2=-1).log().sum(-1)
        value = value + 0.5 * solved.square().sum(dim=(-2, -1))
        if normalized:
            value = value + 0.5 * DIMENSION * log(2 * pi)
        return value.mean()


@dataclass(frozen=True)
class TrajectoryStandardizer:
    mean_N: list[float]
    scale_N: list[float]

    def __post_init__(self):
        if (np.shape(self.mean_N) != (9,) or np.shape(self.scale_N) != (9,)
                or not np.isfinite(self.mean_N).all() or not np.isfinite(self.scale_N).all()
                or np.any(np.asarray(self.scale_N) <= 0)):
            raise ValueError("normalizer requires nine finite means and positive scales")

    @classmethod
    def fit(cls, values):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 9 or len(values) < 2:
            raise ValueError("normalizer requires [N,9] Train targets")
        return cls(values.mean(0).tolist(), values.std(0).tolist())

    def transform(self, values):
        return (np.asarray(values) - self.mean_N) / self.scale_N

    def inverse_distribution(self, mean, lower):
        # D L_z is Cholesky of D Sigma_z D; columns must NOT be rescaled.
        return (np.asarray(mean, dtype=np.float64) * self.scale_N + self.mean_N,
                np.asarray(lower, dtype=np.float64) * np.asarray(self.scale_N)[None, :, None])


def episode_balanced_prior(targets, episodes, *, covariance_floor=1e-6):
    """E1-style episode-equal population moments, plus registered diagonal floor."""
    values = np.asarray(targets, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 9 or not np.isfinite(values).all():
        raise ValueError("Prior requires finite [N,9] Train targets")
    groups = sorted(set(episodes))
    if len(episodes) != len(values) or not groups or covariance_floor <= 0:
        raise ValueError("invalid episode identities or covariance floor")
    episode_array = np.asarray(episodes)
    mean = np.mean([values[episode_array == key].mean(0) for key in groups], axis=0)
    # Center first, avoiding cancellation in E[YY'] - E[Y]E[Y]'.
    cov = np.mean([(values[episode_array == key] - mean).T @
                   (values[episode_array == key] - mean) / np.sum(episode_array == key)
                   for key in groups], axis=0)
    jitter = covariance_floor * max(float(np.trace(cov) / 9), 1.0)
    cov = (cov + cov.T) / 2 + np.eye(9) * jitter
    return mean, np.linalg.cholesky(cov), jitter
