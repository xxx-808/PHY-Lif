"""E1 causal non-visual probabilistic baseline models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .visual import GaussianHead


class TimeOnlyGaussian(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dimensions: Sequence[int] = (32, 32),
        *,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.head = GaussianHead(
            input_dim,
            hidden_dimensions,
            dropout=0.0,
            minimum_scale=minimum_scale,
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("Time-only model expects [B,D] causal time features")
        return self.head(features)
