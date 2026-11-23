"""First E1 visual Gaussian models over frozen per-frame features."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class GaussianHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dimensions: Sequence[int],
        *,
        dropout: float,
        minimum_scale: float,
    ) -> None:
        super().__init__()
        if minimum_scale <= 0:
            raise ValueError("minimum Gaussian scale must be positive")
        layers: list[nn.Module] = []
        current = input_dim
        for hidden in hidden_dimensions:
            layers.extend(
                [nn.Linear(current, hidden), nn.GELU(), nn.Dropout(dropout)]
            )
            current = hidden
        self.backbone = nn.Sequential(*layers)
        self.output = nn.Linear(current, 2)
        self.minimum_scale = minimum_scale

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parameters = self.output(self.backbone(values))
        location = parameters[:, 0]
        scale = F.softplus(parameters[:, 1]) + self.minimum_scale
        return location, scale


class StaticRGBGaussian(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dimensions: Sequence[int] = (256, 128),
        *,
        dropout: float = 0.1,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.head = GaussianHead(
            feature_dim,
            hidden_dimensions,
            dropout=dropout,
            minimum_scale=minimum_scale,
        )

    def forward(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or features.shape[1] != 1:
            raise ValueError("Static RGB expects [B,1,D] features")
        if attention_mask.shape != features.shape[:2] or not bool(attention_mask.all()):
            raise ValueError("Static RGB requires one valid cutoff frame")
        return self.head(features[:, -1])


class VideoPooledGaussian(nn.Module):
    """Gaussian head over one frozen pooled video representation per sample."""

    def __init__(
        self,
        feature_dim: int = 768,
        hidden_dimensions: Sequence[int] = (256, 128),
        *,
        dropout: float = 0.1,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.head = GaussianHead(
            feature_dim,
            hidden_dimensions,
            dropout=dropout,
            minimum_scale=minimum_scale,
        )

    def forward(
        self,
        features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim == 3 and features.shape[1] == 1:
            if attention_mask is not None and (
                attention_mask.shape != features.shape[:2]
                or not bool(attention_mask.all())
            ):
                raise ValueError("Video pooled Gaussian requires one valid clip feature")
            features = features[:, 0]
        if features.ndim != 2:
            raise ValueError("Video pooled Gaussian expects [B,D] or [B,1,D] features")
        return self.head(features)


class TemporalGRUGaussian(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dimension: int = 256,
        layers: int = 2,
        *,
        dropout: float = 0.1,
        head_hidden_dimension: int = 128,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dimension,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = GaussianHead(
            hidden_dimension,
            (head_hidden_dimension,),
            dropout=dropout,
            minimum_scale=minimum_scale,
        )

    def forward(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
            raise ValueError("Temporal GRU expects aligned [B,L,D] and [B,L] inputs")
        lengths = attention_mask.sum(dim=1)
        if bool((lengths <= 0).any()):
            raise ValueError("Temporal GRU received an empty history")
        packed = nn.utils.rnn.pack_padded_sequence(
            features,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return self.head(hidden[-1])


class TemporalTransformerGaussian(nn.Module):
    """Lightweight ordered-history Transformer with a Gaussian output head."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dimension: int = 256,
        layers: int = 2,
        attention_heads: int = 4,
        feedforward_dimension: int = 512,
        *,
        history_frames: int = 16,
        dropout: float = 0.1,
        head_hidden_dimension: int = 128,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        if history_frames <= 0:
            raise ValueError("Transformer history_frames must be positive")
        self.input_projection = nn.Linear(feature_dim, hidden_dimension)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, history_frames, hidden_dimension)
        )
        nn.init.normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dimension,
            nhead=attention_heads,
            dim_feedforward=feedforward_dimension,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(hidden_dimension),
            enable_nested_tensor=False,
        )
        self.head = GaussianHead(
            hidden_dimension,
            (head_hidden_dimension,),
            dropout=dropout,
            minimum_scale=minimum_scale,
        )
        self.history_frames = history_frames

    def forward(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
            raise ValueError("Temporal Transformer expects aligned [B,L,D] and [B,L]")
        if features.shape[1] > self.history_frames:
            raise ValueError("Temporal Transformer history exceeds its frozen maximum")
        lengths = attention_mask.sum(dim=1)
        if bool((lengths <= 0).any()):
            raise ValueError("Temporal Transformer received an empty history")
        values = self.input_projection(features)
        values = values + self.position_embedding[:, : features.shape[1]]
        encoded = self.encoder(values, src_key_padding_mask=~attention_mask)
        batch_indices = torch.arange(encoded.shape[0], device=encoded.device)
        final = encoded[batch_indices, lengths - 1]
        return self.head(final)


class VisualRKNGaussian(nn.Module):
    """Project-defined diagonal Kalman-inspired latent belief baseline.

    This is not a faithful reproduction of the published Recurrent Kalman
    Network architecture.
    """

    def __init__(
        self,
        feature_dim: int,
        latent_dimension: int = 128,
        *,
        observation_hidden_dimension: int = 256,
        head_hidden_dimension: int = 128,
        dropout: float = 0.1,
        minimum_state_variance: float = 1e-5,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        if latent_dimension <= 0 or minimum_state_variance <= 0:
            raise ValueError("RKN latent dimension and minimum variance must be positive")
        self.observation = nn.Sequential(
            nn.Linear(feature_dim, observation_hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(observation_hidden_dimension, latent_dimension * 2),
        )
        self.transition = nn.Linear(latent_dimension, latent_dimension)
        with torch.no_grad():
            self.transition.weight.copy_(torch.eye(latent_dimension))
            self.transition.bias.zero_()
        self.raw_process_variance = nn.Parameter(torch.full((latent_dimension,), -4.0))
        self.initial_mean = nn.Parameter(torch.zeros(latent_dimension))
        self.raw_initial_variance = nn.Parameter(torch.zeros(latent_dimension))
        self.head = GaussianHead(
            latent_dimension * 2,
            (head_hidden_dimension,),
            dropout=dropout,
            minimum_scale=minimum_scale,
        )
        self.minimum_state_variance = minimum_state_variance

    def belief_states(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
            raise ValueError("Visual RKN expects aligned [B,L,D] and [B,L]")
        if bool((attention_mask.sum(dim=1) <= 0).any()):
            raise ValueError("Visual RKN received an empty history")
        batch_size = features.shape[0]
        mean = self.initial_mean.expand(batch_size, -1)
        variance = F.softplus(self.raw_initial_variance).expand(batch_size, -1)
        process_variance = F.softplus(self.raw_process_variance)
        gains: list[torch.Tensor] = []
        for step in range(features.shape[1]):
            if step > 0:
                mean = self.transition(mean)
                variance = F.linear(
                    variance,
                    torch.square(self.transition.weight),
                    bias=None,
                ) + process_variance
            observation_parameters = self.observation(features[:, step])
            observation_mean, raw_observation_variance = observation_parameters.chunk(
                2, dim=1
            )
            observation_variance = (
                F.softplus(raw_observation_variance) + self.minimum_state_variance
            )
            gain = variance / (variance + observation_variance)
            updated_mean = mean + gain * (observation_mean - mean)
            updated_variance = (
                (1.0 - gain) * variance + self.minimum_state_variance
            )
            valid = attention_mask[:, step : step + 1]
            mean = torch.where(valid, updated_mean, mean)
            variance = torch.where(valid, updated_variance, variance)
            gains.append(gain)
        return mean, variance, torch.stack(gains, dim=1)

    def forward(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, variance, _ = self.belief_states(features, attention_mask)
        return self.head(torch.cat((mean, torch.log(variance)), dim=1))


class AdaptedTemporalGRUGaussian(nn.Module):
    """Partially adapted frame encoder feeding the matched E1.3 GRU Gaussian."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        hidden_dimension: int = 256,
        layers: int = 2,
        *,
        dropout: float = 0.1,
        head_hidden_dimension: int = 128,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.temporal = TemporalGRUGaussian(
            feature_dim,
            hidden_dimension,
            layers,
            dropout=dropout,
            head_hidden_dimension=head_hidden_dimension,
            minimum_scale=minimum_scale,
        )

    def encode_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixels)

    def forward(
        self, pixels: torch.Tensor, window_positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pixels.ndim < 3 or window_positions.ndim != 2:
            raise ValueError("adapted GRU expects frame inputs and [B,L] positions")
        frame_features = self.encode_frames(pixels)
        histories = frame_features[window_positions]
        mask = torch.ones(
            histories.shape[:2], dtype=torch.bool, device=histories.device
        )
        return self.temporal(histories, mask)


class GaussianMixtureHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dimension: int,
        components: int,
        *,
        dropout: float,
        minimum_scale: float,
    ) -> None:
        super().__init__()
        if components < 2:
            raise ValueError("GMM head requires at least two components")
        if minimum_scale <= 0:
            raise ValueError("minimum GMM scale must be positive")
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(hidden_dimension, components * 3)
        self.components = components
        self.minimum_scale = minimum_scale

    def forward(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parameters = self.output(self.backbone(values)).reshape(
            values.shape[0], self.components, 3
        )
        weights = torch.softmax(parameters[:, :, 0], dim=1)
        locations = parameters[:, :, 1]
        scales = F.softplus(parameters[:, :, 2]) + self.minimum_scale
        return weights, locations, scales


class TemporalGRUGaussianMixture(nn.Module):
    """Matched E1.4b GRU with only the Gaussian head replaced by K-component GMM."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dimension: int = 256,
        layers: int = 2,
        *,
        dropout: float = 0.1,
        head_hidden_dimension: int = 128,
        components: int = 3,
        minimum_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dimension,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = GaussianMixtureHead(
            hidden_dimension,
            head_hidden_dimension,
            components,
            dropout=dropout,
            minimum_scale=minimum_scale,
        )

    def forward(
        self, features: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if features.ndim != 3 or attention_mask.shape != features.shape[:2]:
            raise ValueError("Temporal GMM GRU expects aligned [B,L,D] and [B,L] inputs")
        lengths = attention_mask.sum(dim=1)
        if bool((lengths <= 0).any()):
            raise ValueError("Temporal GMM GRU received an empty history")
        packed = nn.utils.rnn.pack_padded_sequence(
            features,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return self.head(hidden[-1])


def gaussian_nll(
    location: torch.Tensor, scale: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Constant-free Gaussian NLL used for optimization.

    The omitted ``0.5 * log(2*pi)`` term is independent of model parameters.
    Fully normalized evaluation NLL is computed by the distribution interface.
    """
    if location.shape != scale.shape or location.shape != targets.shape:
        raise ValueError("constant-free Gaussian NLL tensors must have identical shapes")
    return (torch.log(scale) + 0.5 * torch.square((targets - location) / scale)).mean()


def gaussian_mixture_nll(
    weights: torch.Tensor,
    locations: torch.Tensor,
    scales: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Constant-free Gaussian-mixture NLL used for optimization."""
    if weights.shape != locations.shape or weights.shape != scales.shape:
        raise ValueError("GMM NLL parameters must have identical [B,K] shapes")
    if targets.shape != weights.shape[:1]:
        raise ValueError("GMM NLL targets must have shape [B]")
    component_log_prob = (
        torch.log(weights.clamp_min(1e-12))
        - torch.log(scales)
        - 0.5 * torch.square((targets[:, None] - locations) / scales)
    )
    return -torch.logsumexp(component_log_prob, dim=1).mean()
