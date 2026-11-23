"""Trainable partial DINOv2 backbone with the exact E1.2 initialization."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn

from .dinov2 import DinoV2Config, DinoV2SmallGlobalEncoder


class PartialDinoV2Backbone(nn.Module):
    """Unfreeze only the final transformer blocks and final normalization."""

    def __init__(self, config: DinoV2Config, *, trainable_blocks: int = 2) -> None:
        super().__init__()
        if trainable_blocks <= 0:
            raise ValueError("trainable_blocks must be positive")
        loaded = DinoV2SmallGlobalEncoder(config)
        backbone = loaded._model
        if backbone.chunked_blocks:
            raise RuntimeError("E1.5a requires an unchunked DINOv2 backbone")
        if trainable_blocks > len(backbone.blocks):
            raise ValueError("trainable_blocks exceeds the DINOv2 depth")
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        for block in backbone.blocks[-trainable_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in backbone.norm.parameters():
            parameter.requires_grad_(True)
        self.backbone = backbone
        self.trainable_blocks = trainable_blocks
        self.encoder_metadata = loaded.metadata

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        output = self.backbone.forward_features(pixels)["x_norm_clstoken"]
        if output.ndim != 2 or output.shape[1] != self.encoder_metadata.feature_dim:
            raise RuntimeError("partial DINOv2 produced an invalid CLS feature shape")
        return output

    def trainable_backbone_parameters(self) -> Iterator[nn.Parameter]:
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    @property
    def trainable_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, value in self.named_parameters() if value.requires_grad)

    @property
    def frozen_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, value in self.named_parameters() if not value.requires_grad)


class DinoV2AdaptationTail(nn.Module):
    """The trainable DINOv2 suffix paired with a frozen prefix-token cache."""

    def __init__(self, config: DinoV2Config, *, prefix_blocks: int = 10) -> None:
        super().__init__()
        loaded = DinoV2SmallGlobalEncoder(config)
        backbone = loaded._model
        if backbone.chunked_blocks or not 0 < prefix_blocks < len(backbone.blocks):
            raise ValueError("adaptation tail requires an unchunked proper prefix")
        self.blocks = nn.ModuleList(list(backbone.blocks[prefix_blocks:]))
        self.norm = backbone.norm
        self.feature_dimension = loaded.metadata.feature_dim
        self.prefix_blocks = prefix_blocks
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[2] != self.feature_dimension:
            raise ValueError("DINOv2 adaptation tail expects [F,T,D] prefix tokens")
        values = tokens
        for block in self.blocks:
            values = block(values)
        return self.norm(values)[:, 0]

    def trainable_backbone_parameters(self) -> Iterator[nn.Parameter]:
        return self.parameters()

    @property
    def trainable_parameter_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters())

    @property
    def frozen_parameter_names(self) -> tuple[str, ...]:
        return ()
