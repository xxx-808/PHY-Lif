"""Encoder-independent frame feature contract."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EncoderMetadata:
    """Everything required to identify one deterministic feature space."""

    encoder_name: str
    encoder_version: str
    feature_strategy: str
    feature_dim: int
    source_repository: str
    source_revision: str
    weights_source: str
    weights_sha256: str
    preprocessing_version: str
    preprocessing: Mapping[str, Any]

    def __post_init__(self) -> None:
        required = (
            self.encoder_name,
            self.encoder_version,
            self.feature_strategy,
            self.source_repository,
            self.source_revision,
            self.weights_source,
            self.weights_sha256,
            self.preprocessing_version,
        )
        if any(not value for value in required):
            raise ValueError("encoder metadata fields must be non-empty")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if len(self.weights_sha256) != 64:
            raise ValueError("weights_sha256 must be a full SHA-256 hex digest")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FrameFeatureEncoder(ABC):
    """Frozen per-frame encoder used only during offline cache construction."""

    @property
    @abstractmethod
    def metadata(self) -> EncoderMetadata:
        """Return the immutable feature-space identity."""

    @property
    def runtime_metadata(self) -> Mapping[str, Any]:
        """Record implementation versions that may affect numerical output."""
        return {}

    @abstractmethod
    def encode(self, rgb_images: Sequence[np.ndarray]) -> np.ndarray:
        """Return finite float features with shape ``[batch, feature_dim]``."""
