"""Strict separation between model-visible inputs and supervised targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelBatch:
    rgb_features: np.ndarray
    attention_mask: np.ndarray
    observation_cutoff_frame: np.ndarray
    decision_frame: np.ndarray
    target_start_offset: np.ndarray
    target_end_offset: np.ndarray

    def __post_init__(self) -> None:
        features = np.asarray(self.rgb_features)
        mask = np.asarray(self.attention_mask)
        if features.ndim != 3 or mask.shape != features.shape[:2]:
            raise ValueError("RGB features must be [B,L,D] with an aligned [B,L] mask")
        if not np.isfinite(features).all() or mask.dtype != np.bool_:
            raise ValueError("model features must be finite and attention mask boolean")
        batch = features.shape[0]
        arrays = (
            self.observation_cutoff_frame,
            self.decision_frame,
            self.target_start_offset,
            self.target_end_offset,
        )
        if any(np.asarray(value).shape != (batch,) for value in arrays):
            raise ValueError("model timing arrays must have shape [B]")
        if np.any(np.asarray(self.decision_frame) < np.asarray(self.observation_cutoff_frame)):
            raise ValueError("decision time cannot precede observation cutoff")
        if np.any(np.asarray(self.target_start_offset) <= 0):
            raise ValueError("future target must start after the observation cutoff")


@dataclass(frozen=True)
class TargetBatch:
    target_force_N: np.ndarray
    sample_id: tuple[str, ...]
    fold_id: tuple[str, ...]

    def __post_init__(self) -> None:
        targets = np.asarray(self.target_force_N, dtype=np.float64)
        if targets.ndim != 1 or not np.isfinite(targets).all():
            raise ValueError("target_force_N must be a finite one-dimensional array")
        if len(self.sample_id) != targets.size or len(self.fold_id) != targets.size:
            raise ValueError("target identifiers must align with target_force_N")
        if len(set(self.fold_id)) != 1:
            raise ValueError("a target batch cannot mix participant folds")


@dataclass(frozen=True)
class TargetStandardizer:
    mean_N: float
    scale_N: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean_N) or not np.isfinite(self.scale_N):
            raise ValueError("target standardization parameters must be finite")
        if self.scale_N <= 0:
            raise ValueError("target standardization scale must be positive")

    @classmethod
    def fit(cls, targets_N: np.ndarray) -> TargetStandardizer:
        values = np.asarray(targets_N, dtype=np.float64)
        if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
            raise ValueError("training targets must be a non-empty finite vector")
        scale = float(np.std(values, ddof=0))
        if scale <= 0:
            raise ValueError("training targets have zero variance")
        return cls(mean_N=float(np.mean(values)), scale_N=scale)

    def transform(self, targets_N: np.ndarray) -> np.ndarray:
        return (np.asarray(targets_N, dtype=np.float64) - self.mean_N) / self.scale_N

    def inverse_distribution(
        self, location_standardized: np.ndarray, scale_standardized: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        location = np.asarray(location_standardized, dtype=np.float64)
        scale = np.asarray(scale_standardized, dtype=np.float64)
        if location.shape != scale.shape or np.any(scale <= 0):
            raise ValueError("standardized distribution parameters are invalid")
        return location * self.scale_N + self.mean_N, scale * self.scale_N
