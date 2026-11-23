"""Shared dataset boundary for authorized model inputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa


@dataclass(frozen=True)
class MeasurementSemantics:
    """Meaning and provenance of one dataset's physical regression target."""

    target_name: str
    unit: str
    source_field: str
    conversion_version: str
    description: str

    def __post_init__(self) -> None:
        for name in ("target_name", "unit", "source_field", "conversion_version"):
            if not getattr(self, name):
                raise ValueError(f"measurement {name} must be non-empty")


@dataclass(frozen=True)
class AuthorizedObservation:
    """RGB data already constrained by a dataset adapter's cutoff policy."""

    source_id: str
    participant: str
    sequence: str
    fold_id: str
    split: str
    observation_cutoff_frame: int
    decision_frame: int
    target_start_frame: int
    rgb_history: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if not self.source_id or not self.fold_id:
            raise ValueError("authorized observations require source_id and fold_id")
        if not self.rgb_history:
            raise ValueError("authorized RGB history cannot be empty")
        if self.decision_frame < self.observation_cutoff_frame:
            raise ValueError("decision cannot precede the authorized RGB cutoff")
        if self.observation_cutoff_frame >= self.target_start_frame:
            raise ValueError("authorized RGB reaches the future target")


class DatasetAdapter(ABC):
    """Dataset-owned reading, versioning, and measurement semantics."""

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Stable dataset family name."""

    @property
    @abstractmethod
    def dataset_version(self) -> str:
        """Immutable source or release version used by the adapter."""

    @property
    @abstractmethod
    def measurement(self) -> MeasurementSemantics:
        """Physical target convention exposed by this adapter."""

    @abstractmethod
    def rows(self, fold_id: str, split: str, manifest: str) -> pa.Table:
        """Return one explicit fold and split from a supported manifest."""

    @abstractmethod
    def load_observation(self, row: Mapping[str, Any]) -> AuthorizedObservation:
        """Load only model-visible inputs authorized by the sample row."""

    def load_observations(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[AuthorizedObservation, ...]:
        return tuple(self.load_observation(row) for row in rows)
