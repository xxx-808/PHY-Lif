"""Model boundary: authorized observations in, distributions out."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from physbelief.datasets import AuthorizedObservation

from .distributions import PredictiveDistribution


class ProbabilisticModel(ABC):
    """A fold-trained model that cannot request raw sensor data directly."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique trained artifact identifier."""

    @property
    @abstractmethod
    def configuration(self) -> Mapping[str, Any]:
        """Serializable model configuration used for this artifact."""

    @abstractmethod
    def predict(
        self, observations: Sequence[AuthorizedObservation]
    ) -> PredictiveDistribution:
        """Produce one scalar distribution per authorized observation."""
