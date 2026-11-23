"""Training contracts that make fold isolation explicit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from physbelief.datasets import DatasetAdapter
from physbelief.models import PredictiveDistribution, ProbabilisticModel
from physbelief.tasks import TaskDefinition


def assert_single_fold(table: pa.Table, fold_id: str) -> None:
    """Reject empty, missing, or cross-fold training/evaluation tables."""
    if "fold_id" not in table.column_names:
        raise ValueError("table does not contain fold_id")
    observed = set(table["fold_id"].to_pylist())
    if observed != {fold_id}:
        raise ValueError(f"expected only fold {fold_id!r}, found {sorted(observed)}")


@dataclass(frozen=True)
class FoldTrainingPlan:
    fold_id: str
    seed: int
    train_split: str = "train"
    validation_split: str = "validation"
    calibration_split: str = "calibration"

    def __post_init__(self) -> None:
        if not self.fold_id:
            raise ValueError("training plan requires a fold_id")
        roles = {self.train_split, self.validation_split, self.calibration_split}
        if roles != {"train", "validation", "calibration"}:
            raise ValueError("training plan must keep train, validation, and calibration distinct")


@dataclass(frozen=True)
class TrainingArtifact:
    model: ProbabilisticModel
    fold_id: str
    seed: int
    calibrated: bool
    metadata: Mapping[str, Any]


class Trainer(ABC):
    """Optimize one model using exactly one participant fold."""

    @abstractmethod
    def fit(
        self,
        adapter: DatasetAdapter,
        task: TaskDefinition,
        plan: FoldTrainingPlan,
    ) -> TrainingArtifact:
        """Fit and return one fold-specific model artifact."""


class ProbabilisticCalibrator(ABC):
    """Fit calibration parameters on the current fold's calibration split."""

    @abstractmethod
    def fit(
        self,
        predictions: PredictiveDistribution,
        targets: Sequence[float],
    ) -> ProbabilisticCalibrator:
        """Fit calibration state and return this calibrator."""

    @abstractmethod
    def apply(self, predictions: PredictiveDistribution) -> PredictiveDistribution:
        """Return calibrated predictive distributions."""
