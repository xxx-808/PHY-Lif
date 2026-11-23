"""Fold-scoped fitting and calibration contracts."""

from .batches import ModelBatch, TargetBatch, TargetStandardizer
from .calibration import GaussianDispersionCalibrator
from .contracts import (
    FoldTrainingPlan,
    ProbabilisticCalibrator,
    Trainer,
    TrainingArtifact,
    assert_single_fold,
)
from .e1_gmm import E1GMMTrainer, GMMRunResult

__all__ = [
    "E1GMMTrainer",
    "FoldTrainingPlan",
    "GMMRunResult",
    "GaussianDispersionCalibrator",
    "ModelBatch",
    "ProbabilisticCalibrator",
    "TargetBatch",
    "TargetStandardizer",
    "Trainer",
    "TrainingArtifact",
    "assert_single_fold",
]
