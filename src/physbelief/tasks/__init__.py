"""Reusable benchmark task definitions."""

from .base import TaskDefinition, TargetDefinition
from .load_forecast import FutureMeanLoadTask, TemporalAggregateLoadTask
from .revision import FixedTargetRevisionTask

__all__ = [
    "FixedTargetRevisionTask",
    "FutureMeanLoadTask",
    "TemporalAggregateLoadTask",
    "TargetDefinition",
    "TaskDefinition",
]
