"""Task-owned target and observation semantics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TargetDefinition:
    name: str
    unit: str
    horizon_frames: int
    window_frames: int

    def __post_init__(self) -> None:
        if not self.name or not self.unit:
            raise ValueError("target name and unit must be non-empty")
        if self.horizon_frames <= 0 or self.window_frames <= 0:
            raise ValueError("target horizon and window must be positive")
        if self.window_frames > self.horizon_frames:
            raise ValueError("target window cannot exceed horizon")


class TaskDefinition(ABC):
    """Validation boundary between manifests and experiment protocols."""

    @property
    @abstractmethod
    def task_id(self) -> str:
        """Stable task semantic identifier."""

    @property
    @abstractmethod
    def source_manifest(self) -> str:
        """Dataset adapter manifest name consumed by this task."""

    @property
    @abstractmethod
    def target(self) -> TargetDefinition:
        """Physical target definition."""

    @abstractmethod
    def validate_row(self, row: Mapping[str, Any]) -> None:
        """Reject a row that violates this task's target or observation rules."""
