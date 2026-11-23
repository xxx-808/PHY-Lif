"""E1 future aggregate-load target semantics, reusable by E2 and E6."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .base import TargetDefinition, TaskDefinition


@dataclass(frozen=True)
class TemporalAggregateLoadTask(TaskDefinition):
    """One versioned T1 scalar forecast target with explicit final-frame horizon."""

    registry_task_id: str
    horizon_frames: int
    aggregation_frames: int
    history_frames: int = 16
    unit: str = "published_N"

    def __post_init__(self) -> None:
        if not self.registry_task_id:
            raise ValueError("T1 task ID must be non-empty")
        TargetDefinition(
            name=self.registry_task_id,
            unit=self.unit,
            horizon_frames=self.horizon_frames,
            window_frames=self.aggregation_frames,
        )

    @property
    def task_id(self) -> str:
        return self.registry_task_id

    @property
    def source_manifest(self) -> str:
        return "t1_temporal_protocol_v2"

    @property
    def target(self) -> TargetDefinition:
        return TargetDefinition(
            name=self.task_id,
            unit=self.unit,
            horizon_frames=self.horizon_frames,
            window_frames=self.aggregation_frames,
        )

    @property
    def target_start_offset(self) -> int:
        return self.horizon_frames - self.aggregation_frames + 1

    def validate_row(self, row: Mapping[str, Any]) -> None:
        if row["task_id"] != self.task_id:
            raise ValueError("manifest task_id does not match the T1 task")
        if int(row["history_end_frame"]) != int(row["cutoff_frame"]):
            raise ValueError("forecast history does not end at its cutoff")
        if (
            int(row["history_end_frame"]) - int(row["history_start_frame"]) + 1
            != self.history_frames
        ):
            raise ValueError("forecast history length does not match the T1 task")
        if int(row["target_start_frame"]) - int(row["cutoff_frame"]) != self.target_start_offset:
            raise ValueError("target start offset does not match H/W")
        if int(row["target_end_frame"]) - int(row["cutoff_frame"]) != self.horizon_frames:
            raise ValueError("target final-frame horizon does not match H")
        if int(row["target_end_frame"]) - int(row["target_start_frame"]) + 1 != self.aggregation_frames:
            raise ValueError("target measurement count does not match W")
        if int(row["target_start_frame"]) <= int(row["history_end_frame"]):
            raise ValueError("future target overlaps the authorized RGB history")


@dataclass(frozen=True)
class FutureMeanLoadTask(TaskDefinition):
    history_frames: int = 16
    horizon_frames: int = 9
    window_frames: int = 9
    unit: str = "published_N"

    @property
    def task_id(self) -> str:
        return "future_mean_load"

    @property
    def source_manifest(self) -> str:
        return "forecast"

    @property
    def target(self) -> TargetDefinition:
        return TargetDefinition(
            name=self.task_id,
            unit=self.unit,
            horizon_frames=self.horizon_frames,
            window_frames=self.window_frames,
        )

    def validate_row(self, row: Mapping[str, Any]) -> None:
        if row["target_type"] != self.task_id:
            raise ValueError("forecast target_type does not match the task")
        if row["history_end_frame"] != row["cutoff_frame"]:
            raise ValueError("forecast history does not end at its cutoff")
        if row["history_end_frame"] - row["history_start_frame"] + 1 != self.history_frames:
            raise ValueError("forecast history length does not match the task")
        if row["target_end_frame"] - row["cutoff_frame"] != self.horizon_frames:
            raise ValueError("forecast horizon does not match the task")
        if row["target_end_frame"] - row["target_start_frame"] + 1 != self.window_frames:
            raise ValueError("forecast target window does not match the task")
