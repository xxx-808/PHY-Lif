"""E3/E4 fixed-target belief revision semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .base import TargetDefinition, TaskDefinition


@dataclass(frozen=True)
class FixedTargetRevisionTask(TaskDefinition):
    experiment: str
    history_frames: int = 16
    horizon_frames: int = 9
    window_frames: int = 9
    unit: str = "published_N"

    def __post_init__(self) -> None:
        if self.experiment not in {"E3", "E4"}:
            raise ValueError("fixed-target revision task must be E3 or E4")

    @property
    def task_id(self) -> str:
        return f"{self.experiment.lower()}_fixed_target_revision"

    @property
    def source_manifest(self) -> str:
        return "revision_observations"

    @property
    def target(self) -> TargetDefinition:
        return TargetDefinition(
            name="future_mean_load",
            unit=self.unit,
            horizon_frames=self.horizon_frames,
            window_frames=self.window_frames,
        )

    def validate_row(self, row: Mapping[str, Any]) -> None:
        if row["task"] != self.experiment:
            raise ValueError("revision row belongs to another experiment")
        allowed = {"early", "intermediate", "full"} if self.experiment == "E3" else {
            "early",
            "no_new",
            "full",
        }
        if row["condition"] not in allowed:
            raise ValueError("invalid revision observation condition")
        if row["history_end_frame"] != row["observation_cutoff_frame"]:
            raise ValueError("revision history exceeds its observation cutoff")
        if row["decision_frame"] < row["observation_cutoff_frame"]:
            raise ValueError("revision decision precedes its observation")
        if row["observation_age_frames"] != (
            row["decision_frame"] - row["observation_cutoff_frame"]
        ):
            raise ValueError("revision observation age is inconsistent")
        expected = {
            "decision_to_target_start_frames": row["target_start_frame"]
            - row["decision_frame"],
            "decision_to_target_end_frames": row["target_end_frame"]
            - row["decision_frame"],
            "observation_to_target_start_frames": row["target_start_frame"]
            - row["observation_cutoff_frame"],
            "observation_to_target_end_frames": row["target_end_frame"]
            - row["observation_cutoff_frame"],
        }
        if any(row[field] != value for field, value in expected.items()):
            raise ValueError("revision lead-time fields are inconsistent")
        if row["target_end_frame"] - row["target_start_frame"] + 1 != self.window_frames:
            raise ValueError("revision target window does not match the task")
