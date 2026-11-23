"""Thin training adapter over the immutable T1 temporal protocol manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .t1_protocol import SupportView, T1FoldView, T1ProtocolDataset

Role = Literal["train", "validation", "calibration"]


def canonical_forecast_table(table: pa.Table) -> pa.Table:
    """Add the legacy forecast aliases consumed by the shared E1 trainers.

    The official T1 columns remain present.  No target is recomputed here: the
    alias points directly at ``target_value_N`` from the frozen task manifest.
    """

    aliases = {
        "participant": "participant_id",
        "sequence": "sequence_id",
        "target_force_N": "target_value_N",
    }
    output = table
    for destination, source in aliases.items():
        if destination in output.column_names:
            if not output[destination].equals(output[source]):
                raise ValueError(f"conflicting T1 training alias {destination!r}")
            continue
        output = output.append_column(destination, output[source])
    return output


def filter_predictions_to_common_support(
    predictions: pa.Table, common_manifest_path: str | Path
) -> pa.Table:
    """Identity-filter task predictions for matched cross-task evaluation."""

    required = {"physical_cutoff_id", "task_id", "sample_id"}
    missing = required - set(predictions.column_names)
    if missing:
        raise ValueError(f"prediction table lacks T1 identity columns: {sorted(missing)}")
    if len(set(predictions["sample_id"].to_pylist())) != predictions.num_rows:
        raise ValueError("prediction table contains duplicate task samples")
    common = pq.read_table(
        common_manifest_path, columns=["physical_cutoff_id", "task_id"]
    )
    task_ids = set(predictions["task_id"].to_pylist())
    if len(task_ids) != 1 or task_ids != set(common["task_id"].to_pylist()):
        raise ValueError("prediction and common-support task identities do not match")
    identities = pa.array(
        common["physical_cutoff_id"].to_pylist(), type=pa.string()
    )
    filtered = predictions.filter(
        pc.is_in(predictions["physical_cutoff_id"], value_set=identities)
    )
    if len(set(filtered["physical_cutoff_id"].to_pylist())) != filtered.num_rows:
        raise ValueError("common-support prediction view contains duplicate physical cutoffs")
    return filtered


class T1TrainingDataSource:
    """Select exactly one task and expose fold-scoped trainer-compatible views."""

    def __init__(
        self,
        project_root: str | Path,
        task_id: str,
        *,
        support: SupportView = "natural",
        protocol_dataset: T1ProtocolDataset | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.dataset = protocol_dataset or T1ProtocolDataset(self.project_root)
        if task_id not in self.dataset._tasks:
            raise ValueError(f"unknown T1 task {task_id!r}")
        if support != "natural":
            raise ValueError("formal T1 training must use full natural support")
        self.task_id = task_id
        self.support = support

    @property
    def task(self) -> dict:
        return dict(self.dataset._tasks[self.task_id])

    @property
    def natural_manifest_path(self) -> Path:
        return self.dataset.release_root / "manifests/natural" / f"{self.task_id}.parquet"

    @property
    def common_manifest_path(self) -> Path:
        return self.dataset.release_root / "manifests/common" / f"{self.task_id}.parquet"

    def for_fold(self, fold_id: str) -> T1TrainingFoldView:
        return T1TrainingFoldView(self, self.dataset.for_fold(fold_id))


@dataclass(frozen=True)
class T1TrainingFoldView:
    source: T1TrainingDataSource
    fold: T1FoldView

    @property
    def fold_id(self) -> str:
        return self.fold.fold_id

    def forecast_samples(self, split: Role) -> pa.Table:
        return self.samples(split, support="natural")

    def samples(self, split: Role, *, support: SupportView) -> pa.Table:
        table = self.fold.samples(self.source.task_id, split, support=support)
        if set(table["task_id"].to_pylist()) != {self.source.task_id}:
            raise RuntimeError("T1 task selection mixed rows from another task")
        if len(set(table["sample_id"].to_pylist())) != table.num_rows:
            raise RuntimeError("T1 role view contains duplicate task samples")
        if len(set(table["physical_cutoff_id"].to_pylist())) != table.num_rows:
            raise RuntimeError("T1 role view contains duplicate physical cutoffs")
        return canonical_forecast_table(table)
