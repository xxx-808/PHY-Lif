"""Reusable, modality-separated readers for Stage 0 derived metadata."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

VALID_SPLITS = frozenset({"train", "validation", "calibration"})


def resolve_rgb_history_bounds(sample: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return strict `(start, end, observation_cutoff, decision)` permissions.

    Forecast rows use `cutoff_frame`. Revision observations use the independent
    `observation_cutoff_frame`; in particular, E4 No-new may have a later
    `decision_frame` while retaining the earlier RGB cutoff.
    """
    start = int(sample["history_start_frame"])
    end = int(sample["history_end_frame"])
    if "observation_cutoff_frame" in sample:
        observation_cutoff = int(sample["observation_cutoff_frame"])
    elif "cutoff_frame" in sample:
        observation_cutoff = int(sample["cutoff_frame"])
    else:
        raise KeyError("sample needs observation_cutoff_frame or cutoff_frame")
    decision = int(sample.get("decision_frame", observation_cutoff))
    if start > end:
        raise ValueError("history start is after history end")
    if end != observation_cutoff:
        raise ValueError("history_end_frame must equal the authorized observation cutoff")
    if decision < observation_cutoff:
        raise ValueError("decision frame cannot precede the last visible RGB frame")
    if observation_cutoff >= int(sample["target_start_frame"]):
        raise ValueError("observation cutoff reaches the future target")
    return start, end, observation_cutoff, decision


class Stage0Dataset:
    """Resolve derived metadata back to raw RGB and pressure shards.

    RGB history and sensor access are separate methods by design. Model input
    code should call :meth:`load_rgb_history`; labels are already materialized
    in forecast manifests and raw force remains available only via an explicit
    sensor method.
    """

    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.raw_data_root = Path(raw_data_root).resolve()
        self.preprocessed_root = self.project_root / "01_preprocessed"
        self.samples_root = self.project_root / "02_benchmark_samples"
        self._frame_maps: OrderedDict[
            tuple[str, str], dict[int, dict[str, Any]]
        ] = OrderedDict()

    def for_fold(self, fold_id: str) -> FoldDataView:
        """Create an explicit fold-scoped view; cross-fold reads are rejected."""
        protocol = json.loads(
            (self.samples_root / "splits.json").read_text(encoding="utf-8")
        )
        known = {fold["fold_id"] for fold in protocol["folds"]}
        if fold_id not in known:
            raise ValueError(f"unknown fold_id {fold_id!r}; expected one of {sorted(known)}")
        return FoldDataView(self, fold_id)

    def frame_table_path(self, participant: str, sequence: str) -> Path:
        return self.preprocessed_root / "frames" / participant / f"{sequence}.parquet"

    def label_table_path(self, participant: str, sequence: str) -> Path:
        return self.preprocessed_root / "labels" / participant / f"{sequence}.parquet"

    def _frame_map(self, participant: str, sequence: str) -> dict[int, dict[str, Any]]:
        key = (participant, sequence)
        try:
            cached = self._frame_maps.pop(key)
        except KeyError:
            cached = None
        if cached is not None:
            self._frame_maps[key] = cached
            return cached
        table = pq.read_table(self.frame_table_path(participant, sequence))
        output = {int(row["frame"]): row for row in table.to_pylist()}
        self._frame_maps[key] = output
        if len(self._frame_maps) > 64:
            self._frame_maps.popitem(last=False)
        return output

    def frame_record(self, participant: str, sequence: str, frame: int) -> dict[str, Any]:
        try:
            return self._frame_map(participant, sequence)[int(frame)]
        except KeyError as error:
            raise KeyError(f"unknown frame {participant}/{sequence}/{frame}") from error

    def _read_value(self, record: dict[str, Any], modality: str, column: str) -> Any:
        if modality == "rgb":
            path_key, group_key, row_key = "rgb_path", "rgb_row_group", "rgb_row_in_group"
        elif modality == "pressure":
            path_key, group_key, row_key = (
                "pressure_path",
                "pressure_row_group",
                "pressure_row_in_group",
            )
        else:
            raise ValueError(f"unsupported modality: {modality}")
        shard = self.raw_data_root / record[path_key]
        row_group = int(record[group_key])
        row_in_group = int(record[row_key])
        table = pq.ParquetFile(shard).read_row_group(row_group, columns=["frame", column])
        actual_frame = int(table["frame"][row_in_group].as_py())
        if actual_frame != int(record["frame"]):
            raise RuntimeError(
                f"stale row reference for {shard}: expected {record['frame']}, got {actual_frame}"
            )
        return table[column][row_in_group].as_py()

    def load_rgb_bytes(self, participant: str, sequence: str, frame: int) -> bytes:
        record = self.frame_record(participant, sequence, frame)
        if not record["rgb_valid"]:
            raise ValueError(f"RGB is invalid for {participant}/{sequence}/{frame}")
        image = self._read_value(record, "rgb", "image")
        payload = image["bytes"] if image else None
        if not payload:
            raise ValueError(f"RGB payload is empty for {participant}/{sequence}/{frame}")
        return payload

    def load_rgb(self, participant: str, sequence: str, frame: int) -> np.ndarray:
        return self._decode_rgb(self.load_rgb_bytes(participant, sequence, frame))

    @staticmethod
    def _decode_rgb(payload: bytes) -> np.ndarray:
        with Image.open(BytesIO(payload)) as image:
            return np.asarray(image.convert("RGB"))

    def load_raw_force(self, participant: str, sequence: str, frame: int) -> np.ndarray:
        record = self.frame_record(participant, sequence, frame)
        if not record["pressure_valid"]:
            raise ValueError(f"force is invalid for {participant}/{sequence}/{frame}")
        values = self._read_value(record, "pressure", "force")
        return np.asarray(values, dtype=np.float32).reshape(105, 185)

    def iter_rgb_frame_batches(
        self,
        participant: str,
        sequence: str,
        frames: Sequence[int],
        *,
        batch_size: int,
        decode_workers: int = 1,
    ) -> Iterator[tuple[list[dict[str, Any]], list[np.ndarray]]]:
        """Decode selected RGB frames while reading every Parquet row group once.

        This low-level method supports offline feature-cache construction. Model
        input code must continue to use :meth:`load_rgb_history`, which applies
        per-sample cutoff authorization before calling this method.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if decode_workers <= 0:
            raise ValueError("decode_workers must be positive")
        ordered_frames = [int(frame) for frame in frames]
        if len(set(ordered_frames)) != len(ordered_frames):
            raise ValueError("requested RGB frames must be unique")
        if ordered_frames != sorted(ordered_frames):
            raise ValueError("requested RGB frames must be ordered")
        records = [
            self.frame_record(participant, sequence, frame) for frame in ordered_frames
        ]
        if any(not record["rgb_valid"] for record in records):
            raise ValueError("requested frames include an invalid RGB frame")

        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for record in records:
            key = (record["rgb_path"], int(record["rgb_row_group"]))
            grouped.setdefault(key, []).append(record)

        batch_records: list[dict[str, Any]] = []
        batch_payloads: list[bytes] = []
        executor = (
            ThreadPoolExecutor(max_workers=decode_workers)
            if decode_workers > 1
            else None
        )
        try:
            for (relative_path, row_group), group_records in grouped.items():
                shard = self.raw_data_root / relative_path
                table = pq.ParquetFile(shard).read_row_group(
                    row_group, columns=["frame", "image"]
                )
                for record in group_records:
                    row_in_group = int(record["rgb_row_in_group"])
                    actual_frame = int(table["frame"][row_in_group].as_py())
                    if actual_frame != int(record["frame"]):
                        raise RuntimeError(
                            f"stale row reference for {shard}: expected {record['frame']}, "
                            f"got {actual_frame}"
                        )
                    image = table["image"][row_in_group].as_py()
                    payload = image["bytes"] if image else None
                    if not payload:
                        raise ValueError(
                            f"RGB payload is empty for {record['participant']}/"
                            f"{record['sequence']}/{record['frame']}"
                        )
                    batch_records.append(record)
                    batch_payloads.append(payload)
                    if len(batch_payloads) == batch_size:
                        batch_images = (
                            list(executor.map(self._decode_rgb, batch_payloads))
                            if executor is not None
                            else [self._decode_rgb(value) for value in batch_payloads]
                        )
                        yield batch_records, batch_images
                        batch_records, batch_payloads = [], []
            if batch_payloads:
                batch_images = (
                    list(executor.map(self._decode_rgb, batch_payloads))
                    if executor is not None
                    else [self._decode_rgb(value) for value in batch_payloads]
                )
                yield batch_records, batch_images
        finally:
            if executor is not None:
                executor.shutdown()

    def load_rgb_history(self, sample: dict[str, Any]) -> list[np.ndarray]:
        """Load only the legal model-visible RGB history for one sample/condition."""
        start, end, _, _ = resolve_rgb_history_bounds(sample)
        output: list[np.ndarray] = []
        for _, images in self.iter_rgb_frame_batches(
            sample["participant"],
            sample["sequence"],
            list(range(start, end + 1)),
            batch_size=max(1, end - start + 1),
        ):
            output.extend(images)
        return output


@dataclass(frozen=True)
class FoldDataView:
    """The only training-facing manifest view: one explicit fold at a time."""

    dataset: Stage0Dataset
    fold_id: str

    def _rows(self, filename: str, split: str) -> pa.Table:
        if split not in VALID_SPLITS:
            raise ValueError(f"invalid split {split!r}; expected one of {sorted(VALID_SPLITS)}")
        table = pq.read_table(
            self.dataset.samples_root / filename,
            filters=[("fold_id", "=", self.fold_id), ("split", "=", split)],
        )
        if table.num_rows and set(table["fold_id"].to_pylist()) != {self.fold_id}:
            raise RuntimeError("fold filter leaked rows from another fold")
        return table

    def forecast_samples(self, split: str) -> pa.Table:
        return self._rows("forecast_manifest.parquet", split)

    def revision_chains(self, split: str) -> pa.Table:
        return self._rows("revision_chains.parquet", split)

    def revision_observations(self, split: str) -> pa.Table:
        return self._rows("revision_observations.parquet", split)

    def prediction_provenance(
        self, sample: dict[str, Any], *, model_id: str
    ) -> dict[str, Any]:
        """Build mandatory fold/model provenance for a later prediction row."""
        sample_fold = sample.get("fold_id")
        if sample_fold != self.fold_id:
            raise ValueError(
                f"sample belongs to {sample_fold!r}, but model view is {self.fold_id!r}"
            )
        source_id = sample.get("sample_id") or sample.get("observation_id")
        if not source_id:
            raise KeyError("sample needs sample_id or observation_id")
        if not model_id:
            raise ValueError("model_id must be non-empty")
        return {
            "source_id": source_id,
            "fold_id": self.fold_id,
            "model_fold_id": self.fold_id,
            "model_id": model_id,
            "split": sample["split"],
            "participant": sample["participant"],
            "sequence": sample["sequence"],
        }


def event_label_interface() -> dict[str, Any]:
    """Document the deferred E5 interface without inventing event thresholds."""
    return {
        "status": "deferred_pending_scientific_validation",
        "input": "ordered frame-level published load trajectory within joint_segment_id",
        "required_output_fields": [
            "participant",
            "sequence",
            "frame",
            "event_type",
            "event_valid",
            "event_definition_version",
        ],
        "authoritative_event_types": [],
        "thresholds": None,
    }

