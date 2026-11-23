"""Dense forecast windows backed by frozen DINOv2 prefix tokens."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

from physbelief.data.dataset import resolve_rgb_history_bounds
from physbelief.training.contracts import assert_single_fold
from physbelief.vision.prefix_cache import DinoPrefixStore

from .raw_forecast import RawSequenceData, RawWindowBlock


@dataclass(frozen=True)
class PrefixForecastDataset:
    store: DinoPrefixStore
    table: pa.Table
    sample_limit: int | None = None

    def __post_init__(self) -> None:
        table = self.table
        if table.num_rows == 0:
            raise ValueError("prefix forecast dataset cannot be empty")
        fold_ids = set(table["fold_id"].to_pylist())
        if len(fold_ids) != 1:
            raise ValueError("prefix forecast dataset must contain exactly one fold")
        assert_single_fold(table, next(iter(fold_ids)))
        if self.sample_limit is not None:
            if self.sample_limit <= 0:
                raise ValueError("sample_limit must be positive")
            table = table.slice(0, min(self.sample_limit, table.num_rows))
        table = table.combine_chunks()
        rows = table.to_pylist()
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for index, row in enumerate(rows):
            start, end, cutoff, _ = resolve_rgb_history_bounds(row)
            if end - start + 1 != 16 or end != cutoff:
                raise ValueError("prefix history must contain 16 authorized frames")
            item = dict(row)
            item["dataset_index"] = index
            grouped[(row["participant"], row["sequence"])].append(item)
        object.__setattr__(self, "table", table)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(
            self,
            "targets",
            np.asarray(table["target_force_N"], dtype=np.float32),
        )
        object.__setattr__(
            self,
            "groups",
            {
                key: tuple(sorted(values, key=lambda row: int(row["cutoff_frame"])))
                for key, values in grouped.items()
            },
        )

    def __len__(self) -> int:
        return len(self.rows)

    def metadata(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        output = {
            "sample_id": row["sample_id"],
            "participant": row["participant"],
            "sequence": row["sequence"],
            "fold_id": row["fold_id"],
            "split": row["split"],
            "history_start_frame": int(row["history_start_frame"]),
            "history_end_frame": int(row["history_end_frame"]),
            "cutoff_frame": int(row["cutoff_frame"]),
            "target_start_frame": int(row["target_start_frame"]),
            "target_end_frame": int(row["target_end_frame"]),
            "target_force_N": float(row["target_force_N"]),
        }
        # Preserve the frozen T1 identities when this dataset is backed by a
        # multi-horizon task manifest.  E1 tables do not contain these fields.
        for name in (
            "source_id",
            "physical_cutoff_id",
            "task_id",
            "support_view",
            "horizon_frames",
            "window_frames",
            "aggregation_frames",
            "observation_cutoff_frame",
            "decision_frame",
            "target_start_offset",
            "target_end_offset",
        ):
            if name in row:
                output[name] = row[name]
        return output

    def iter_sequences(self, *, shuffle: bool, seed: int) -> Iterator[RawSequenceData]:
        keys = list(self.groups)
        if shuffle:
            np.random.default_rng(seed).shuffle(keys)
        for participant, sequence in keys:
            cached = self.store.load(participant, sequence)
            yield RawSequenceData(
                participant=participant,
                sequence=sequence,
                pixels=cached.tokens,
                frames=cached.frames,
                rows=self.groups[(participant, sequence)],
            )

    @staticmethod
    def _block(sequence: RawSequenceData, rows: list[dict[str, Any]]) -> RawWindowBlock:
        starts = np.asarray([int(row["history_start_frame"]) for row in rows])
        ends = np.asarray([int(row["history_end_frame"]) for row in rows])
        first = int(starts.min())
        last = int(ends.max())
        left = int(np.searchsorted(sequence.frames, first))
        right = int(np.searchsorted(sequence.frames, last, side="right"))
        source_frames = np.asarray(sequence.frames[left:right])
        if not np.array_equal(source_frames, np.arange(first, last + 1)):
            raise RuntimeError("prefix block lacks a continuous authorized frame union")
        positions = starts[:, None] + np.arange(16)[None, :] - first
        if not np.array_equal(source_frames[positions[:, -1]], ends):
            raise RuntimeError("prefix history does not end at its cutoff")
        return RawWindowBlock(
            pixels=np.array(sequence.pixels[left:right], copy=True),
            window_positions=positions.astype(np.int64),
            targets=np.asarray([row["target_force_N"] for row in rows], dtype=np.float32),
            indices=np.asarray([row["dataset_index"] for row in rows], dtype=np.int64),
            source_frames=source_frames,
        )

    def iter_window_blocks(
        self, *, block_size: int, shuffle: bool, seed: int
    ) -> Iterator[RawWindowBlock]:
        generator = np.random.default_rng(seed)
        for sequence in self.iter_sequences(shuffle=shuffle, seed=seed):
            blocks = [
                list(sequence.rows[start : start + block_size])
                for start in range(0, len(sequence.rows), block_size)
            ]
            if shuffle:
                generator.shuffle(blocks)
            for rows in blocks:
                yield self._block(sequence, rows)
