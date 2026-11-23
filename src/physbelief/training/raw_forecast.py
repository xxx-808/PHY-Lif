"""Cutoff-safe raw RGB window blocks for partial visual adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

from physbelief.data.dataset import Stage0Dataset, resolve_rgb_history_bounds
from physbelief.training.contracts import assert_single_fold
from physbelief.vision.dinov2 import preprocess_dinov2_image


@dataclass(frozen=True)
class RawSequenceData:
    participant: str
    sequence: str
    pixels: np.ndarray
    frames: np.ndarray
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class RawWindowBlock:
    pixels: np.ndarray
    window_positions: np.ndarray
    targets: np.ndarray
    indices: np.ndarray
    source_frames: np.ndarray


class RawForecastDataset:
    """Group authorized dense forecast windows to reuse overlapping RGB frames."""

    def __init__(
        self,
        stage0: Stage0Dataset,
        table: pa.Table,
        *,
        resize_shorter_edge: int = 256,
        crop_size: int = 224,
        decode_workers: int = 8,
        preprocess_workers: int = 8,
        sample_limit: int | None = None,
    ) -> None:
        if table.num_rows == 0:
            raise ValueError("raw forecast dataset cannot be empty")
        fold_ids = set(table["fold_id"].to_pylist())
        if len(fold_ids) != 1:
            raise ValueError("raw forecast dataset must contain exactly one fold")
        assert_single_fold(table, next(iter(fold_ids)))
        if sample_limit is not None:
            if sample_limit <= 0:
                raise ValueError("sample_limit must be positive")
            table = table.slice(0, min(sample_limit, table.num_rows))
        self.stage0 = stage0
        self.table = table.combine_chunks()
        self.resize_shorter_edge = resize_shorter_edge
        self.crop_size = crop_size
        self.decode_workers = decode_workers
        self.preprocess_workers = preprocess_workers
        self.rows = self.table.to_pylist()
        self.targets = np.asarray(self.table["target_force_N"], dtype=np.float32)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            start, end, cutoff, _ = resolve_rgb_history_bounds(row)
            if end - start + 1 != 16 or end != cutoff:
                raise ValueError("E1.5 raw history must contain exactly 16 authorized frames")
            item = dict(row)
            item["dataset_index"] = index
            grouped[(row["participant"], row["sequence"])].append(item)
        self.groups = {
            key: tuple(sorted(rows, key=lambda value: int(value["cutoff_frame"])))
            for key, rows in grouped.items()
        }

    def __len__(self) -> int:
        return len(self.rows)

    def metadata(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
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

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        return preprocess_dinov2_image(
            image,
            resize_shorter_edge=self.resize_shorter_edge,
            crop_size=self.crop_size,
        )

    def load_sequence(
        self, participant: str, sequence: str, rows: tuple[dict[str, Any], ...]
    ) -> RawSequenceData:
        authorized_frames: set[int] = set()
        for row in rows:
            start, end, _, _ = resolve_rgb_history_bounds(row)
            authorized_frames.update(range(start, end + 1))
        frames = np.asarray(sorted(authorized_frames), dtype=np.int64)
        loaded_frames: list[int] = []
        prepared: list[np.ndarray] = []
        executor = ThreadPoolExecutor(max_workers=self.preprocess_workers)
        try:
            for records, images in self.stage0.iter_rgb_frame_batches(
                participant,
                sequence,
                frames.tolist(),
                batch_size=128,
                decode_workers=self.decode_workers,
            ):
                loaded_frames.extend(int(record["frame"]) for record in records)
                prepared.extend(executor.map(self._preprocess, images))
        finally:
            executor.shutdown()
        if loaded_frames != frames.tolist():
            raise RuntimeError("raw RGB loader changed the authorized frame ordering")
        pixels = np.stack(prepared).astype(np.float32, copy=False)
        if pixels.shape != (frames.size, 3, self.crop_size, self.crop_size):
            raise RuntimeError("raw RGB preprocessing produced an invalid tensor shape")
        if not np.isfinite(pixels).all():
            raise RuntimeError("raw RGB preprocessing produced non-finite pixels")
        return RawSequenceData(participant, sequence, pixels, frames, rows)

    def iter_sequences(self, *, shuffle: bool, seed: int) -> Iterator[RawSequenceData]:
        keys = list(self.groups)
        if shuffle:
            np.random.default_rng(seed).shuffle(keys)
        for participant, sequence in keys:
            yield self.load_sequence(
                participant, sequence, self.groups[(participant, sequence)]
            )

    @staticmethod
    def _block(sequence: RawSequenceData, rows: list[dict[str, Any]]) -> RawWindowBlock:
        starts = np.asarray([int(row["history_start_frame"]) for row in rows])
        ends = np.asarray([int(row["history_end_frame"]) for row in rows])
        first = int(starts.min())
        last = int(ends.max())
        left = int(np.searchsorted(sequence.frames, first))
        right = int(np.searchsorted(sequence.frames, last, side="right"))
        source_frames = sequence.frames[left:right]
        if not np.array_equal(source_frames, np.arange(first, last + 1)):
            raise RuntimeError("raw window block does not contain a continuous frame union")
        positions = starts[:, None] + np.arange(16)[None, :] - first
        if np.any(positions < 0) or np.any(positions >= source_frames.size):
            raise RuntimeError("raw history indexes outside its authorized frame union")
        if not np.array_equal(source_frames[positions[:, -1]], ends):
            raise RuntimeError("raw history does not end at its authorized cutoff")
        return RawWindowBlock(
            pixels=sequence.pixels[left:right],
            window_positions=positions.astype(np.int64),
            targets=np.asarray([row["target_force_N"] for row in rows], dtype=np.float32),
            indices=np.asarray([row["dataset_index"] for row in rows], dtype=np.int64),
            source_frames=source_frames,
        )

    def iter_window_blocks(
        self, *, block_size: int, shuffle: bool, seed: int
    ) -> Iterator[RawWindowBlock]:
        if block_size <= 0:
            raise ValueError("raw window block_size must be positive")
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
