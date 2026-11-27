"""Fold-scoped forecast feature datasets backed by the immutable DINOv2 cache."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.training.contracts import assert_single_fold
from physbelief.vision import FeatureCache


@dataclass(frozen=True)
class SequenceFeatureBlock:
    frames: np.ndarray
    features: np.ndarray

    def history(self, start: int, end: int) -> np.ndarray:
        left = int(np.searchsorted(self.frames, start))
        right = int(np.searchsorted(self.frames, end, side="right"))
        selected_frames = self.frames[left:right]
        expected = np.arange(start, end + 1, dtype=np.int64)
        if not np.array_equal(selected_frames, expected):
            raise KeyError(f"feature block does not contain complete history {start}:{end}")
        return self.features[left:right]


class FrameFeatureStore:
    """Eager in-memory view of the complete validated frame cache."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache = FeatureCache(cache_root)
        manifest = pq.read_table(
            self.cache.cache_root / "feature_manifest.parquet",
            columns=["participant", "sequence", "status"],
        ).to_pylist()
        self.blocks: dict[tuple[str, str], SequenceFeatureBlock] = {}
        for row in manifest:
            if row["status"] != "complete":
                raise RuntimeError("feature manifest contains an incomplete sequence")
            key = (row["participant"], row["sequence"])
            frames, features = self.cache.load_sequence(*key)
            self.blocks[key] = SequenceFeatureBlock(frames, features)
        self.cache.clear_memory_cache()

    @property
    def feature_dim(self) -> int:
        return self.cache.feature_dim

    def history(
        self, participant: str, sequence: str, start: int, end: int
    ) -> np.ndarray:
        try:
            block = self.blocks[(participant, sequence)]
        except KeyError as error:
            raise KeyError(f"unknown feature sequence {participant}/{sequence}") from error
        return block.history(start, end)


@dataclass(frozen=True)
class CutoffFeatureBlock:
    cutoffs: np.ndarray
    history_starts: np.ndarray
    features: np.ndarray

    def clip(self, start: int, end: int) -> np.ndarray:
        index = int(np.searchsorted(self.cutoffs, end))
        if index >= self.cutoffs.size or int(self.cutoffs[index]) != end:
            raise KeyError(f"clip cache does not contain physical cutoff {end}")
        if int(self.history_starts[index]) != start:
            raise KeyError(f"clip cache history identity differs for {start}:{end}")
        return self.features[index : index + 1]


class CutoffClipFeatureStore:
    """Eager view of one pooled video feature per authorized physical cutoff."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root).resolve()
        self.metadata = json.loads(
            (self.cache_root / "cache_metadata.json").read_text(encoding="utf-8")
        )
        self._feature_dim = int(
            self.metadata.get("feature_dimension", self.metadata.get("feature_dim", 0))
        )
        if self._feature_dim <= 0:
            raise RuntimeError("clip cache metadata does not declare a positive feature dimension")
        self.metadata["encoder_fingerprint"] = self.metadata["index"]["sha256"]
        self.cache = self
        metadata = pq.read_table(
            self.cache_root / "shard_inventory.parquet",
            columns=["participant", "sequence", "status", "shard_path"],
        ).to_pylist()
        self.blocks: dict[tuple[str, str], CutoffFeatureBlock] = {}
        for row in metadata:
            if row["status"] != "complete":
                raise RuntimeError("clip feature inventory contains an incomplete sequence")
            table = pq.read_table(
                self.cache_root / row["shard_path"],
                columns=["cutoff_frame", "history_start_frame", "feature"],
            )
            features = np.asarray(table["feature"].to_pylist(), dtype=np.float32)
            if features.ndim != 2 or features.shape[1] != self._feature_dim:
                raise RuntimeError("clip feature shard has an unexpected dimension")
            if not np.isfinite(features).all():
                raise RuntimeError("clip feature shard contains non-finite values")
            key = (str(row["participant"]), str(row["sequence"]))
            self.blocks[key] = CutoffFeatureBlock(
                np.asarray(table["cutoff_frame"], dtype=np.int64),
                np.asarray(table["history_start_frame"], dtype=np.int64),
                features,
            )

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def history(
        self, participant: str, sequence: str, start: int, end: int
    ) -> np.ndarray:
        try:
            block = self.blocks[(participant, sequence)]
        except KeyError as error:
            raise KeyError(f"unknown clip feature sequence {participant}/{sequence}") from error
        return block.clip(start, end)


class ForecastFeatureDataset:
    """Torch-compatible dataset without importing torch into the core package."""

    def __init__(
        self,
        table: pa.Table,
        store: FrameFeatureStore,
        *,
        mode: Literal[
            "static_rgb",
            "temporal_gru",
            "temporal_transformer",
            "visual_rkn",
            "video_pooled",
        ],
        sample_limit: int | None = None,
    ) -> None:
        if mode not in {
            "static_rgb",
            "temporal_gru",
            "temporal_transformer",
            "visual_rkn",
            "video_pooled",
        }:
            raise ValueError(f"unsupported visual mode: {mode}")
        if table.num_rows == 0:
            raise ValueError("forecast dataset cannot be empty")
        fold_ids = set(table["fold_id"].to_pylist())
        if len(fold_ids) != 1:
            raise ValueError("forecast feature dataset must contain exactly one fold")
        assert_single_fold(table, next(iter(fold_ids)))
        if sample_limit is not None:
            if sample_limit <= 0:
                raise ValueError("sample_limit must be positive")
            table = table.slice(0, min(sample_limit, table.num_rows))
        self.table = table.combine_chunks()
        self.store = store
        self.mode = mode
        self.sample_ids = self.table["sample_id"].to_pylist()
        self.participants = self.table["participant"].to_pylist()
        self.sequences = self.table["sequence"].to_pylist()
        self.fold_ids = self.table["fold_id"].to_pylist()
        self.splits = self.table["split"].to_pylist()
        self.starts = np.asarray(self.table["history_start_frame"], dtype=np.int64)
        self.ends = np.asarray(self.table["history_end_frame"], dtype=np.int64)
        self.cutoffs = np.asarray(self.table["cutoff_frame"], dtype=np.int64)
        self.target_starts = np.asarray(self.table["target_start_frame"], dtype=np.int64)
        self.target_ends = np.asarray(self.table["target_end_frame"], dtype=np.int64)
        # float32 targets feed optimization exactly as in the frozen protocols;
        # float64 targets are the authoritative labels used for scoring/export.
        self.targets = np.asarray(self.table["target_force_N"], dtype=np.float32)
        self.targets_N = np.asarray(self.table["target_force_N"], dtype=np.float64)
        if np.any(self.ends != self.cutoffs):
            raise ValueError("forecast history does not end at cutoff")
        if np.any(self.ends - self.starts + 1 != 16):
            raise ValueError("visual forecast history must contain exactly 16 frames")

    def __len__(self) -> int:
        return int(self.targets.size)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.float32, int]:
        history = self.store.history(
            self.participants[index],
            self.sequences[index],
            int(self.starts[index]),
            int(self.ends[index]),
        )
        features = history[-1:] if self.mode in {"static_rgb", "video_pooled"} else history
        return features, self.targets[index], index

    def metadata(self, index: int) -> dict[str, Any]:
        metadata = {
            "sample_id": self.sample_ids[index],
            "participant": self.participants[index],
            "sequence": self.sequences[index],
            "fold_id": self.fold_ids[index],
            "split": self.splits[index],
            "history_start_frame": int(self.starts[index]),
            "history_end_frame": int(self.ends[index]),
            "cutoff_frame": int(self.cutoffs[index]),
            "target_start_frame": int(self.target_starts[index]),
            "target_end_frame": int(self.target_ends[index]),
            "target_force_N": float(self.targets_N[index]),
        }
        for name in (
            "source_id",
            "physical_cutoff_id",
            "task_id",
            "support_view",
            "horizon_frames",
            "aggregation_frames",
        ):
            if name in self.table.column_names:
                metadata[name] = self.table[name][index].as_py()
        return metadata
