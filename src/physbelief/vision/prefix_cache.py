"""Frozen DINOv2 prefix-token cache for exact partial-last-block adaptation."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief.data.dataset import Stage0Dataset

from .dinov2 import (
    DinoV2Config,
    DinoV2SmallGlobalEncoder,
    preprocess_dinov2_image,
)

PREFIX_CACHE_VERSION = "physbelief-dinov2-prefix-cache-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PrefixSequence:
    frames: np.ndarray
    tokens: np.ndarray


class DinoPrefixCacheBuilder:
    def __init__(
        self,
        dataset: Stage0Dataset,
        config: DinoV2Config,
        cache_root: str | Path,
        *,
        prefix_blocks: int = 10,
        batch_size: int = 64,
        decode_workers: int = 8,
        preprocess_workers: int = 8,
    ) -> None:
        if prefix_blocks <= 0 or batch_size <= 0:
            raise ValueError("prefix blocks and batch size must be positive")
        self.dataset = dataset
        self.config = config
        self.cache_root = Path(cache_root).resolve()
        self.prefix_blocks = prefix_blocks
        self.batch_size = batch_size
        self.decode_workers = decode_workers
        self.preprocess_workers = preprocess_workers
        loaded = DinoV2SmallGlobalEncoder(config)
        self.model = loaded._model
        if self.model.chunked_blocks or prefix_blocks >= len(self.model.blocks):
            raise ValueError("prefix cache requires an unchunked proper DINOv2 prefix")
        self.metadata = loaded.metadata

    def _paths(self, participant: str, sequence: str) -> tuple[Path, Path]:
        root = self.cache_root / "tokens" / participant
        return root / f"{sequence}.frames.npy", root / f"{sequence}.tokens.npy"

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        return preprocess_dinov2_image(
            image,
            resize_shorter_edge=self.config.resize_shorter_edge,
            crop_size=self.config.crop_size,
        )

    def _encode_sequence(
        self, participant: str, sequence: str, frames: list[int]
    ) -> tuple[Path, Path]:
        frame_path, token_path = self._paths(participant, sequence)
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        token_parts: list[np.ndarray] = []
        loaded_frames: list[int] = []
        executor = ThreadPoolExecutor(max_workers=self.preprocess_workers)
        try:
            for records, images in self.dataset.iter_rgb_frame_batches(
                participant,
                sequence,
                frames,
                batch_size=self.batch_size,
                decode_workers=self.decode_workers,
            ):
                prepared = np.stack(list(executor.map(self._preprocess, images)))
                pixels = torch.from_numpy(prepared).to(self.config.device)
                with torch.inference_mode(), torch.autocast(
                    device_type=torch.device(self.config.device).type,
                    dtype=torch.float16,
                    enabled=torch.device(self.config.device).type == "cuda",
                ):
                    tokens = self.model.prepare_tokens_with_masks(pixels)
                    for block in self.model.blocks[: self.prefix_blocks]:
                        tokens = block(tokens)
                output = tokens.float().cpu().numpy()
                if not np.isfinite(output).all():
                    raise RuntimeError("DINOv2 prefix cache produced non-finite tokens")
                token_parts.append(output)
                loaded_frames.extend(int(record["frame"]) for record in records)
        finally:
            executor.shutdown()
        if loaded_frames != frames:
            raise RuntimeError("DINOv2 prefix cache changed frame ordering")
        tokens = np.concatenate(token_parts)
        expected_shape = (len(frames), 257, self.metadata.feature_dim)
        if tokens.shape != expected_shape:
            raise RuntimeError(f"prefix token shape {tokens.shape} != {expected_shape}")
        temporary_frames = frame_path.with_suffix(frame_path.suffix + f".{os.getpid()}.tmp")
        temporary_tokens = token_path.with_suffix(token_path.suffix + f".{os.getpid()}.tmp")
        with temporary_frames.open("wb") as handle:
            np.save(handle, np.asarray(frames, dtype=np.int64), allow_pickle=False)
        with temporary_tokens.open("wb") as handle:
            np.save(handle, tokens, allow_pickle=False)
        temporary_frames.replace(frame_path)
        temporary_tokens.replace(token_path)
        return frame_path, token_path

    def build(
        self,
        *,
        sequence_limit: int | None = None,
        shard_count: int = 1,
        shard_index: int = 0,
    ) -> dict[str, Any]:
        if shard_count <= 0 or not 0 <= shard_index < shard_count:
            raise ValueError("invalid prefix cache shard selection")
        tables = sorted(self.dataset.preprocessed_root.glob("frames/p_*/*.parquet"))
        tables = tables[shard_index::shard_count]
        if sequence_limit is not None:
            tables = tables[:sequence_limit]
        rows = []
        built = skipped = total_frames = 0
        for table_path in tables:
            participant = table_path.parent.name
            sequence = table_path.stem
            table = pq.read_table(table_path, columns=["frame", "joint_valid"])
            frames = [
                int(row["frame"])
                for row in table.to_pylist()
                if bool(row["joint_valid"])
            ]
            frame_path, token_path = self._paths(participant, sequence)
            complete = False
            if frame_path.is_file() and token_path.is_file():
                cached_frames = np.load(frame_path, mmap_mode="r")
                cached_tokens = np.load(token_path, mmap_mode="r")
                complete = (
                    np.array_equal(cached_frames, np.asarray(frames))
                    and cached_tokens.shape
                    == (len(frames), 257, self.metadata.feature_dim)
                    and cached_tokens.dtype == np.float32
                )
            if complete:
                skipped += 1
            else:
                frame_path, token_path = self._encode_sequence(
                    participant, sequence, frames
                )
                built += 1
            total_frames += len(frames)
            rows.append(
                {
                    "participant": participant,
                    "sequence": sequence,
                    "frames_path": frame_path.relative_to(self.cache_root).as_posix(),
                    "tokens_path": token_path.relative_to(self.cache_root).as_posix(),
                    "frames": len(frames),
                    "tokens_sha256": _sha256(token_path),
                    "status": "complete",
                }
            )
        suffix = "" if shard_count == 1 else f".shard-{shard_index:03d}-of-{shard_count:03d}"
        manifest_path = self.cache_root / f"manifest{suffix}.parquet"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), manifest_path, compression="zstd")
        metadata = {
            "cache_version": PREFIX_CACHE_VERSION,
            "encoder_name": self.metadata.encoder_name,
            "encoder_version": self.metadata.encoder_version,
            "weights_sha256": self.metadata.weights_sha256,
            "source_revision": self.metadata.source_revision,
            "preprocessing_version": self.metadata.preprocessing_version,
            "prefix_blocks": self.prefix_blocks,
            "remaining_trainable_blocks": len(self.model.blocks) - self.prefix_blocks,
            "token_shape": [257, self.metadata.feature_dim],
            "token_dtype": "float32",
            "generation_autocast_dtype": "float16",
        }
        (self.cache_root / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return {
            **metadata,
            "built_sequences": built,
            "skipped_sequences": skipped,
            "sequence_count": len(rows),
            "frame_count": total_frames,
            "manifest": str(manifest_path),
        }


class DinoPrefixStore:
    def __init__(self, cache_root: str | Path, *, memory_sequences: int = 2) -> None:
        self.cache_root = Path(cache_root).resolve()
        self.metadata = json.loads(
            (self.cache_root / "metadata.json").read_text(encoding="utf-8")
        )
        if self.metadata.get("cache_version") != PREFIX_CACHE_VERSION:
            raise ValueError("unsupported DINOv2 prefix cache version")
        manifests = sorted(self.cache_root.glob("manifest*.parquet"))
        if not manifests:
            raise FileNotFoundError("DINOv2 prefix cache manifest is missing")
        rows = []
        for path in manifests:
            rows.extend(pq.read_table(path).to_pylist())
        self.index = {(row["participant"], row["sequence"]): row for row in rows}
        self.memory_sequences = memory_sequences
        self._memory: OrderedDict[tuple[str, str], PrefixSequence] = OrderedDict()

    def load(self, participant: str, sequence: str) -> PrefixSequence:
        key = (participant, sequence)
        if key in self._memory:
            value = self._memory.pop(key)
            self._memory[key] = value
            return value
        try:
            row = self.index[key]
        except KeyError as error:
            raise KeyError(f"unknown DINOv2 prefix sequence {key}") from error
        value = PrefixSequence(
            frames=np.load(self.cache_root / row["frames_path"], mmap_mode="r"),
            tokens=np.load(self.cache_root / row["tokens_path"], mmap_mode="r"),
        )
        self._memory[key] = value
        while len(self._memory) > self.memory_sequences:
            self._memory.popitem(last=False)
        return value


def audit_dinov2_prefix_cache(
    dataset: Stage0Dataset,
    cache_root: str | Path,
    *,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Validate cache coverage, source frame identity, arrays, and optional hashes."""
    root = Path(cache_root).resolve()
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    manifests = sorted(root.glob("manifest*.parquet"))
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_rows = 0
    for manifest in manifests:
        for row in pq.read_table(manifest).to_pylist():
            key = (row["participant"], row["sequence"])
            previous = rows_by_key.get(key)
            if previous is not None:
                duplicate_rows += 1
                if previous != row:
                    raise RuntimeError(f"conflicting prefix cache manifest rows for {key}")
            rows_by_key[key] = row
    source_tables = sorted(dataset.preprocessed_root.glob("frames/p_*/*.parquet"))
    expected_keys = {(path.parent.name, path.stem) for path in source_tables}
    if set(rows_by_key) != expected_keys:
        missing = sorted(expected_keys - set(rows_by_key))
        extra = sorted(set(rows_by_key) - expected_keys)
        raise RuntimeError(f"prefix cache coverage mismatch: missing={missing}, extra={extra}")
    total_frames = 0
    total_token_bytes = 0
    hash_failures = []
    for source_path in source_tables:
        key = (source_path.parent.name, source_path.stem)
        row = rows_by_key[key]
        source = pq.read_table(source_path, columns=["frame", "joint_valid"])
        expected_frames = np.asarray(
            [
                int(value["frame"])
                for value in source.to_pylist()
                if bool(value["joint_valid"])
            ],
            dtype=np.int64,
        )
        frames_path = root / row["frames_path"]
        tokens_path = root / row["tokens_path"]
        frames = np.load(frames_path, mmap_mode="r")
        tokens = np.load(tokens_path, mmap_mode="r")
        expected_token_shape = (
            expected_frames.size,
            int(metadata["token_shape"][0]),
            int(metadata["token_shape"][1]),
        )
        if not np.array_equal(frames, expected_frames):
            raise RuntimeError(f"prefix cache frame mismatch for {key}")
        if tokens.shape != expected_token_shape or tokens.dtype != np.float32:
            raise RuntimeError(
                f"invalid prefix tokens for {key}: {tokens.shape}/{tokens.dtype}"
            )
        if not np.isfinite(tokens).all():
            raise RuntimeError(f"non-finite prefix tokens for {key}")
        if verify_hashes and _sha256(tokens_path) != row["tokens_sha256"]:
            hash_failures.append(f"{key[0]}/{key[1]}")
        total_frames += expected_frames.size
        total_token_bytes += tokens_path.stat().st_size
    if hash_failures:
        raise RuntimeError(f"prefix cache hash failures: {hash_failures}")
    return {
        "status": "complete",
        "cache_version": metadata["cache_version"],
        "manifest_files": len(manifests),
        "duplicate_identical_manifest_rows": duplicate_rows,
        "sequence_count": len(rows_by_key),
        "frame_count": total_frames,
        "token_bytes": total_token_bytes,
        "hashes_verified": verify_hashes,
        "hash_failure_count": len(hash_failures),
        "source_frame_identity": True,
        "token_dtype": metadata["token_dtype"],
        "token_shape": metadata["token_shape"],
        "weights_sha256": metadata["weights_sha256"],
        "preprocessing_version": metadata["preprocessing_version"],
    }
