"""Atomic, indexed frame feature cache with cutoff-safe history lookup."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.data.common import StreamingParquetWriter
from physbelief.data.dataset import Stage0Dataset, resolve_rgb_history_bounds

from .base import FrameFeatureEncoder

FEATURE_CACHE_VERSION = "physbelief-frame-feature-cache-v1"
SUPPORTED_DTYPES = {"float16": np.dtype("<f2"), "float32": np.dtype("<f4")}


FEATURE_SCHEMA = pa.schema(
    [
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("frame", pa.int64()),
        ("feature_bytes", pa.binary()),
        ("feature_dim", pa.int32()),
        ("feature_dtype", pa.string()),
        ("encoder_name", pa.string()),
        ("encoder_version", pa.string()),
        ("preprocessing_version", pa.string()),
        ("source_frame_reference", pa.string()),
        ("source_rgb_path", pa.string()),
        ("source_rgb_row_group", pa.int32()),
        ("source_rgb_row_in_group", pa.int32()),
    ]
)


MANIFEST_SCHEMA = pa.schema(
    [
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("cache_path", pa.string()),
        ("expected_frames", pa.int32()),
        ("cached_frames", pa.int32()),
        ("first_frame", pa.int64()),
        ("last_frame", pa.int64()),
        ("file_sha256", pa.string()),
        ("status", pa.string()),
    ]
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass(frozen=True)
class CachedFeatureHistory:
    participant: str
    sequence: str
    frames: tuple[int, ...]
    features: np.ndarray
    observation_cutoff_frame: int
    decision_frame: int

    def __post_init__(self) -> None:
        if not self.frames or self.frames[-1] != self.observation_cutoff_frame:
            raise ValueError("cached history does not end at its authorized cutoff")
        if self.features.shape[0] != len(self.frames):
            raise ValueError("cached frames and features are not aligned")
        if self.decision_frame < self.observation_cutoff_frame:
            raise ValueError("cached history decision precedes its observation")


class FeatureCacheBuilder:
    """Build one immutable cache file per Stage 0 sequence."""

    def __init__(
        self,
        dataset: Stage0Dataset,
        encoder: FrameFeatureEncoder,
        cache_root: str | Path,
        *,
        dataset_name: str,
        dataset_version: str,
        feature_dtype: str = "float16",
        batch_size: int = 32,
        decode_workers: int = 1,
    ) -> None:
        if feature_dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"unsupported feature dtype: {feature_dtype}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if decode_workers <= 0:
            raise ValueError("decode_workers must be positive")
        self.dataset = dataset
        self.encoder = encoder
        self.cache_root = Path(cache_root).resolve()
        self.dataset_name = dataset_name
        self.dataset_version = dataset_version
        self.feature_dtype = feature_dtype
        self.numpy_dtype = SUPPORTED_DTYPES[feature_dtype]
        self.batch_size = batch_size
        self.decode_workers = decode_workers

    @property
    def metadata_path(self) -> Path:
        return self.cache_root / "cache_metadata.json"

    def _metadata(self) -> dict[str, Any]:
        encoder = self.encoder.metadata
        return {
            "cache_version": FEATURE_CACHE_VERSION,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "encoder": asdict(encoder),
            "encoder_fingerprint": encoder.fingerprint,
            "feature_dtype": self.feature_dtype,
            "feature_byte_order": "little",
            "generation": {
                "batch_size": self.batch_size,
                "decode_workers": self.decode_workers,
                "sequence_order": "participant_sequence_lexicographic",
                "frame_selection": "stage0_joint_valid",
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
                **self.encoder.runtime_metadata,
            },
        }

    def _prepare_metadata(self) -> None:
        expected = self._metadata()
        if self.metadata_path.exists():
            actual = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            stable_keys = (
                "cache_version",
                "dataset_name",
                "dataset_version",
                "encoder_fingerprint",
                "feature_dtype",
                "feature_byte_order",
                "generation",
                "software",
            )
            if any(actual.get(key) != expected[key] for key in stable_keys):
                raise RuntimeError("cache metadata does not match this build configuration")
            return
        expected["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(self.metadata_path, expected)

    def _frame_tables(self) -> list[Path]:
        return sorted(self.dataset.preprocessed_root.glob("frames/p_*/*.parquet"))

    def _cache_path(self, participant: str, sequence: str) -> Path:
        return self.cache_root / "features" / participant / f"{sequence}.parquet"

    def _source_rows(self, path: Path) -> list[dict[str, Any]]:
        rows = pq.read_table(path).to_pylist()
        return sorted(
            (row for row in rows if row["joint_valid"]), key=lambda row: int(row["frame"])
        )

    def _existing_is_complete(
        self, path: Path, participant: str, sequence: str, expected_frames: list[int]
    ) -> bool:
        if not path.is_file():
            return False
        try:
            table = pq.read_table(path, schema=FEATURE_SCHEMA)
        except (OSError, pa.ArrowException):
            return False
        rows = table.to_pylist()
        if (
            len(rows) != len(expected_frames)
            or [int(row["frame"]) for row in rows] != expected_frames
            or {row["participant"] for row in rows} != {participant}
            or {row["sequence"] for row in rows} != {sequence}
        ):
            return False
        metadata = self.encoder.metadata
        for row in rows:
            if (
                row["feature_dim"] != metadata.feature_dim
                or row["feature_dtype"] != self.feature_dtype
                or row["encoder_name"] != metadata.encoder_name
                or row["encoder_version"] != metadata.encoder_version
                or row["preprocessing_version"] != metadata.preprocessing_version
            ):
                return False
            feature = np.frombuffer(row["feature_bytes"], dtype=self.numpy_dtype)
            if feature.size != metadata.feature_dim or not np.isfinite(feature).all():
                return False
        return True

    def _build_sequence(
        self, participant: str, sequence: str, source_rows: list[dict[str, Any]]
    ) -> Path:
        output = self._cache_path(participant, sequence)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        if temporary.exists():
            temporary.unlink()
        writer = StreamingParquetWriter(temporary, FEATURE_SCHEMA, batch_size=4096)
        frames = [int(row["frame"]) for row in source_rows]
        try:
            for records, images in self.dataset.iter_rgb_frame_batches(
                participant,
                sequence,
                frames,
                batch_size=self.batch_size,
                decode_workers=self.decode_workers,
            ):
                features = np.asarray(self.encoder.encode(images))
                expected_shape = (len(records), self.encoder.metadata.feature_dim)
                if features.shape != expected_shape:
                    raise RuntimeError(
                        f"encoder output shape {features.shape} != {expected_shape}"
                    )
                if not np.isfinite(features).all():
                    raise RuntimeError("encoder produced non-finite features")
                encoded = np.asarray(features, dtype=self.numpy_dtype)
                if not np.isfinite(encoded).all():
                    raise RuntimeError(
                        f"encoder features overflowed when converted to {self.feature_dtype}"
                    )
                for record, feature in zip(records, encoded):
                    reference = (
                        f"{record['rgb_path']}#row_group={record['rgb_row_group']}"
                        f"&row={record['rgb_row_in_group']}"
                    )
                    writer.append(
                        {
                            "participant": participant,
                            "sequence": sequence,
                            "frame": int(record["frame"]),
                            "feature_bytes": feature.tobytes(order="C"),
                            "feature_dim": self.encoder.metadata.feature_dim,
                            "feature_dtype": self.feature_dtype,
                            "encoder_name": self.encoder.metadata.encoder_name,
                            "encoder_version": self.encoder.metadata.encoder_version,
                            "preprocessing_version": self.encoder.metadata.preprocessing_version,
                            "source_frame_reference": reference,
                            "source_rgb_path": record["rgb_path"],
                            "source_rgb_row_group": int(record["rgb_row_group"]),
                            "source_rgb_row_in_group": int(record["rgb_row_in_group"]),
                        }
                    )
            count = writer.close()
            writer.writer = None
            if count != len(source_rows):
                raise RuntimeError(f"cached {count} frames, expected {len(source_rows)}")
            temporary.replace(output)
        finally:
            if writer.writer is not None:
                writer.writer.close()
            if temporary.exists():
                temporary.unlink()
        return output

    def build(
        self,
        *,
        overwrite: bool = False,
        sequence_limit: int | None = None,
        shard_count: int = 1,
        shard_index: int = 0,
    ) -> dict[str, Any]:
        if shard_count <= 0:
            raise ValueError("shard_count must be positive")
        if not 0 <= shard_index < shard_count:
            raise ValueError("shard_index must be in [0, shard_count)")
        if sequence_limit is not None and shard_count != 1:
            raise ValueError("sequence_limit cannot be combined with sharding")
        self._prepare_metadata()
        all_frame_tables = self._frame_tables()
        if not all_frame_tables:
            raise FileNotFoundError("no Stage 0 frame tables were found")
        frame_tables = all_frame_tables[shard_index::shard_count]
        if sequence_limit is not None:
            if sequence_limit <= 0:
                raise ValueError("sequence_limit must be positive")
            frame_tables = frame_tables[:sequence_limit]
        manifest_rows: list[dict[str, Any]] = []
        encoded_sequences = skipped_sequences = total_frames = 0
        for frame_table in frame_tables:
            participant = frame_table.parent.name
            sequence = frame_table.stem
            source_rows = self._source_rows(frame_table)
            frames = [int(row["frame"]) for row in source_rows]
            if not frames:
                raise RuntimeError(f"no joint-valid frames for {participant}/{sequence}")
            output = self._cache_path(participant, sequence)
            if not overwrite and self._existing_is_complete(
                output, participant, sequence, frames
            ):
                skipped_sequences += 1
            else:
                output = self._build_sequence(participant, sequence, source_rows)
                encoded_sequences += 1
            cached_frames = pq.ParquetFile(output).metadata.num_rows
            total_frames += cached_frames
            manifest_rows.append(
                {
                    "participant": participant,
                    "sequence": sequence,
                    "cache_path": output.relative_to(self.cache_root).as_posix(),
                    "expected_frames": len(frames),
                    "cached_frames": cached_frames,
                    "first_frame": frames[0],
                    "last_frame": frames[-1],
                    "file_sha256": _sha256(output),
                    "status": "complete" if cached_frames == len(frames) else "incomplete",
                }
            )
        shard_suffix = (
            "" if shard_count == 1 else f".shard-{shard_index:03d}-of-{shard_count:03d}"
        )
        manifest_path = self.cache_root / f"feature_manifest{shard_suffix}.parquet"
        temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        pq.write_table(
            pa.Table.from_pylist(manifest_rows, schema=MANIFEST_SCHEMA),
            temporary,
            compression="zstd",
        )
        temporary.replace(manifest_path)
        report = {
            "cache_version": FEATURE_CACHE_VERSION,
            "encoder_fingerprint": self.encoder.metadata.fingerprint,
            "sequences_in_manifest": len(manifest_rows),
            "encoded_sequences": encoded_sequences,
            "skipped_sequences": skipped_sequences,
            "cached_frames": total_frames,
            "shard_count": shard_count,
            "shard_index": shard_index,
            "complete_dataset": sequence_limit is None
            and shard_count == 1
            and len(manifest_rows) == len(all_frame_tables),
        }
        _write_json_atomic(self.cache_root / f"build_report{shard_suffix}.json", report)
        return report


class FeatureCache:
    """Read cached features without decoding RGB and enforce sample cutoffs."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root).resolve()
        self.metadata = json.loads(
            (self.cache_root / "cache_metadata.json").read_text(encoding="utf-8")
        )
        if self.metadata["cache_version"] != FEATURE_CACHE_VERSION:
            raise ValueError("unsupported feature cache version")
        self.feature_dim = int(self.metadata["encoder"]["feature_dim"])
        self.feature_dtype = self.metadata["feature_dtype"]
        self.numpy_dtype = SUPPORTED_DTYPES[self.feature_dtype]
        self._sequences: OrderedDict[
            tuple[str, str], dict[int, np.ndarray]
        ] = OrderedDict()

    def _sequence(self, participant: str, sequence: str) -> dict[int, np.ndarray]:
        key = (participant, sequence)
        try:
            cached = self._sequences.pop(key)
        except KeyError:
            cached = None
        if cached is not None:
            self._sequences[key] = cached
            return cached
        path = self.cache_root / "features" / participant / f"{sequence}.parquet"
        table = pq.read_table(path, columns=["frame", "feature_bytes"])
        output: dict[int, np.ndarray] = {}
        for row in table.to_pylist():
            frame = int(row["frame"])
            if frame in output:
                raise RuntimeError(f"duplicate cached frame {participant}/{sequence}/{frame}")
            feature = np.frombuffer(row["feature_bytes"], dtype=self.numpy_dtype)
            if feature.size != self.feature_dim:
                raise RuntimeError(f"malformed cached feature {participant}/{sequence}/{frame}")
            if not np.isfinite(feature).all():
                raise RuntimeError(f"non-finite cached feature {participant}/{sequence}/{frame}")
            output[frame] = feature.astype(np.float32, copy=True)
        self._sequences[key] = output
        if len(self._sequences) > 64:
            self._sequences.popitem(last=False)
        return output

    def load_history(self, sample: Mapping[str, Any]) -> CachedFeatureHistory:
        row = dict(sample)
        start, end, cutoff, decision = resolve_rgb_history_bounds(row)
        frames = tuple(range(start, end + 1))
        sequence = self._sequence(row["participant"], row["sequence"])
        try:
            features = np.stack([sequence[frame] for frame in frames])
        except KeyError as error:
            raise KeyError(
                f"cache is missing authorized frame {row['participant']}/"
                f"{row['sequence']}/{error.args[0]}"
            ) from error
        if frames[-1] > cutoff:
            raise RuntimeError("feature lookup crossed the authorized cutoff")
        return CachedFeatureHistory(
            participant=row["participant"],
            sequence=row["sequence"],
            frames=frames,
            features=features,
            observation_cutoff_frame=cutoff,
            decision_frame=decision,
        )

    def load_sequence(
        self, participant: str, sequence: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return an ordered sequence block for offline training input assembly."""
        values = self._sequence(participant, sequence)
        frames = np.asarray(sorted(values), dtype=np.int64)
        features = np.stack([values[int(frame)] for frame in frames]).astype(
            np.float32, copy=False
        )
        return frames, features

    def clear_memory_cache(self) -> None:
        """Release sequence dictionaries retained by the bounded reader cache."""
        self._sequences.clear()


def validate_feature_cache(
    cache_root: str | Path,
    preprocessed_root: str | Path,
    samples_root: str | Path | None = None,
) -> dict[str, Any]:
    """Fully compare cached keys and source references with Stage 0 frame tables."""
    cache_root = Path(cache_root).resolve()
    preprocessed_root = Path(preprocessed_root).resolve()
    cache = FeatureCache(cache_root)
    failures: list[dict[str, Any]] = []
    checked_features = 0
    valid_features = 0
    feature_sum = np.zeros(cache.feature_dim, dtype=np.float64)
    feature_square_sum = np.zeros(cache.feature_dim, dtype=np.float64)
    vector_norm_sum = 0.0
    vector_norm_square_sum = 0.0
    vector_norm_min = float("inf")
    vector_norm_max = float("-inf")
    unique_feature_hashes: set[bytes] = set()
    authorization_checks: list[dict[str, Any]] = []
    manifest_history_audits: list[dict[str, Any]] = []
    available_frame_sets: dict[tuple[str, str], set[int]] = {}
    frame_tables = sorted(preprocessed_root.glob("frames/p_*/*.parquet"))
    manifest_path = cache_root / "feature_manifest.parquet"
    encoder_validation_path = cache_root / "encoder_validation.json"
    if not manifest_path.is_file():
        failures.append({"code": "missing_feature_manifest"})
        manifest_by_sequence: dict[tuple[str, str], dict[str, Any]] = {}
    else:
        manifest_rows = pq.read_table(manifest_path).to_pylist()
        manifest_by_sequence = {
            (row["participant"], row["sequence"]): row for row in manifest_rows
        }
        if len(manifest_by_sequence) != len(manifest_rows):
            failures.append({"code": "duplicate_manifest_sequence"})
    for frame_table in frame_tables:
        participant = frame_table.parent.name
        sequence = frame_table.stem
        source_rows = {
            int(row["frame"]): row
            for row in pq.read_table(frame_table).to_pylist()
            if row["joint_valid"]
        }
        available_frame_sets[(participant, sequence)] = set(source_rows)
        feature_path = cache_root / "features" / participant / f"{sequence}.parquet"
        if not feature_path.is_file():
            failures.append(
                {"code": "missing_sequence_cache", "participant": participant, "sequence": sequence}
            )
            continue
        manifest_row = manifest_by_sequence.get((participant, sequence))
        if manifest_row is None:
            failures.append(
                {
                    "code": "missing_manifest_row",
                    "participant": participant,
                    "sequence": sequence,
                }
            )
        elif manifest_row["file_sha256"] != _sha256(feature_path):
            failures.append(
                {
                    "code": "cache_file_checksum_mismatch",
                    "participant": participant,
                    "sequence": sequence,
                }
            )
        cached_rows = pq.read_table(feature_path).to_pylist()
        cached_frames = [int(row["frame"]) for row in cached_rows]
        if cached_frames != sorted(source_rows):
            failures.append(
                {"code": "frame_key_mismatch", "participant": participant, "sequence": sequence}
            )
            continue
        for row in cached_rows:
            frame = int(row["frame"])
            source = source_rows[frame]
            expected_reference = (
                f"{source['rgb_path']}#row_group={source['rgb_row_group']}"
                f"&row={source['rgb_row_in_group']}"
            )
            if row["source_frame_reference"] != expected_reference:
                failures.append(
                    {
                        "code": "source_reference_mismatch",
                        "participant": participant,
                        "sequence": sequence,
                        "frame": frame,
                    }
                )
            if (
                row["source_rgb_path"] != source["rgb_path"]
                or row["source_rgb_row_group"] != source["rgb_row_group"]
                or row["source_rgb_row_in_group"] != source["rgb_row_in_group"]
            ):
                failures.append(
                    {
                        "code": "source_location_mismatch",
                        "participant": participant,
                        "sequence": sequence,
                        "frame": frame,
                    }
                )
            encoder = cache.metadata["encoder"]
            if (
                row["feature_dim"] != cache.feature_dim
                or row["feature_dtype"] != cache.feature_dtype
                or row["encoder_name"] != encoder["encoder_name"]
                or row["encoder_version"] != encoder["encoder_version"]
                or row["preprocessing_version"] != encoder["preprocessing_version"]
            ):
                failures.append(
                    {
                        "code": "feature_metadata_mismatch",
                        "participant": participant,
                        "sequence": sequence,
                        "frame": frame,
                    }
                )
            feature = np.frombuffer(row["feature_bytes"], dtype=cache.numpy_dtype)
            if feature.size != cache.feature_dim or not np.isfinite(feature).all():
                failures.append(
                    {
                        "code": "invalid_feature_payload",
                        "participant": participant,
                        "sequence": sequence,
                        "frame": frame,
                    }
                )
            else:
                values = feature.astype(np.float64)
                norm = float(np.linalg.norm(values))
                feature_sum += values
                feature_square_sum += values * values
                vector_norm_sum += norm
                vector_norm_square_sum += norm * norm
                vector_norm_min = min(vector_norm_min, norm)
                vector_norm_max = max(vector_norm_max, norm)
                unique_feature_hashes.add(
                    hashlib.sha256(row["feature_bytes"]).digest()
                )
                valid_features += 1
            checked_features += 1
    if len(manifest_by_sequence) != len(frame_tables):
        failures.append(
            {
                "code": "manifest_sequence_count_mismatch",
                "manifest_sequences": len(manifest_by_sequence),
                "source_sequences": len(frame_tables),
            }
        )
    if encoder_validation_path.is_file():
        encoder_validation = json.loads(
            encoder_validation_path.read_text(encoding="utf-8")
        )
        validation_runtime = encoder_validation.get("runtime", {})
        cache_runtime = cache.metadata.get("software", {})
        if any(cache_runtime.get(key) != value for key, value in validation_runtime.items()):
            failures.append({"code": "encoder_validation_runtime_mismatch"})
        verification_path = (
            cache_root
            / "features"
            / encoder_validation["participant"]
            / f"{encoder_validation['sequence']}.parquet"
        )
        verification_hash_key = (
            "feature_fp16_sha256" if cache.feature_dtype == "float16" else "feature_sha256"
        )
        if verification_path.is_file() and encoder_validation.get(verification_hash_key):
            verification_rows = {
                int(row["frame"]): row["feature_bytes"]
                for row in pq.read_table(
                    verification_path, columns=["frame", "feature_bytes"]
                ).to_pylist()
            }
            try:
                payload = b"".join(
                    verification_rows[int(frame)]
                    for frame in encoder_validation["frames"]
                )
            except KeyError:
                failures.append({"code": "encoder_validation_frame_missing"})
            else:
                if hashlib.sha256(payload).hexdigest() != encoder_validation[
                    verification_hash_key
                ]:
                    failures.append({"code": "encoder_validation_feature_mismatch"})
        else:
            failures.append({"code": "encoder_validation_cache_missing"})
    else:
        failures.append({"code": "missing_encoder_validation"})
    if samples_root is not None:
        samples_root = Path(samples_root).resolve()
        manifest_specs = (
            (
                "forecast",
                samples_root / "forecast_manifest.parquet",
                "cutoff_frame",
                None,
            ),
            (
                "revision",
                samples_root / "revision_observations.parquet",
                "observation_cutoff_frame",
                "condition",
            ),
        )
        for audit_name, manifest_path, cutoff_field, condition_field in manifest_specs:
            columns = [
                "participant",
                "sequence",
                "history_start_frame",
                "history_end_frame",
                cutoff_field,
                "target_start_frame",
            ]
            if audit_name == "revision":
                columns.append("decision_frame")
            if condition_field is not None:
                columns.append(condition_field)
            manifest_rows = 0
            unique_histories: set[tuple[Any, ...]] = set()
            invalid_histories = 0
            error_examples: list[dict[str, Any]] = []
            for batch in pq.ParquetFile(manifest_path).iter_batches(
                batch_size=65536, columns=columns
            ):
                for row in batch.to_pylist():
                    manifest_rows += 1
                    cutoff = int(row[cutoff_field])
                    decision = int(row.get("decision_frame", cutoff))
                    condition = row.get(condition_field) if condition_field else None
                    key = (
                        row["participant"],
                        row["sequence"],
                        int(row["history_start_frame"]),
                        int(row["history_end_frame"]),
                        cutoff,
                        decision,
                        int(row["target_start_frame"]),
                        condition,
                    )
                    if key in unique_histories:
                        continue
                    unique_histories.add(key)
                    start, end, _, _, target_start, _ = key[2:]
                    available = available_frame_sets.get((key[0], key[1]), set())
                    valid = (
                        end - start + 1 == 16
                        and end == cutoff
                        and decision >= cutoff
                        and cutoff < target_start
                        and all(frame in available for frame in range(start, end + 1))
                    )
                    if condition == "no_new":
                        valid = valid and decision > cutoff
                    if not valid:
                        invalid_histories += 1
                        if len(error_examples) < 10:
                            error_examples.append(
                                {
                                    "participant": key[0],
                                    "sequence": key[1],
                                    "history_start_frame": start,
                                    "history_end_frame": end,
                                    "cutoff_frame": cutoff,
                                    "decision_frame": decision,
                                    "target_start_frame": target_start,
                                    "condition": condition,
                                }
                            )
            manifest_history_audits.append(
                {
                    "manifest": audit_name,
                    "manifest_rows": manifest_rows,
                    "unique_authorized_histories": len(unique_histories),
                    "invalid_histories": invalid_histories,
                    "error_examples": error_examples,
                }
            )
            if invalid_histories:
                failures.append(
                    {
                        "code": "manifest_history_cache_coverage_failure",
                        "manifest": audit_name,
                        "invalid_histories": invalid_histories,
                    }
                )
        sample_specs = (
            ("forecast", samples_root / "forecast_manifest.parquet", None),
            (
                "revision_no_new",
                samples_root / "revision_observations.parquet",
                [("condition", "=", "no_new")],
            ),
        )
        for check_name, sample_path, filters in sample_specs:
            try:
                sample = pq.read_table(sample_path, filters=filters).slice(0, 1).to_pylist()[0]
                history = cache.load_history(sample)
                expected_cutoff = int(
                    sample.get("observation_cutoff_frame", sample.get("cutoff_frame"))
                )
                passed = (
                    history.frames[-1] == expected_cutoff
                    and history.frames[-1] < int(sample["target_start_frame"])
                    and history.features.shape
                    == (len(history.frames), cache.feature_dim)
                )
                if check_name == "revision_no_new":
                    passed = passed and history.decision_frame > expected_cutoff
                authorization_checks.append(
                    {
                        "check": check_name,
                        "participant": history.participant,
                        "sequence": history.sequence,
                        "history_start_frame": history.frames[0],
                        "history_end_frame": history.frames[-1],
                        "observation_cutoff_frame": history.observation_cutoff_frame,
                        "decision_frame": history.decision_frame,
                        "target_start_frame": int(sample["target_start_frame"]),
                        "passed": passed,
                    }
                )
                if not passed:
                    failures.append(
                        {"code": "authorized_feature_history_mismatch", "check": check_name}
                    )
            except (IndexError, KeyError, OSError, RuntimeError, ValueError) as error:
                failures.append(
                    {
                        "code": "authorized_feature_history_error",
                        "check": check_name,
                        "error": str(error),
                    }
                )
    if valid_features:
        dimension_mean = feature_sum / valid_features
        dimension_variance = np.maximum(
            feature_square_sum / valid_features - dimension_mean * dimension_mean,
            0.0,
        )
        dimension_std = np.sqrt(dimension_variance)
        norm_mean = vector_norm_sum / valid_features
        norm_std = float(
            np.sqrt(
                max(vector_norm_square_sum / valid_features - norm_mean * norm_mean, 0.0)
            )
        )
        feature_statistics: dict[str, Any] = {
            "valid_features": valid_features,
            "feature_dim": cache.feature_dim,
            "unique_feature_vectors": len(unique_feature_hashes),
            "unique_feature_ratio": len(unique_feature_hashes) / valid_features,
            "vector_l2_norm": {
                "min": vector_norm_min,
                "mean": norm_mean,
                "std": norm_std,
                "max": vector_norm_max,
            },
            "dimension_std": {
                "min": float(dimension_std.min()),
                "median": float(np.median(dimension_std)),
                "max": float(dimension_std.max()),
                "zero_dimensions": int(np.count_nonzero(dimension_std == 0.0)),
            },
        }
    else:
        feature_statistics = {
            "valid_features": 0,
            "feature_dim": cache.feature_dim,
        }
    report = {
        "cache_version": FEATURE_CACHE_VERSION,
        "source_sequences": len(frame_tables),
        "checked_features": checked_features,
        "feature_statistics": feature_statistics,
        "authorization_checks": authorization_checks,
        "manifest_history_audits": manifest_history_audits,
        "failure_count": len(failures),
        "failures": failures,
    }
    _write_json_atomic(cache_root / "validation_report.json", report)
    return report
