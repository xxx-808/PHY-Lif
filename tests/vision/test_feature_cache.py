from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.data.dataset import Stage0Dataset
from physbelief.data.indexing import FRAME_SCHEMA
from physbelief.vision import EncoderMetadata, FeatureCache, FeatureCacheBuilder
from physbelief.vision.base import FrameFeatureEncoder
from physbelief.vision.cache import validate_feature_cache
from physbelief.vision.dinov2 import preprocess_dinov2_image
from physbelief.vision.prefix_cache import PREFIX_CACHE_VERSION, DinoPrefixStore
from physbelief.vision.validation import validate_encoder_reproducibility
from tests.data.helpers import jpeg_bytes, write_rgb


class DeterministicEncoder(FrameFeatureEncoder):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def metadata(self) -> EncoderMetadata:
        return EncoderMetadata(
            encoder_name="test_rgb_mean",
            encoder_version="test-v1",
            feature_strategy="channel_mean",
            feature_dim=3,
            source_repository="local-test",
            source_revision="test-revision",
            weights_source="none-test-fixture",
            weights_sha256="0" * 64,
            preprocessing_version="identity-rgb-v1",
            preprocessing={"color_space": "RGB"},
        )

    def encode(self, rgb_images):
        self.calls += 1
        return np.stack(
            [np.asarray(image, dtype=np.float32).mean(axis=(0, 1)) for image in rgb_images]
        )


def prepare_stage0_fixture(root: Path) -> tuple[Stage0Dataset, Path]:
    project = root / "project"
    raw = root / "raw"
    participant = "p_001"
    sequence = "sequence"
    relative_rgb = f"data/{participant}/{sequence}/cam-d.color.parquet"
    frames = [1, 2, 3, 4]
    payloads = [
        jpeg_bytes(color=(10 * frame, 20 * frame, 30 * frame)) for frame in frames
    ]
    write_rgb(raw / relative_rgb, frames, payloads, row_group_size=2)
    rows = []
    for index, frame in enumerate(frames):
        rows.append(
            {
                "participant": participant,
                "sequence": sequence,
                "frame": frame,
                "rgb_path": relative_rgb,
                "pressure_path": "unused/pressure.parquet",
                "rgb_row_group": index // 2,
                "rgb_row_in_group": index % 2,
                "pressure_row_group": 0,
                "pressure_row_in_group": index,
                "rgb_valid": True,
                "pressure_valid": True,
                "joint_valid": True,
                "joint_segment_id": "segment-000",
            }
        )
    frame_path = project / "01_preprocessed/frames" / participant / f"{sequence}.parquet"
    frame_path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=FRAME_SCHEMA), frame_path)
    return Stage0Dataset(project, raw), project


class FeatureCacheTests(unittest.TestCase):
    def test_prefix_store_uses_sequence_memmaps_and_bounded_lru(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.json").write_text(
                json.dumps({"cache_version": PREFIX_CACHE_VERSION}),
                encoding="utf-8",
            )
            rows = []
            for index in range(2):
                sequence = f"sequence_{index}"
                token_root = root / "tokens/p_001"
                token_root.mkdir(parents=True, exist_ok=True)
                frame_path = token_root / f"{sequence}.frames.npy"
                token_path = token_root / f"{sequence}.tokens.npy"
                np.save(frame_path, np.asarray([1, 2], dtype=np.int64))
                np.save(
                    token_path,
                    np.full((2, 3, 4), index, dtype=np.float32),
                )
                rows.append(
                    {
                        "participant": "p_001",
                        "sequence": sequence,
                        "frames_path": frame_path.relative_to(root).as_posix(),
                        "tokens_path": token_path.relative_to(root).as_posix(),
                    }
                )
            pq.write_table(pa.Table.from_pylist(rows), root / "manifest.parquet")
            store = DinoPrefixStore(root, memory_sequences=1)
            first = store.load("p_001", "sequence_0")
            self.assertIsInstance(first.frames, np.memmap)
            self.assertIsInstance(first.tokens, np.memmap)
            store.load("p_001", "sequence_1")
            self.assertEqual(len(store._memory), 1)
            self.assertNotIn(("p_001", "sequence_0"), store._memory)

    def test_pinned_dinov2_preprocessing_shape_and_finite_values(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        output = preprocess_dinov2_image(image)
        self.assertEqual(output.shape, (3, 224, 224))
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())

    def test_encoder_reproducibility_report_uses_real_stage0_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, project = prepare_stage0_fixture(Path(directory))
            encoder = DeterministicEncoder()
            report_path = project / "artifacts/encoder_validation.json"
            report = validate_encoder_reproducibility(
                dataset, encoder, report_path, sample_frames=3
            )
            self.assertEqual(report["frames"], [1, 2, 3])
            self.assertEqual(report["actual_shape"], [3, 3])
            self.assertTrue(report["finite"])
            self.assertTrue(report["exact_repeat"])
            self.assertEqual(report["failure_count"], 0)
            self.assertTrue(report_path.is_file())

    def test_build_validate_resume_and_cutoff_safe_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, project = prepare_stage0_fixture(Path(directory))
            encoder = DeterministicEncoder()
            cache_root = project / "artifacts/cache"
            validate_encoder_reproducibility(
                dataset,
                encoder,
                cache_root / "encoder_validation.json",
                sample_frames=4,
            )
            builder = FeatureCacheBuilder(
                dataset,
                encoder,
                cache_root,
                dataset_name="fixture",
                dataset_version="fixture-v1",
                feature_dtype="float16",
                batch_size=2,
                decode_workers=2,
            )
            first = builder.build()
            self.assertEqual(first["encoded_sequences"], 1)
            self.assertEqual(first["cached_frames"], 4)
            self.assertEqual(encoder.calls, 4)

            validation = validate_feature_cache(
                cache_root, project / "01_preprocessed"
            )
            self.assertEqual(validation["failure_count"], 0)
            self.assertEqual(validation["checked_features"], 4)
            self.assertEqual(validation["feature_statistics"]["valid_features"], 4)
            self.assertEqual(validation["feature_statistics"]["feature_dim"], 3)

            cache = FeatureCache(cache_root)
            sample = {
                "participant": "p_001",
                "sequence": "sequence",
                "history_start_frame": 1,
                "history_end_frame": 3,
                "cutoff_frame": 3,
                "target_start_frame": 4,
            }
            history = cache.load_history(sample)
            self.assertEqual(history.frames, (1, 2, 3))
            self.assertEqual(history.features.shape, (3, 3))
            self.assertEqual(history.observation_cutoff_frame, 3)

            tampered = {**sample, "history_end_frame": 4}
            with self.assertRaisesRegex(ValueError, "authorized observation cutoff"):
                cache.load_history(tampered)

            second = builder.build()
            self.assertEqual(second["encoded_sequences"], 0)
            self.assertEqual(second["skipped_sequences"], 1)
            self.assertEqual(encoder.calls, 4)

            empty_shard = builder.build(shard_count=2, shard_index=1)
            self.assertEqual(empty_shard["sequences_in_manifest"], 0)
            self.assertFalse(empty_shard["complete_dataset"])
            with self.assertRaises(ValueError):
                builder.build(sequence_limit=1, shard_count=2, shard_index=0)

    def test_float32_cache_validation_uses_float32_reproducibility_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, project = prepare_stage0_fixture(Path(directory))
            encoder = DeterministicEncoder()
            cache_root = project / "artifacts/cache-fp32"
            validate_encoder_reproducibility(
                dataset, encoder, cache_root / "encoder_validation.json", sample_frames=4
            )
            builder = FeatureCacheBuilder(
                dataset,
                encoder,
                cache_root,
                dataset_name="fixture",
                dataset_version="fixture-v1",
                feature_dtype="float32",
                batch_size=2,
            )
            builder.build()
            validation = validate_feature_cache(cache_root, project / "01_preprocessed")
            self.assertEqual(validation["failure_count"], 0)
            self.assertEqual(validation["checked_features"], 4)

    def test_rgb_batch_reader_rejects_duplicate_or_unordered_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = prepare_stage0_fixture(Path(directory))
            with self.assertRaises(ValueError):
                list(
                    dataset.iter_rgb_frame_batches(
                        "p_001", "sequence", [1, 1], batch_size=2
                    )
                )
            with self.assertRaises(ValueError):
                list(
                    dataset.iter_rgb_frame_batches(
                        "p_001", "sequence", [2, 1], batch_size=2
                    )
                )


if __name__ == "__main__":
    unittest.main()
