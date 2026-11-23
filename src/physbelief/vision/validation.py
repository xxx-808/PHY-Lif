"""Runtime validation for fixed frame encoders."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from physbelief.data.dataset import Stage0Dataset

from .base import FrameFeatureEncoder


def validate_encoder_reproducibility(
    dataset: Stage0Dataset,
    encoder: FrameFeatureEncoder,
    output_path: str | Path,
    *,
    sample_frames: int = 8,
) -> dict[str, Any]:
    """Encode a fixed real frame batch twice and record bitwise reproducibility."""
    if sample_frames <= 0:
        raise ValueError("sample_frames must be positive")
    frame_tables = sorted(dataset.preprocessed_root.glob("frames/p_*/*.parquet"))
    if not frame_tables:
        raise FileNotFoundError("no Stage 0 frame tables were found")
    frame_table = frame_tables[0]
    participant = frame_table.parent.name
    sequence = frame_table.stem
    source_rows = sorted(
        (
            row
            for row in pq.read_table(frame_table).to_pylist()
            if row["joint_valid"]
        ),
        key=lambda row: int(row["frame"]),
    )[:sample_frames]
    frames = [int(row["frame"]) for row in source_rows]
    batches = list(
        dataset.iter_rgb_frame_batches(
            participant, sequence, frames, batch_size=sample_frames
        )
    )
    records = [record for batch_records, _ in batches for record in batch_records]
    images = [image for _, batch_images in batches for image in batch_images]
    first = np.asarray(encoder.encode(images), dtype=np.float32)
    second = np.asarray(encoder.encode(images), dtype=np.float32)
    expected_shape = (len(frames), encoder.metadata.feature_dim)
    exact_repeat = np.array_equal(first, second)
    finite = bool(np.isfinite(first).all() and np.isfinite(second).all())
    shape_valid = first.shape == expected_shape and second.shape == expected_shape
    maximum_absolute_difference = (
        float(np.max(np.abs(first - second))) if first.size and second.size else 0.0
    )
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "participant": participant,
        "sequence": sequence,
        "frames": frames,
        "source_frame_references": [
            f"{record['rgb_path']}#row_group={record['rgb_row_group']}"
            f"&row={record['rgb_row_in_group']}"
            for record in records
        ],
        "encoder_fingerprint": encoder.metadata.fingerprint,
        "runtime": dict(encoder.runtime_metadata),
        "expected_shape": list(expected_shape),
        "actual_shape": list(first.shape),
        "finite": finite,
        "exact_repeat": exact_repeat,
        "maximum_absolute_difference": maximum_absolute_difference,
        "feature_sha256": hashlib.sha256(first.tobytes(order="C")).hexdigest(),
        "feature_fp16_sha256": hashlib.sha256(
            first.astype("<f2").tobytes(order="C")
        ).hexdigest(),
        "failure_count": int(not (shape_valid and finite and exact_repeat)),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    return report
