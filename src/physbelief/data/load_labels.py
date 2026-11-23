"""Published aggregate normal-load construction from raw Sensel counts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


COUNTS_PER_NEWTON = 1736.0
FORCE_SHAPE = (105, 185)
FORCE_CELLS = FORCE_SHAPE[0] * FORCE_SHAPE[1]
CONVERSION_VERSION = "egopressure_counts_sum_div_1736_v1"


LABEL_SCHEMA = pa.schema(
    [
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("frame", pa.int64()),
        ("force_N", pa.float64()),
        ("force_valid", pa.bool_()),
        ("conversion_version", pa.string()),
    ]
)


@dataclass
class ForceScan:
    rows: list[dict[str, Any]]
    valid_by_frame: dict[int, bool]
    errors: list[dict[str, Any]]
    nonfinite_frames: int
    malformed_frames: int
    optional_map_null_rows: int | None


def published_load_newtons(
    raw_counts: np.ndarray,
    *,
    counts_per_newton: float = COUNTS_PER_NEWTON,
    expected_cells: int = FORCE_CELLS,
) -> float:
    """Return official aggregate normal load: `sum(raw Sensel counts) / 1736`."""
    values = np.asarray(raw_counts)
    if values.size != expected_cells:
        raise ValueError(f"expected {expected_cells} raw force cells, got {values.size}")
    if not np.isfinite(values).all():
        raise ValueError("raw force grid contains non-finite values")
    if counts_per_newton <= 0:
        raise ValueError("counts_per_newton must be positive")
    return float(np.sum(values, dtype=np.float64) / counts_per_newton)


def _optional_map_null_count(parquet_file: pq.ParquetFile) -> int | None:
    total = 0
    found = False
    for row_group in range(parquet_file.metadata.num_row_groups):
        metadata = parquet_file.metadata.row_group(row_group)
        for column_index in range(metadata.num_columns):
            column = metadata.column(column_index)
            if column.path_in_schema == "pressure_map.list.element":
                stats = column.statistics
                if stats is None or stats.null_count is None:
                    return None
                total += int(stats.null_count)
                found = True
                break
    return total if found else None


def scan_force_labels(
    path: str | Path,
    participant: str,
    sequence: str,
    *,
    expected_cells: int = FORCE_CELLS,
    counts_per_newton: float = COUNTS_PER_NEWTON,
    conversion_version: str = CONVERSION_VERSION,
) -> ForceScan:
    """Validate every raw grid and generate one auditable load label per frame."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    valid_by_frame: dict[int, bool] = {}
    errors: list[dict[str, Any]] = []
    nonfinite_frames = 0
    malformed_frames = 0
    if not path.is_file():
        return ForceScan(
            rows, valid_by_frame,
            [{"code": "missing_pressure_shard", "path": str(path)}],
            0, 0, None,
        )

    parquet_file = pq.ParquetFile(path)
    required = {"frame", "force"}
    if not required.issubset(parquet_file.schema_arrow.names):
        return ForceScan(
            rows,
            valid_by_frame,
            [{"code": "missing_pressure_columns", "path": str(path)}],
            0,
            0,
            _optional_map_null_count(parquet_file),
        )

    for row_group in range(parquet_file.metadata.num_row_groups):
        table = parquet_file.read_row_group(row_group, columns=["frame", "force"])
        frames = table["frame"].to_pylist()
        force = table["force"].combine_chunks()
        valid_mask = np.asarray(force.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        offsets = np.asarray(force.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        lengths = np.diff(offsets)
        values = np.asarray(force.values.to_numpy(zero_copy_only=False))

        fast_path = (
            len(frames) > 0
            and valid_mask.all()
            and np.all(lengths == expected_cells)
            and values.size == len(frames) * expected_cells
        )
        if fast_path:
            grids = values.reshape(len(frames), expected_cells)
            finite_rows = np.isfinite(grids).all(axis=1)
            sums = np.sum(grids, axis=1, dtype=np.float64)
        else:
            finite_rows = np.zeros(len(frames), dtype=bool)
            sums = np.full(len(frames), np.nan, dtype=np.float64)
            for index in range(len(frames)):
                if valid_mask[index] and lengths[index] == expected_cells:
                    grid = values[offsets[index] : offsets[index + 1]]
                    finite_rows[index] = np.isfinite(grid).all()
                    if finite_rows[index]:
                        sums[index] = np.sum(grid, dtype=np.float64)

        for index, frame_value in enumerate(frames):
            frame = int(frame_value)
            shape_valid = bool(valid_mask[index] and lengths[index] == expected_cells)
            finite_valid = bool(shape_valid and finite_rows[index])
            if not shape_valid:
                malformed_frames += 1
                errors.append(
                    {
                        "code": "invalid_force_shape_or_null",
                        "path": str(path),
                        "frame": frame,
                        "length": int(lengths[index]),
                    }
                )
            elif not finite_valid:
                nonfinite_frames += 1
                errors.append(
                    {"code": "nonfinite_force_values", "path": str(path), "frame": frame}
                )
            force_newtons = (
                float(sums[index] / counts_per_newton) if finite_valid else None
            )
            rows.append(
                {
                    "participant": participant,
                    "sequence": sequence,
                    "frame": frame,
                    "force_N": force_newtons,
                    "force_valid": finite_valid,
                    "conversion_version": conversion_version,
                }
            )
            valid_by_frame[frame] = finite_valid

    return ForceScan(
        rows=rows,
        valid_by_frame=valid_by_frame,
        errors=errors,
        nonfinite_frames=nonfinite_frames,
        malformed_frames=malformed_frames,
        optional_map_null_rows=_optional_map_null_count(parquet_file),
    )

