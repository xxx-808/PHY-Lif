"""Frame discovery and exact Parquet row-group location indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .common import stable_id


FRAME_SCHEMA = pa.schema(
    [
        ("participant", pa.string()),
        ("sequence", pa.string()),
        ("frame", pa.int64()),
        ("rgb_path", pa.string()),
        ("pressure_path", pa.string()),
        ("rgb_row_group", pa.int32()),
        ("rgb_row_in_group", pa.int32()),
        ("pressure_row_group", pa.int32()),
        ("pressure_row_in_group", pa.int32()),
        ("rgb_valid", pa.bool_()),
        ("pressure_valid", pa.bool_()),
        ("joint_valid", pa.bool_()),
        ("joint_segment_id", pa.string()),
    ]
)


@dataclass(frozen=True)
class SequenceSource:
    participant: str
    sequence: str
    rgb_path: Path
    pressure_path: Path
    config_path: Path


@dataclass
class ShardScan:
    path: Path
    frame_type: str
    ordered_frames: list[int]
    locations: dict[int, tuple[int, int]]
    payload_valid: dict[int, bool]
    row_groups: int
    errors: list[dict[str, Any]]


def discover_sequences(raw_root: str | Path) -> list[SequenceSource]:
    raw_root = Path(raw_root)
    sources: list[SequenceSource] = []
    for participant_dir in sorted((raw_root / "data").glob("p_*")):
        if not participant_dir.is_dir():
            continue
        participant = participant_dir.name
        for sequence_dir in sorted(path for path in participant_dir.iterdir() if path.is_dir()):
            sequence = sequence_dir.name
            sources.append(
                SequenceSource(
                    participant=participant,
                    sequence=sequence,
                    rgb_path=sequence_dir / "cam-d.color.parquet",
                    pressure_path=sequence_dir / "pressure.parquet",
                    config_path=raw_root / "configs" / participant / f"{sequence}.json",
                )
            )
    return sources


def _error(code: str, path: Path, **details: Any) -> dict[str, Any]:
    return {"code": code, "path": str(path), **details}


def _rgb_validity_for_row_group(
    parquet_file: pq.ParquetFile, row_group: int, row_count: int
) -> list[bool]:
    metadata = parquet_file.metadata.row_group(row_group)
    bytes_column = None
    for column_index in range(metadata.num_columns):
        column = metadata.column(column_index)
        if column.path_in_schema == "image.bytes":
            bytes_column = column
            break
    if (
        bytes_column is not None
        and bytes_column.statistics is not None
        and bytes_column.statistics.null_count == 0
    ):
        # Empty-byte payloads are checked by deterministic JPEG sampling later.
        return [True] * row_count

    table = parquet_file.read_row_group(row_group, columns=["image"])
    image = table.column("image").combine_chunks()
    if not pa.types.is_struct(image.type) or image.type.get_field_index("bytes") < 0:
        return [False] * row_count
    byte_values = image.field("bytes")
    output: list[bool] = []
    for value in byte_values:
        payload = value.as_py()
        output.append(payload is not None and len(payload) > 0)
    return output


def scan_shard_frames(path: str | Path, *, validate_rgb_field: bool = False) -> ShardScan:
    """Read every frame id and build exact `(row_group, row_in_group)` locations."""
    path = Path(path)
    errors: list[dict[str, Any]] = []
    if not path.is_file():
        return ShardScan(path, "missing", [], {}, {}, 0, [_error("missing_shard", path)])

    parquet_file = pq.ParquetFile(path)
    schema = parquet_file.schema_arrow
    if "frame" not in schema.names:
        return ShardScan(
            path, "missing", [], {}, {}, parquet_file.metadata.num_row_groups,
            [_error("missing_frame_column", path)],
        )

    frame_type = str(schema.field("frame").type)
    ordered_frames: list[int] = []
    locations: dict[int, tuple[int, int]] = {}
    payload_valid: dict[int, bool] = {}

    for row_group in range(parquet_file.metadata.num_row_groups):
        table = parquet_file.read_row_group(row_group, columns=["frame"])
        values = table.column("frame").to_pylist()
        rgb_validity = (
            _rgb_validity_for_row_group(parquet_file, row_group, len(values))
            if validate_rgb_field
            else [True] * len(values)
        )
        for row_in_group, (value, valid) in enumerate(zip(values, rgb_validity)):
            if value is None:
                errors.append(
                    _error("null_frame", path, row_group=row_group, row_in_group=row_in_group)
                )
                continue
            frame = int(value)
            ordered_frames.append(frame)
            if frame in locations:
                errors.append(
                    _error(
                        "duplicate_frame",
                        path,
                        frame=frame,
                        first_location=locations[frame],
                        duplicate_location=(row_group, row_in_group),
                    )
                )
            else:
                locations[frame] = (row_group, row_in_group)
                payload_valid[frame] = bool(valid)

    if ordered_frames != sorted(ordered_frames):
        errors.append(_error("out_of_order_frames", path))
    for previous, current in zip(ordered_frames, ordered_frames[1:]):
        if current != previous + 1:
            errors.append(
                _error(
                    "frame_discontinuity", path, previous_frame=previous, current_frame=current
                )
            )

    return ShardScan(
        path=path,
        frame_type=frame_type,
        ordered_frames=ordered_frames,
        locations=locations,
        payload_valid=payload_valid,
        row_groups=parquet_file.metadata.num_row_groups,
        errors=errors,
    )


def build_frame_rows(
    source: SequenceSource,
    raw_root: str | Path,
    rgb: ShardScan,
    pressure: ShardScan,
    pressure_validity: dict[int, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join RGB and pressure on actual frame ids and assign valid contiguous segments."""
    raw_root = Path(raw_root)
    errors = [*rgb.errors, *pressure.errors]
    rgb_frames = set(rgb.locations)
    pressure_frames = set(pressure.locations)
    if rgb_frames != pressure_frames:
        errors.append(
            {
                "code": "rgb_pressure_frame_set_mismatch",
                "participant": source.participant,
                "sequence": source.sequence,
                "rgb_only": sorted(rgb_frames - pressure_frames),
                "pressure_only": sorted(pressure_frames - rgb_frames),
            }
        )

    rows: list[dict[str, Any]] = []
    segment_number = -1
    previous_valid_frame: int | None = None
    for frame in sorted(rgb_frames | pressure_frames):
        rgb_location = rgb.locations.get(frame)
        pressure_location = pressure.locations.get(frame)
        rgb_valid = bool(rgb_location and rgb.payload_valid.get(frame, False))
        pressure_valid = bool(pressure_location and pressure_validity.get(frame, False))
        joint_valid = rgb_valid and pressure_valid
        if joint_valid and (previous_valid_frame is None or frame != previous_valid_frame + 1):
            segment_number += 1
        segment_id = (
            f"{source.sequence}:segment-{segment_number:03d}" if joint_valid else None
        )
        if joint_valid:
            previous_valid_frame = frame
        else:
            previous_valid_frame = None
        rows.append(
            {
                "participant": source.participant,
                "sequence": source.sequence,
                "frame": frame,
                "rgb_path": source.rgb_path.relative_to(raw_root).as_posix(),
                "pressure_path": source.pressure_path.relative_to(raw_root).as_posix(),
                "rgb_row_group": rgb_location[0] if rgb_location else None,
                "rgb_row_in_group": rgb_location[1] if rgb_location else None,
                "pressure_row_group": pressure_location[0] if pressure_location else None,
                "pressure_row_in_group": pressure_location[1] if pressure_location else None,
                "rgb_valid": rgb_valid,
                "pressure_valid": pressure_valid,
                "joint_valid": joint_valid,
                "joint_segment_id": segment_id,
            }
        )
    return rows, errors


def verify_recorded_locations(
    rows: list[dict[str, Any]], rgb_path: Path, pressure_path: Path
) -> list[dict[str, Any]]:
    """Resolve every recorded row-group location and compare its frame identifier."""
    errors: list[dict[str, Any]] = []
    for modality, path, rg_key, row_key in (
        ("rgb", rgb_path, "rgb_row_group", "rgb_row_in_group"),
        ("pressure", pressure_path, "pressure_row_group", "pressure_row_in_group"),
    ):
        parquet_file = pq.ParquetFile(path)
        by_group: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            row_group = row[rg_key]
            if row_group is not None:
                by_group.setdefault(row_group, []).append(row)
        for row_group, expected_rows in by_group.items():
            values = parquet_file.read_row_group(row_group, columns=["frame"])["frame"].to_pylist()
            for expected in expected_rows:
                row_in_group = expected[row_key]
                actual = int(values[row_in_group])
                if actual != expected["frame"]:
                    errors.append(
                        {
                            "code": "row_location_frame_mismatch",
                            "modality": modality,
                            "path": str(path),
                            "row_group": row_group,
                            "row_in_group": row_in_group,
                            "expected_frame": expected["frame"],
                            "actual_frame": actual,
                        }
                    )
    return errors

