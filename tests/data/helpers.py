from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def jpeg_bytes(size=(8, 6), color=(10, 20, 30)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def write_rgb(path: Path, frames: list[int], payloads: list[bytes | None], row_group_size=2):
    table = pa.table(
        {
            "frame": pa.array(frames, type=pa.int32()),
            "image": pa.array(
                [{"bytes": payload, "path": None} for payload in payloads],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=row_group_size)


def write_pressure(
    path: Path,
    frames: list[int],
    forces: list[list[float] | None],
    row_group_size=2,
):
    table = pa.table(
        {
            "frame": pa.array(frames, type=pa.int64()),
            "force": pa.array(forces, type=pa.list_(pa.float32())),
            "pressure_map": pa.array([None] * len(frames), type=pa.list_(pa.float32())),
            "pressure_map_range": pa.array([None] * len(frames), type=pa.list_(pa.float32())),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=row_group_size)

