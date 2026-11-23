"""Reader for an E1 frozen prediction release without RGB or checkpoints."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenPredictionIndex:
    """Resolve and verify prediction artifacts listed by an E1 release."""

    project_root: Path
    table: pa.Table

    @classmethod
    def load(
        cls, project_root: str | Path, index_path: str | Path
    ) -> FrozenPredictionIndex:
        root = Path(project_root).resolve()
        path = Path(index_path)
        if not path.is_absolute():
            path = root / path
        table = pq.read_table(path)
        required = {
            "model_name",
            "fold_id",
            "participant",
            "seed",
            "variant",
            "distribution",
            "path",
            "sha256",
            "rows",
            "recommended_for_reuse",
        }
        missing = required - set(table.column_names)
        if missing:
            raise ValueError(f"prediction index is missing columns: {sorted(missing)}")
        return cls(root, table)

    def select(
        self,
        model_name: str,
        *,
        fold_id: str | None = None,
        seed: int | None = None,
        variant: str = "raw",
    ) -> list[dict[str, object]]:
        rows = [
            row
            for row in self.table.to_pylist()
            if row["model_name"] == model_name
            and row["variant"] == variant
            and (fold_id is None or row["fold_id"] == fold_id)
            and (seed is None or int(row["seed"]) == seed)
        ]
        return sorted(rows, key=lambda row: (row["fold_id"], int(row["seed"])))

    def read(
        self,
        model_name: str,
        *,
        fold_id: str,
        seed: int,
        variant: str = "raw",
        verify_hash: bool = True,
    ) -> pa.Table:
        rows = self.select(
            model_name, fold_id=fold_id, seed=seed, variant=variant
        )
        if len(rows) != 1:
            raise KeyError(
                f"expected one prediction artifact, found {len(rows)} for "
                f"{model_name}/{fold_id}/seed_{seed}/{variant}"
            )
        row = rows[0]
        path = self.project_root / str(row["path"])
        if verify_hash and sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"prediction hash mismatch: {path}")
        table = pq.read_table(path)
        if table.num_rows != int(row["rows"]):
            raise RuntimeError(f"prediction row count mismatch: {path}")
        return table
