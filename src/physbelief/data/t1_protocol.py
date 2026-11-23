"""Versioned T1 temporal task release and fold-scoped data interface."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from physbelief import __version__
from physbelief.tasks import TemporalAggregateLoadTask

from .common import stable_id, write_json
from .dataset import VALID_SPLITS, Stage0Dataset

SupportView = Literal["natural", "common"]

PROTOCOL_ID = "t1-temporal-protocol-v2"
EXPECTED_TASK_COUNTS = {
    "ref_h09_w09": 167_123,
    "h18_w09": 163_217,
    "h30_w09": 158_009,
    "h09_w01": 167_123,
    "h09_w03": 167_123,
}
EXPECTED_COMMON_COUNT = 158_009

MANIFEST_SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("participant_id", pa.string()),
        ("sequence_id", pa.string()),
        ("source_id", pa.string()),
        ("physical_cutoff_id", pa.string()),
        ("sample_id", pa.string()),
        ("cutoff_frame", pa.int64()),
        ("history_start_frame", pa.int64()),
        ("history_end_frame", pa.int64()),
        ("target_start_frame", pa.int64()),
        ("target_end_frame", pa.int64()),
        ("horizon_frames", pa.int32()),
        ("aggregation_frames", pa.int32()),
        ("target_value_N", pa.float64()),
        ("frame_table_path", pa.string()),
        ("label_table_path", pa.string()),
        ("rgb_row_group", pa.int32()),
        ("rgb_row_in_group", pa.int32()),
        ("validation_fold_id", pa.string()),
        ("calibration_fold_id", pa.string()),
        ("train_fold_ids", pa.list_(pa.string())),
    ]
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_hash(root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest(), len(files)


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA)
    table = table.sort_by(
        [("participant_id", "ascending"), ("sequence_id", "ascending"), ("cutoff_frame", "ascending")]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", use_dictionary=True)


def _task_definitions(config: Mapping[str, Any]) -> dict[str, TemporalAggregateLoadTask]:
    return {
        row["task_id"]: TemporalAggregateLoadTask(
            registry_task_id=row["task_id"],
            horizon_frames=int(row["horizon_frames"]),
            aggregation_frames=int(row["aggregation_frames"]),
            history_frames=int(config["observation"]["history_frames"]),
        )
        for row in config["tasks"]
    }


def _physical_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return str(row["participant"]), str(row["sequence"]), int(row["cutoff_frame"])


def _release_row(
    source: Mapping[str, Any], task: TemporalAggregateLoadTask
) -> dict[str, Any]:
    participant = str(source["participant"])
    sequence = str(source["sequence"])
    cutoff = int(source["cutoff_frame"])
    physical_id = stable_id("t1-physical-cutoff-v2", participant, sequence, cutoff)
    row = {
        "task_id": task.task_id,
        "participant_id": participant,
        "sequence_id": sequence,
        "source_id": str(source["source_ref"]),
        "physical_cutoff_id": physical_id,
        "sample_id": stable_id("t1-task-sample-v2", task.task_id, physical_id),
        "cutoff_frame": cutoff,
        "history_start_frame": int(source["history_start_frame"]),
        "history_end_frame": int(source["history_end_frame"]),
        "target_start_frame": int(source["target_start_frame"]),
        "target_end_frame": int(source["target_end_frame"]),
        "horizon_frames": task.horizon_frames,
        "aggregation_frames": task.aggregation_frames,
        "target_value_N": float(source["target_force_N"]),
        "frame_table_path": str(source["frame_table_path"]),
        "label_table_path": f"01_preprocessed/labels/{participant}/{sequence}.parquet",
        "rgb_row_group": int(source["rgb_row_group"]),
        "rgb_row_in_group": int(source["rgb_row_in_group"]),
        "validation_fold_id": str(source["validation_fold_id"]),
        "calibration_fold_id": str(source["calibration_fold_id"]),
        "train_fold_ids": list(source["train_fold_ids"]),
    }
    task.validate_row(row)
    if not np.isfinite(row["target_value_N"]):
        raise ValueError("T1 target value is not finite")
    return row


def _reference_map(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    columns = [
        "participant",
        "sequence",
        "cutoff_frame",
        "history_start_frame",
        "history_end_frame",
        "target_start_frame",
        "target_end_frame",
        "target_force_N",
    ]
    output: dict[tuple[str, str, int], dict[str, Any]] = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=columns):
        for row in batch.to_pylist():
            key = _physical_key(row)
            previous = output.get(key)
            if previous is None:
                output[key] = row
                continue
            comparable = (
                "history_start_frame",
                "history_end_frame",
                "target_start_frame",
                "target_end_frame",
                "target_force_N",
            )
            if any(previous[field] != row[field] for field in comparable):
                raise RuntimeError("Stage 0 fold-expanded reference rows disagree")
    return output


def _report(
    registry: list[dict[str, Any]],
    common_count: int,
    reference_error: float,
    e1_hash: str,
) -> str:
    lines = [
        "# T1 Temporal Forecasting Protocol v2",
        "",
        "Protocol ID: `t1-temporal-protocol-v2`  ",
        "Status: frozen task and data-interface release; no model training or scoring performed.",
        "",
        "## Target and observation contract",
        "",
        "For observation cutoff `t`, `H` is the offset to the final target frame and `W` is the number of physical measurements in the scalar target:",
        "",
        "`Y_t^(H,W) = mean(F_pub(t+H-W+1), ..., F_pub(t+H))`.",
        "",
        "Every sample exposes exactly 16 contiguous authorized Camera d RGB frames ending at `t`. Future RGB and pressure/load history are excluded from model inputs. Scalar supervision remains in published newtons and is returned through a separate target interface.",
        "",
        "## Frozen task registry",
        "",
        "| Task | H | W | Target offsets | Natural cutoffs | Common cutoffs | Participants | Episodes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in registry:
        lines.append(
            f"| {row['task_id']} | {row['horizon_frames']} | {row['aggregation_frames']} | "
            f"t+{row['target_start_offset']}…t+{row['target_end_offset']} | "
            f"{row['natural_support_count']} | {row['common_support_count']} | "
            f"{row['participant_count']} | {row['episode_count']} |"
        )
    lines.extend(
        [
            "",
            f"Common support contains {common_count:,} identity-matched physical cutoffs. Each task manifest contains one row per physical observation; fold roles are references rather than duplicated observations.",
            "",
            "Natural support is the primary view for evaluation within one task. Common support is the primary view for sensitivity comparisons across H/W. Stable `physical_cutoff_id` and task-specific `sample_id` fields support joins without relying on row order.",
            "",
            "## E1 compatibility",
            "",
            f"The `(9,9)` target and boundaries were checked against the frozen Stage 0 forecast manifest. Maximum absolute target error was `{reference_error:.3g} N`. The frozen E1 release tree hash remained `{e1_hash}` and no E1 prediction is assigned to another target definition.",
            "",
            "## Future evaluation protocol",
            "",
            "The primary metric is raw episode-macro CRPS. Auxiliary metrics are predictive-median MAE, 50/80/90% coverage, interval width, interval score, NLL, and negative-support probability. Comparisons use participant-level pairing and matched folds, seeds, and physical cutoffs where applicable. CRPS Skill Scores require task-specific Prior and Causal Time-only references. Calibration participants remain isolated from model selection, and dispersion scaling remains a failed diagnostic rather than a default postprocessor.",
            "",
            "## T2 boundary",
            "",
            "T1 predicts a distribution over one aggregated future physical quantity. The manifests retain validated frame-level label paths and explicit target boundaries so a later T2 protocol can define a joint future trajectory distribution. This release does not construct trajectory targets or train T2 models.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "physbelief-t1-protocol build --project-root .",
            "physbelief-t1-protocol verify --project-root .",
            "```",
            "",
            "The release is derived from T1.0 and Stage 0 only. Raw EgoPressure data was not opened, Stage 0 was not regenerated, and no model was trained or evaluated.",
            "",
        ]
    )
    return "\n".join(lines)


def build_t1_protocol(
    project_root: str | Path,
    config_path: str | Path = "configs/experiments/t1_temporal_protocol_v2.yaml",
) -> dict[str, Any]:
    """Materialize the frozen T1-v2 task layer from validated T1.0 support."""
    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config_bytes = config_file.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["protocol_id"] != PROTOCOL_ID:
        raise ValueError(f"unexpected protocol ID: {config['protocol_id']}")
    tasks = _task_definitions(config)
    if set(tasks) != set(EXPECTED_TASK_COUNTS):
        raise ValueError("T1-v2 task matrix differs from the approved T1.0 matrix")

    source_root = root / config["source_audit_root"]
    source_manifest_path = source_root / "audit_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest["status"] != "complete":
        raise RuntimeError("T1.0 source audit is not complete")
    candidate_path = source_root / "candidate_support.parquet"
    common_path = source_root / "common_support.parquet"
    splits_path = root / "02_benchmark_samples/splits.json"
    stage0_reference_path = root / "02_benchmark_samples/forecast_manifest.parquet"
    e1_root = root / "artifacts/E1/e1-development-v1"
    e1_hash_before, e1_file_count = _tree_hash(e1_root)

    split_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    fold_ids = [fold["fold_id"] for fold in split_doc["folds"]]
    if len(fold_ids) != 7 or len(split_doc["participants"]) != 7:
        raise RuntimeError("T1-v2 requires the frozen seven-fold participant split")
    fold_roles = {
        "schema_version": "physbelief-t1-fold-roles-v1",
        "folds": split_doc["folds"],
        "participants": split_doc["participants"],
        "source": "02_benchmark_samples/splits.json",
        "physical_rows_are_not_fold_expanded": True,
    }

    common_source = pq.read_table(
        common_path, columns=["participant", "sequence", "cutoff_frame"]
    ).to_pylist()
    common_keys = {_physical_key(row) for row in common_source}
    if len(common_keys) != EXPECTED_COMMON_COUNT:
        raise RuntimeError("T1.0 common support size differs from the frozen value")

    reference_map = _reference_map(stage0_reference_path)
    release_root = root / config["release_root"]
    natural_root = release_root / "manifests/natural"
    common_root = release_root / "manifests/common"
    registry: list[dict[str, Any]] = []
    all_checks: list[dict[str, Any]] = []
    reference_error = 0.0
    common_identity_reference: set[str] | None = None

    source_file = pq.ParquetFile(candidate_path)
    source_columns = [field.name for field in source_file.schema_arrow]
    for task_id, task in tasks.items():
        source_table = pq.read_table(
            candidate_path,
            columns=source_columns,
            filters=[("task_id", "=", task_id)],
        )
        source_rows = source_table.to_pylist()
        rows = [_release_row(row, task) for row in source_rows]
        physical_ids = [row["physical_cutoff_id"] for row in rows]
        sample_ids = [row["sample_id"] for row in rows]
        if len(rows) != EXPECTED_TASK_COUNTS[task_id]:
            raise RuntimeError(f"unexpected natural support size for {task_id}")
        if len(set(physical_ids)) != len(rows) or len(set(sample_ids)) != len(rows):
            raise RuntimeError(f"duplicate identity in {task_id} natural support")
        common_rows = [row for row, source in zip(rows, source_rows) if _physical_key(source) in common_keys]
        if len(common_rows) != EXPECTED_COMMON_COUNT:
            raise RuntimeError(f"unexpected common support size for {task_id}")
        common_ids = {row["physical_cutoff_id"] for row in common_rows}
        if common_identity_reference is None:
            common_identity_reference = common_ids
        elif common_ids != common_identity_reference:
            raise RuntimeError("task common-support identities do not match")
        if not common_ids.issubset(set(physical_ids)):
            raise RuntimeError("common support is not an identity subset of natural support")

        participants = {row["participant_id"] for row in rows}
        episodes = {(row["participant_id"], row["sequence_id"]) for row in rows}
        if participants != set(split_doc["participants"]) or len(episodes) != 434:
            raise RuntimeError(f"participant/episode coverage mismatch for {task_id}")
        _write_manifest(natural_root / f"{task_id}.parquet", rows)
        _write_manifest(common_root / f"{task_id}.parquet", common_rows)

        if task_id == "ref_h09_w09":
            source_by_key = {
                (row["participant_id"], row["sequence_id"], row["cutoff_frame"]): row
                for row in rows
            }
            if set(source_by_key) != set(reference_map):
                raise RuntimeError("reference task physical support differs from Stage 0")
            for key, row in source_by_key.items():
                reference = reference_map[key]
                if (
                    row["history_start_frame"] != reference["history_start_frame"]
                    or row["history_end_frame"] != reference["history_end_frame"]
                    or row["target_start_frame"] != reference["target_start_frame"]
                    or row["target_end_frame"] != reference["target_end_frame"]
                ):
                    raise RuntimeError("reference task boundaries differ from Stage 0")
                reference_error = max(
                    reference_error,
                    abs(row["target_value_N"] - float(reference["target_force_N"])),
                )
            if reference_error > 1.0e-10:
                raise RuntimeError("reference task target differs from Stage 0")

        registry.append(
            {
                "task_id": task_id,
                "target_type": "future_aggregate_published_load",
                "unit": "published_N",
                "history_frames": task.history_frames,
                "horizon_frames": task.horizon_frames,
                "aggregation_frames": task.aggregation_frames,
                "target_start_offset": task.target_start_offset,
                "target_end_offset": task.horizon_frames,
                "natural_support_count": len(rows),
                "common_support_count": len(common_rows),
                "participant_count": len(participants),
                "episode_count": len(episodes),
                "natural_manifest": f"manifests/natural/{task_id}.parquet",
                "common_manifest": f"manifests/common/{task_id}.parquet",
                "formula": "mean(F_pub(t+H-W+1), ..., F_pub(t+H))",
            }
        )
        all_checks.extend(
            [
                {"check": f"{task_id}.natural_count", "passed": len(rows) == EXPECTED_TASK_COUNTS[task_id]},
                {"check": f"{task_id}.common_count", "passed": len(common_rows) == EXPECTED_COMMON_COUNT},
                {"check": f"{task_id}.unique_identity", "passed": len(set(physical_ids)) == len(rows)},
                {"check": f"{task_id}.unique_sample_id", "passed": len(set(sample_ids)) == len(rows)},
                {"check": f"{task_id}.common_is_natural_subset", "passed": common_ids.issubset(set(physical_ids))},
                {"check": f"{task_id}.participant_count", "passed": len(participants) == 7},
                {"check": f"{task_id}.episode_count", "passed": len(episodes) == 434},
                {"check": f"{task_id}.history_length_16", "passed": all(row["history_end_frame"] - row["history_start_frame"] + 1 == 16 for row in rows)},
                {"check": f"{task_id}.no_history_target_overlap", "passed": all(row["target_start_frame"] > row["history_end_frame"] for row in rows)},
                {"check": f"{task_id}.target_start_offset", "passed": all(row["target_start_frame"] - row["cutoff_frame"] == task.target_start_offset for row in rows)},
                {"check": f"{task_id}.target_end_offset", "passed": all(row["target_end_frame"] - row["cutoff_frame"] == task.horizon_frames for row in rows)},
                {"check": f"{task_id}.finite_target", "passed": all(np.isfinite(row["target_value_N"]) for row in rows)},
            ]
        )

    task_registry = {
        "schema_version": "physbelief-t1-task-registry-v2",
        "protocol_id": PROTOCOL_ID,
        "h_definition": "integer offset from cutoff t to the final physical target frame",
        "w_definition": "number of contiguous published-load measurements in the scalar target",
        "tasks": registry,
    }
    protocol = {
        "schema_version": config["schema_version"],
        "protocol_id": PROTOCOL_ID,
        "status": "frozen",
        "dataset": config["dataset"],
        "observation": config["observation"],
        "target_formula": "Y_t^(H,W) = mean(F_pub(t+H-W+1), ..., F_pub(t+H))",
        "support_views": config["support_views"],
        "evaluation": config["evaluation"],
        "fold_roles": "fold_roles.json",
        "task_registry": "task_registry.json",
        "model_input_excludes": ["target_value_N", "future_rgb", "pressure_history", "published_load_history"],
        "t1_t2_boundary": {
            "T1": "distribution over one aggregated future physical quantity",
            "T2": "joint distribution over a future physical trajectory; deferred",
        },
    }
    natural_metadata = {
        "view": "natural",
        "role": config["support_views"]["natural"]["role"],
        "one_row_per_physical_cutoff": True,
        "tasks": {row["task_id"]: row["natural_support_count"] for row in registry},
    }
    common_metadata = {
        "view": "common",
        "role": config["support_views"]["common"]["role"],
        "physical_cutoff_count": EXPECTED_COMMON_COUNT,
        "identity_join_field": "physical_cutoff_id",
        "identical_history_by_identity": True,
        "one_row_per_task_and_physical_cutoff": True,
    }

    write_json(release_root / "protocol.json", protocol)
    write_json(release_root / "task_registry.json", task_registry)
    write_json(release_root / "fold_roles.json", fold_roles)
    write_json(release_root / "natural_support.json", natural_metadata)
    write_json(release_root / "common_support.json", common_metadata)

    inputs = [
        config_file,
        source_manifest_path,
        source_root / "candidate_tasks.json",
        candidate_path,
        common_path,
        splits_path,
        stage0_reference_path,
    ]
    input_hashes = {path.relative_to(root).as_posix(): _sha256(path) for path in inputs}
    build_fingerprint = hashlib.sha256(
        json.dumps(input_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    validation = {
        "status": "passed" if all(row["passed"] for row in all_checks) else "failed",
        "checks": all_checks,
        "check_count": len(all_checks),
        "failure_count": sum(not row["passed"] for row in all_checks),
        "reference_target_max_abs_error_N": reference_error,
        "reference_target_tolerance_N": 1.0e-10,
        "participant_count": 7,
        "episode_count": 434,
        "common_support_physical_cutoffs": EXPECTED_COMMON_COUNT,
        "common_identity_exact_across_tasks": True,
        "reference_physical_identity_exact": True,
        "reference_history_and_target_boundaries_exact": True,
        "fold_role_counts": {"train": 5, "validation": 1, "calibration": 1},
        "model_input_excludes_target_and_sensor_history": True,
    }
    write_json(release_root / "validation_audit.json", validation)
    e1_hash_after, e1_file_count_after = _tree_hash(e1_root)
    if (e1_hash_before, e1_file_count) != (e1_hash_after, e1_file_count_after):
        raise RuntimeError("frozen E1 release changed during T1 protocol build")
    provenance = {
        "status": "passed",
        "protocol_id": PROTOCOL_ID,
        "software_version": __version__,
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "build_fingerprint": build_fingerprint,
        "input_hashes": input_hashes,
        "source_t1_0_audit_content_hash": source_manifest["audit_content_hash"],
        "e1_release_tree_sha256_before": e1_hash_before,
        "e1_release_tree_sha256_after": e1_hash_after,
        "e1_release_file_count": e1_file_count,
        "raw_data_read": False,
        "stage0_regenerated_or_modified": False,
        "e1_release_modified": False,
        "models_trained_or_scored": False,
        "fold_expansion_materialized": False,
    }
    write_json(release_root / "provenance_audit.json", provenance)
    report = _report(registry, EXPECTED_COMMON_COUNT, reference_error, e1_hash_after)
    (release_root / "protocol_report.md").write_text(report, encoding="utf-8")
    docs_path = root / "docs/t1/t1_protocol_v2.md"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(report, encoding="utf-8")

    content_files = sorted(
        path.relative_to(release_root).as_posix()
        for path in release_root.rglob("*")
        if path.is_file() and path.name not in {"release_manifest.json", "release_files_sha256.csv"}
    )
    release_manifest = {
        "schema_version": "physbelief-t1-release-v2",
        "protocol_id": PROTOCOL_ID,
        "status": "complete",
        "build_fingerprint": build_fingerprint,
        "content_files": content_files,
        "release_hash_file": "release_files_sha256.csv",
        "hash_file_excludes_itself": True,
        "docs_report": "docs/t1/t1_protocol_v2.md",
    }
    write_json(release_root / "release_manifest.json", release_manifest)
    hash_targets = sorted(
        path for path in release_root.rglob("*") if path.is_file() and path.name != "release_files_sha256.csv"
    )
    hash_path = release_root / "release_files_sha256.csv"
    with hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in hash_targets:
            writer.writerow(
                {
                    "path": path.relative_to(release_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return release_manifest


def verify_t1_protocol(
    project_root: str | Path,
    config_path: str | Path = "configs/experiments/t1_temporal_protocol_v2.yaml",
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    release_root = root / config["release_root"]
    failures = []
    checked = 0
    with (release_root / "release_files_sha256.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            checked += 1
            path = release_root / row["path"]
            if (
                not path.is_file()
                or path.stat().st_size != int(row["bytes"])
                or _sha256(path) != row["sha256"]
            ):
                failures.append(row["path"])
    validation = json.loads((release_root / "validation_audit.json").read_text(encoding="utf-8"))
    provenance = json.loads((release_root / "provenance_audit.json").read_text(encoding="utf-8"))
    if validation["status"] != "passed":
        failures.append("validation_audit.json:status")
    e1_hash, e1_files = _tree_hash(root / "artifacts/E1/e1-development-v1")
    if e1_hash != provenance["e1_release_tree_sha256_after"] or e1_files != provenance["e1_release_file_count"]:
        failures.append("artifacts/E1/e1-development-v1")
    return {
        "status": "passed" if not failures else "failed",
        "checked_release_files": checked,
        "failures": failures,
        "e1_release_unchanged": "artifacts/E1/e1-development-v1" not in failures,
    }


@dataclass(frozen=True)
class T1ModelInput:
    """Authorized task metadata and feature reference, with no physical target value."""

    source_id: str
    physical_cutoff_id: str
    sample_id: str
    task_id: str
    participant_id: str
    sequence_id: str
    fold_id: str
    split: str
    support_view: str
    history_start_frame: int
    history_end_frame: int
    observation_cutoff_frame: int
    target_start_offset: int
    target_end_offset: int
    horizon_frames: int
    aggregation_frames: int
    frame_table_path: str
    rgb_row_group: int
    rgb_row_in_group: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class T1Target:
    target_value_N: float
    sample_id: str
    task_id: str
    fold_id: str


class T1ProtocolDataset:
    """Read the immutable T1-v2 manifests without fold-expanded storage."""

    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path | None = None,
        *,
        release_root: str | Path = "artifacts/T1/t1-temporal-protocol-v2",
        stage0_dataset: Stage0Dataset | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        path = Path(release_root)
        self.release_root = path if path.is_absolute() else self.project_root / path
        self.protocol = json.loads((self.release_root / "protocol.json").read_text(encoding="utf-8"))
        self.registry = json.loads((self.release_root / "task_registry.json").read_text(encoding="utf-8"))
        self.fold_roles = json.loads((self.release_root / "fold_roles.json").read_text(encoding="utf-8"))
        self._tasks = {row["task_id"]: row for row in self.registry["tasks"]}
        self.stage0 = stage0_dataset
        if self.stage0 is None and raw_data_root is not None:
            self.stage0 = Stage0Dataset(self.project_root, raw_data_root)

    def for_fold(self, fold_id: str) -> T1FoldView:
        known = {fold["fold_id"] for fold in self.fold_roles["folds"]}
        if fold_id not in known:
            raise ValueError(f"unknown T1 fold {fold_id!r}")
        return T1FoldView(self, fold_id)


@dataclass(frozen=True)
class T1FoldView:
    dataset: T1ProtocolDataset
    fold_id: str

    def _participants(self, split: str) -> list[str]:
        if split not in VALID_SPLITS:
            raise ValueError(f"invalid split {split!r}")
        fold = next(row for row in self.dataset.fold_roles["folds"] if row["fold_id"] == self.fold_id)
        return sorted(participant for participant, role in fold["assignments"].items() if role == split)

    def samples(
        self, task_id: str, split: str, *, support: SupportView = "natural"
    ) -> pa.Table:
        if task_id not in self.dataset._tasks:
            raise ValueError(f"unknown T1 task {task_id!r}")
        if support not in {"natural", "common"}:
            raise ValueError("support must be 'natural' or 'common'")
        manifest = self.dataset.release_root / "manifests" / support / f"{task_id}.parquet"
        table = pq.read_table(manifest)
        participants = pa.array(self._participants(split), type=pa.string())
        table = table.filter(pc.is_in(table["participant_id"], value_set=participants))
        count = table.num_rows
        return (
            table.append_column("fold_id", pa.array([self.fold_id] * count))
            .append_column("split", pa.array([split] * count))
            .append_column("support_view", pa.array([support] * count))
        )

    def model_input(self, sample: Mapping[str, Any]) -> T1ModelInput:
        self._validate_fold_row(sample)
        cutoff = int(sample["cutoff_frame"])
        value = T1ModelInput(
            source_id=str(sample["source_id"]),
            physical_cutoff_id=str(sample["physical_cutoff_id"]),
            sample_id=str(sample["sample_id"]),
            task_id=str(sample["task_id"]),
            participant_id=str(sample["participant_id"]),
            sequence_id=str(sample["sequence_id"]),
            fold_id=self.fold_id,
            split=str(sample["split"]),
            support_view=str(sample["support_view"]),
            history_start_frame=int(sample["history_start_frame"]),
            history_end_frame=int(sample["history_end_frame"]),
            observation_cutoff_frame=cutoff,
            target_start_offset=int(sample["target_start_frame"]) - cutoff,
            target_end_offset=int(sample["target_end_frame"]) - cutoff,
            horizon_frames=int(sample["horizon_frames"]),
            aggregation_frames=int(sample["aggregation_frames"]),
            frame_table_path=str(sample["frame_table_path"]),
            rgb_row_group=int(sample["rgb_row_group"]),
            rgb_row_in_group=int(sample["rgb_row_in_group"]),
        )
        if value.history_end_frame != value.observation_cutoff_frame:
            raise ValueError("T1 model input history exceeds its authorized cutoff")
        return value

    def target(self, sample: Mapping[str, Any]) -> T1Target:
        self._validate_fold_row(sample)
        return T1Target(
            target_value_N=float(sample["target_value_N"]),
            sample_id=str(sample["sample_id"]),
            task_id=str(sample["task_id"]),
            fold_id=self.fold_id,
        )

    def load_rgb_history(self, sample: Mapping[str, Any]) -> list[np.ndarray]:
        self._validate_fold_row(sample)
        if self.dataset.stage0 is None:
            raise RuntimeError("raw_data_root or a Stage0Dataset is required to load RGB")
        normalized = {
            "participant": sample["participant_id"],
            "sequence": sample["sequence_id"],
            "history_start_frame": sample["history_start_frame"],
            "history_end_frame": sample["history_end_frame"],
            "cutoff_frame": sample["cutoff_frame"],
            "target_start_frame": sample["target_start_frame"],
        }
        return self.dataset.stage0.load_rgb_history(normalized)

    def prediction_provenance(
        self, sample: Mapping[str, Any], *, model_id: str
    ) -> dict[str, Any]:
        self._validate_fold_row(sample)
        if not model_id:
            raise ValueError("model_id must be non-empty")
        return {
            "source_id": str(sample["source_id"]),
            "physical_cutoff_id": str(sample["physical_cutoff_id"]),
            "sample_id": str(sample["sample_id"]),
            "task_id": str(sample["task_id"]),
            "fold_id": self.fold_id,
            "model_fold_id": self.fold_id,
            "model_id": model_id,
            "split": str(sample["split"]),
            "support_view": str(sample["support_view"]),
            "participant_id": str(sample["participant_id"]),
            "sequence_id": str(sample["sequence_id"]),
        }

    def _validate_fold_row(self, sample: Mapping[str, Any]) -> None:
        if sample.get("fold_id") != self.fold_id:
            raise ValueError("T1 sample and model fold do not match")
        split = str(sample.get("split"))
        if str(sample["participant_id"]) not in self._participants(split):
            raise ValueError("T1 sample participant does not have the declared fold role")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "verify"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--project-root", default=".")
        subparser.add_argument(
            "--config", default="configs/experiments/t1_temporal_protocol_v2.yaml"
        )
    args = parser.parse_args()
    result = (
        build_t1_protocol(args.project_root, args.config)
        if args.command == "build"
        else verify_t1_protocol(args.project_root, args.config)
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
