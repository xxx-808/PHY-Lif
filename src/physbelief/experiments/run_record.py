"""Reproducible, JSON-serializable run identity and provenance."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from physbelief import __version__

from .protocols import ExperimentProtocol
from .provenance import capture_artifact_hashes, capture_run_provenance

PREDICTION_PROVENANCE_FIELDS = (
    "source_id",
    "fold_id",
    "model_fold_id",
    "model_id",
)


def detect_code_version(project_root: str | Path) -> str:
    """Return an explicit environment override, Git commit, or package fallback."""
    override = os.environ.get("PHYSBELIEF_CODE_VERSION")
    if override:
        return override
    root = Path(project_root).resolve()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return f"git:{commit}{'+dirty' if dirty else ''}"
    except (FileNotFoundError, subprocess.SubprocessError):
        return f"package:{__version__};git:unavailable"


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    created_at_utc: str
    code_version: str
    dataset_name: str
    dataset_version: str
    task_configuration: Mapping[str, Any]
    task_config_hash: str
    participant_fold: str
    model_configuration: Mapping[str, Any]
    seed: int
    experiment_id: str
    prediction_provenance: Mapping[str, Any]
    reproducibility: Mapping[str, Any]

    def __post_init__(self) -> None:
        required_text = (
            self.run_id,
            self.code_version,
            self.dataset_name,
            self.dataset_version,
            self.task_config_hash,
            self.participant_fold,
            self.experiment_id,
        )
        if any(not value for value in required_text):
            raise ValueError("run record fields must be non-empty")
        fields = self.prediction_provenance.get("required_fields")
        if list(fields or []) != list(PREDICTION_PROVENANCE_FIELDS):
            raise ValueError("run record must declare the prediction provenance schema")
        if self.reproducibility.get("schema_version") != "physbelief-run-provenance-v2":
            raise ValueError("run record must contain provenance schema v2")


def _manifest_paths(
    protocol: ExperimentProtocol, project_root: str | Path
) -> list[Path]:
    root = Path(project_root).resolve()
    paths = [root / "02_benchmark_samples/splits.json"]
    manifest = protocol.input.get("manifest")
    if manifest == "forecast":
        paths.append(root / "02_benchmark_samples/forecast_manifest.parquet")
    elif manifest == "revision_observations":
        paths.append(root / "02_benchmark_samples/revision_observations.parquet")
    for key in ("task_registry", "task_manifest", "common_support"):
        value = protocol.input.get(key)
        if value:
            paths.append(Path(value) if Path(value).is_absolute() else root / value)
    return paths


def build_run_record(
    protocol: ExperimentProtocol,
    *,
    project_root: str | Path,
    fold_id: str,
    model_configuration: Mapping[str, Any],
    seed: int,
    run_id: str,
) -> RunRecord:
    if seed not in protocol.run["seeds"]:
        raise ValueError("seed is not declared by the experiment protocol")
    preprocessing_config = protocol.input.get("encoder_config")
    if preprocessing_config is None and protocol.input.get("feature_cache"):
        preprocessing_config = "configs/features/dinov2_vits14_global.yaml"
    reproducibility = capture_run_provenance(
        project_root,
        configuration_path=protocol.config_path,
        configuration_hash=protocol.config_hash,
        protocol_version=protocol.status,
        task_configuration=protocol.task,
        manifest_paths=_manifest_paths(protocol, project_root),
        training_configuration=protocol.training,
        seed=seed,
        preprocessing_config_path=preprocessing_config,
    )
    return RunRecord(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        code_version=detect_code_version(project_root),
        dataset_name=str(protocol.dataset["name"]),
        dataset_version=str(protocol.dataset["version"]),
        task_configuration=dict(protocol.task),
        task_config_hash=protocol.task_config_hash,
        participant_fold=fold_id,
        model_configuration=dict(model_configuration),
        seed=seed,
        experiment_id=protocol.experiment_id,
        prediction_provenance={
            "required_fields": list(PREDICTION_PROVENANCE_FIELDS),
            "prediction_source_experiment": protocol.prediction_source,
        },
        reproducibility=reproducibility,
    )


def write_run_record(path: str | Path, record: RunRecord) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(record)
    project_root = Path(record.reproducibility["project_root"])
    payload["reproducibility"]["artifacts"] = capture_artifact_hashes(
        output.parent, project_root
    )
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
