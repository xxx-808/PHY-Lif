from __future__ import annotations

import json
from pathlib import Path

from physbelief.experiments.provenance import (
    PROVENANCE_SCHEMA_VERSION,
    capture_run_provenance,
    sha256_file,
)
from physbelief.experiments.run_record import (
    PREDICTION_PROVENANCE_FIELDS,
    RunRecord,
    _manifest_paths,
    write_run_record,
)


def _minimal_project(root: Path) -> tuple[Path, Path]:
    source = root / "src/example/model.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")
    config = root / "configs/experiment.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("status: test-protocol-v1\n", encoding="utf-8")
    lock = root / "requirements/validated.txt"
    lock.parent.mkdir(parents=True)
    lock.write_text("numpy==2.5.2\n", encoding="utf-8")
    manifest = root / "manifests/samples.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"samples": 3}\n', encoding="utf-8")
    return config, manifest


def test_provenance_records_source_config_manifest_environment_and_missing_git(
    tmp_path: Path,
) -> None:
    config, manifest = _minimal_project(tmp_path)
    provenance = capture_run_provenance(
        tmp_path,
        configuration_path=config,
        configuration_hash="canonical-config-hash",
        protocol_version="test-protocol-v1",
        task_configuration={"history_frames": 16, "horizon_frames": 9},
        manifest_paths=[manifest],
        training_configuration={
            "mixed_precision": True,
            "model": {"autocast_dtype": "bfloat16"},
        },
        seed=7,
    )

    assert provenance["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert provenance["source"]["git"]["available"] is False
    assert provenance["source"]["git"]["commit"] is None
    assert provenance["source"]["snapshot_file_count"] == 3
    assert len(provenance["source"]["snapshot_hash"]) == 64
    assert provenance["configuration"]["sha256"] == sha256_file(config)
    assert provenance["configuration"]["canonical_hash"] == "canonical-config-hash"
    assert provenance["manifests"]["files"][0]["sha256"] == sha256_file(manifest)
    assert provenance["dependencies"]["lockfiles"][0]["sha256"] == sha256_file(
        tmp_path / "requirements/validated.txt"
    )
    environment = provenance["dependencies"]["environment"]
    assert environment["python"]
    assert "xformers_available" in environment
    assert "flash_attention_package_available" in environment
    assert provenance["randomness_and_precision"]["seed"] == 7
    assert provenance["randomness_and_precision"]["precision"] == {
        "autocast_dtype": "bfloat16",
        "mixed_precision": True,
    }
    assert provenance["pretrained_model"] is None


def test_provenance_records_nested_numerical_precision(tmp_path: Path) -> None:
    config, manifest = _minimal_project(tmp_path)
    provenance = capture_run_provenance(
        tmp_path,
        configuration_path=config,
        configuration_hash="config-hash",
        protocol_version="test-protocol-v1",
        task_configuration={"target": "future_load"},
        manifest_paths=[manifest],
        training_configuration={
            "numerical_precision": {
                "cuda_features": "float16_autocast",
                "target_metrics": "float64",
            }
        },
        seed=2,
    )
    assert provenance["randomness_and_precision"]["precision"] == {
        "numerical_precision": {
            "cuda_features": "float16_autocast",
            "target_metrics": "float64",
        }
    }


def test_nested_experiment_config_resolves_manifests_from_project_root(
    tmp_path: Path,
) -> None:
    config = tmp_path / "configs/experiments/t1_2_2/task.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("status: frozen\n", encoding="utf-8")
    protocol = type(
        "Protocol",
        (),
        {
            "config_path": config,
            "input": {
                "manifest": "t1_task",
                "task_registry": "artifacts/T1/protocol/task_registry.json",
                "task_manifest": "artifacts/T1/protocol/manifests/natural/task.parquet",
                "common_support": "artifacts/T1/protocol/manifests/common/task.parquet",
            },
        },
    )()
    paths = _manifest_paths(protocol, tmp_path)
    assert paths == [
        tmp_path / "02_benchmark_samples/splits.json",
        tmp_path / "artifacts/T1/protocol/task_registry.json",
        tmp_path / "artifacts/T1/protocol/manifests/natural/task.parquet",
        tmp_path / "artifacts/T1/protocol/manifests/common/task.parquet",
    ]


def test_write_run_record_finalizes_checkpoint_and_prediction_hashes(
    tmp_path: Path,
) -> None:
    config, manifest = _minimal_project(tmp_path)
    run_dir = tmp_path / "artifacts/run"
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "best.pt"
    prediction = run_dir / "validation_raw.parquet"
    checkpoint.write_bytes(b"checkpoint-bytes")
    prediction.write_bytes(b"prediction-bytes")
    provenance = capture_run_provenance(
        tmp_path,
        configuration_path=config,
        configuration_hash="config-hash",
        protocol_version="test-protocol-v1",
        task_configuration={"target": "future_load"},
        manifest_paths=[manifest],
        training_configuration={"precision": "float32"},
        seed=3,
    )
    record = RunRecord(
        run_id="test-run",
        created_at_utc="2026-11-10T00:00:00+00:00",
        code_version="package:0.2.1;git:unavailable",
        dataset_name="test",
        dataset_version="v1",
        task_configuration={"target": "future_load"},
        task_config_hash="task-hash",
        participant_fold="dev_fold_00",
        model_configuration={"family": "test"},
        seed=3,
        experiment_id="E1",
        prediction_provenance={
            "required_fields": list(PREDICTION_PROVENANCE_FIELDS),
            "prediction_source_experiment": None,
        },
        reproducibility=provenance,
    )
    output = run_dir / "run.json"
    write_run_record(output, record)
    written = json.loads(output.read_text(encoding="utf-8"))
    artifacts = written["reproducibility"]["artifacts"]
    assert artifacts["status"] == "complete"
    assert len(artifacts["set_hash"]) == 64
    by_name = {Path(row["path"]).name: row for row in artifacts["files"]}
    assert by_name["best.pt"]["sha256"] == sha256_file(checkpoint)
    assert by_name["validation_raw.parquet"]["sha256"] == sha256_file(prediction)
    assert "run.json" not in by_name
