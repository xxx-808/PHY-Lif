"""Validated YAML composition for E1-E6 protocols."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentProtocol:
    """One experiment's composition, without its implementation or fitted state."""

    experiment_id: str
    status: str
    dataset: Mapping[str, Any]
    task: Mapping[str, Any]
    input: Mapping[str, Any]
    model: Mapping[str, Any] | None
    evaluation: Mapping[str, Any]
    calibration: Mapping[str, Any]
    training: Mapping[str, Any]
    folds: Mapping[str, Any]
    run: Mapping[str, Any]
    config_path: Path
    config_hash: str

    @property
    def prediction_source(self) -> str | None:
        value = self.input.get("prediction_source")
        return str(value) if value is not None else None

    @property
    def task_config_hash(self) -> str:
        return _canonical_hash(self.task)

    def validate(self) -> None:
        supported = {f"E{index}" for index in range(1, 7)} | {
            "T1.2.1",
            "T1.2.2-A",
            "T1.2.2-B",
            "T1.2.3-B",
            "T1.2.4-B",
        }
        if self.experiment_id not in supported:
            raise ValueError("experiment_id is not supported by this package version")
        if self.dataset.get("adapter") != "egopressure":
            raise ValueError("only the implemented EgoPressure adapter is currently supported")
        if not self.dataset.get("version"):
            raise ValueError("experiment config must pin a dataset version")
        if self.folds.get("protocol") != "rotating_participant_independent_v1":
            raise ValueError("experiment must use the validated Stage 0 fold protocol")
        trajectory = self.experiment_id == "E2" and self.task.get("kind") == "future_load_trajectory"
        if trajectory and (self.task.get("dimension") != 9 or self.task.get("history_frames") != 16
                or self.task.get("horizon_frames") != 9 or self.task.get("window_frames") != 9
                or self.task.get("unit") != "published_N"
                or self.prediction_source is not None
                or self.input.get("manifest") != "forecast"
                or self.calibration.get("method") != "none"):
            raise ValueError("E2 trajectory requires Reference (9,9), frozen E1 inputs and raw predictions")
        if self.experiment_id in {"E2", "E6"} and not trajectory and self.prediction_source != "E1":
            raise ValueError(f"{self.experiment_id} must reuse E1 predictions")
        if self.experiment_id in {"E3", "E4"}:
            if self.input.get("manifest") != "revision_observations":
                raise ValueError("E3/E4 must use fixed-target revision observations")
            if self.task.get("target_anchor") != "fixed_full_cutoff_target":
                raise ValueError("E3/E4 must retain the fixed future target")
        if self.experiment_id == "E5" and not self.status.startswith("deferred"):
            raise ValueError("E5 must remain deferred pending scientific validation")
        if self.experiment_id in {
            "T1.2.1",
            "T1.2.2-A",
            "T1.2.2-B",
            "T1.2.3-B",
            "T1.2.4-B",
        }:
            if self.task.get("protocol_version") != "t1-temporal-protocol-v2":
                raise ValueError("T1 training must use the frozen T1 temporal protocol v2")
            if self.input.get("manifest") != "t1_task":
                raise ValueError("T1 training must read task values from the frozen T1 manifest")
            support = self.input.get("support_policy", {})
            if support.get("train") != "natural" or support.get("validation") != "natural":
                raise ValueError("T1 training and within-task validation use natural support")
            if support.get("cross_task_evaluation") != "common":
                raise ValueError("T1 cross-task analysis must use common support")
            if self.calibration.get("method") != "none":
                raise ValueError("T1 keeps raw predictions and disables dispersion scaling")
        if self.experiment_id == "T1.2.3-B":
            if self.model.get("family") != "frozen_dinov3_temporal_gru_gaussian":
                raise ValueError("T1.2.3-B is frozen to the DINOv3 GRU Gaussian")
            if self.status in {
                "t1_2_3b_dinov3_protocol_v1_frozen",
                "t1_2_3b_dinov3_pilot_v1_frozen",
            }:
                temporal = self.model.get("temporal_gru", {})
                expected = {
                    "encoder": "dinov3_vits16",
                    "encoder_frozen": True,
                    "feature_dimension": 384,
                    "history_frames": 16,
                    "hidden_dimension": 256,
                    "layers": 2,
                    "head_hidden_dimension": 128,
                    "trainable_parameter_count": 920962,
                }
                if any(temporal.get(key) != value for key, value in expected.items()):
                    raise ValueError("T1.2.3-B model does not match the frozen architecture")
            if self.run.get("formal_training_allowed"):
                if self.status != "t1_2_3b_dinov3_protocol_v1_frozen":
                    raise ValueError("formal DINOv3 training requires the frozen B protocol")
                if not self.run.get("protocol_frozen_before_training"):
                    raise ValueError("formal DINOv3 protocol must be frozen before training")
                if self.run.get("readiness_release") != (
                    "artifacts/T1/t1-2-3a-dinov3-readiness-v2"
                ):
                    raise ValueError("formal DINOv3 training must pin readiness v2")
        if self.experiment_id == "T1.2.4-B":
            if self.model.get("family") != "frozen_vjepa21_video_pooled_gaussian":
                raise ValueError("T1.2.4-B is frozen to the V-JEPA pooled Gaussian")
            visual = self.model.get("visual", {}).get("video_pooled", {})
            expected = {
                "encoder": "vjepa21_vitb384",
                "encoder_frozen": True,
                "feature_dimension": 768,
                "hidden_dimensions": [256, 128],
                "trainable_parameter_count": 230018,
            }
            if any(visual.get(key) != value for key, value in expected.items()):
                raise ValueError("T1.2.4-B model does not match the frozen architecture")
            if self.run.get("formal_training_allowed"):
                if self.status != "t1_2_4b_vjepa21_protocol_v1_frozen":
                    raise ValueError("formal V-JEPA training requires the frozen B protocol")
                if not self.run.get("protocol_frozen_before_training"):
                    raise ValueError("formal V-JEPA protocol must be frozen before training")
                if self.run.get("cache_release") != (
                    "artifacts/T1/t1-2-4b0-vjepa21-cache-v1"
                ):
                    raise ValueError("formal V-JEPA training must pin the B0 cache release")
        seeds = self.run.get("seeds")
        if not isinstance(seeds, list) or not seeds or not all(
            isinstance(seed, int) for seed in seeds
        ):
            raise ValueError("run.seeds must be a non-empty integer list")


def load_experiment_protocol(path: str | Path) -> ExperimentProtocol:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("experiment configuration must be a mapping")
    protocol = ExperimentProtocol(
        experiment_id=raw["experiment_id"],
        status=raw["status"],
        dataset=raw["dataset"],
        task=raw["task"],
        input=raw["input"],
        model=raw.get("model"),
        evaluation=raw["evaluation"],
        calibration=raw.get("calibration", {}),
        training=raw.get("training", {}),
        folds=raw["folds"],
        run=raw["run"],
        config_path=config_path,
        config_hash=_canonical_hash(raw),
    )
    protocol.validate()
    return protocol
