"""Reuse E1 cache datasets and causal time features with separate E2 supervision."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from physbelief.data.common import stable_id
from physbelief.training.e1_baselines import E1BaselineTrainer
from physbelief.training.forecast_data import (
    CutoffClipFeatureStore,
    ForecastFeatureDataset,
    FrameFeatureStore,
)


def registry(root, protocol):
    return yaml.safe_load((Path(root) / protocol.input["model_registry"]).read_text())


def feature_store(root, entry):
    reader = FrameFeatureStore if entry["reader"] == "frame" else CutoffClipFeatureStore
    store = reader(Path(root) / entry["cache"])
    if store.feature_dim != entry["dimension"]:
        raise ValueError("registered E1 feature dimension mismatch")
    return store


def time_feature_provider(root, protocol):
    # Invoke the existing E1 implementation, including first-frame elapsed time
    # and Train-only normalization. Never pass trajectory labels as features.
    time_config = protocol.model["time_only"]
    compatible = replace(protocol, model={"baselines": {"time_only": time_config}},
                         evaluation={**protocol.evaluation, "intervals": [0.5, 0.8, 0.9]})
    return E1BaselineTrainer(root, root, compatible, device="cpu")


class TrajectoryFeatureDataset:
    def __init__(self, table, target_store, *, store=None, reader="clip", time_features=None):
        self.table = table
        self.rows = table.to_pylist()
        self.sample_keys = [stable_id("e2-trajectory-v1", r["participant"], r["sequence"], r["cutoff_frame"])
                            for r in self.rows]
        self.targets = target_store.join(table)
        if len({r["fold_id"] for r in self.rows}) != 1 or len({r["split"] for r in self.rows}) != 1:
            raise ValueError("trajectory dataset must have one fold and one role")
        if time_features is None:
            self.features = ForecastFeatureDataset(table, store,
                mode="static_rgb" if reader == "frame" else "video_pooled")
        else:
            self.features = np.asarray(time_features, dtype=np.float32)
            if self.features.shape != (len(self.rows), 8) or not np.isfinite(self.features).all():
                raise ValueError("time features must be finite [N,8]")
        self.time_only = time_features is not None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        features = self.features[index] if self.time_only else self.features[index][0][0]
        return features, self.targets[index].astype(np.float32), index


def inherited_training(root, entry, protocol, model):
    """Keep the task-matched E1 optimization budget, with only the new loss/ES selector."""
    if model == "time_only":
        original = yaml.safe_load((Path(root) / "configs/experiments/e1.yaml").read_text())
        settings = dict(original["training"])
        mode = "time_only"
    else:
        original = yaml.safe_load((Path(root) / entry["e1_config"]).read_text())
        settings = dict(original["training"])
        mode = "static_rgb" if entry["reader"] == "frame" else "video_pooled"
    for key in ("batch_size", "learning_rate"):
        if isinstance(settings[key], dict):
            settings[key] = settings[key][mode]
    # Some older baseline configurations keep global optimizer options outside the per-model map.
    merged = {**protocol.training, **settings}
    merged["loss"] = protocol.training["loss"]
    merged["checkpoint_metric"] = protocol.training["checkpoint_metric"]
    merged["precision_mode"] = protocol.training.get("precision_mode", "amp_fp16")
    merged["numerical_precision"] = protocol.training["numerical_precision"]
    return merged
