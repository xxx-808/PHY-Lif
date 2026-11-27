"""Tests for the read-only head-budget diagnostic script (no torch or private data)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_head_budget.py"
spec = importlib.util.spec_from_file_location("diagnose_head_budget", SCRIPT)
diagnose = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = diagnose  # dataclasses resolve annotations via sys.modules
spec.loader.exec_module(diagnose)


def test_curve_diagnostics_detects_binding_budget():
    improving = diagnose.curve_diagnostics(np.linspace(10.0, 5.0, 25), 25, 25)
    assert improving["best_at_cap"] and improving["ran_to_cap"]
    assert improving["relative_gain_last_window"] > 0
    assert improving["final_window_relative_slope_per_epoch"] < 0

    plateau = [10.0, 6.0, 5.0] + [5.5] * 6
    stopped = diagnose.curve_diagnostics(plateau, 3, 25)
    assert not stopped["best_at_cap"] and not stopped["ran_to_cap"]
    assert stopped["relative_gain_last_window"] == 0
    assert stopped["relative_gain_total"] == pytest.approx(0.5)

    short = diagnose.curve_diagnostics([3.0, 2.0], 2, 25)
    assert math.isnan(short["relative_gain_last_window"])
    with pytest.raises(ValueError):
        diagnose.curve_diagnostics([1.0, np.nan], 1, 25)


def test_streaming_moments_match_numpy():
    rng = np.random.default_rng(0)
    values = rng.normal(5.0, [0.1, 1.0, 30.0], size=(10_001, 3))
    values[:, 2] += 1e6  # large offset: chunked merge must avoid cancellation
    moments = diagnose.StreamingMoments(3)
    for start in range(0, len(values), 997):
        moments.update(values[start:start + 997])
    summary = moments.summary()
    std = values.std(axis=0)
    assert summary["rows"] == len(values)
    assert summary["per_dim_std_min"] == pytest.approx(std.min(), rel=1e-9)
    assert summary["per_dim_std_max"] == pytest.approx(std.max(), rel=1e-9)
    expected_norm = np.linalg.norm(values, axis=1).mean()
    assert summary["l2_norm_mean"] == pytest.approx(expected_norm, rel=1e-12)
    assert summary["rms_value"] == pytest.approx(np.sqrt(np.mean(values**2)), rel=1e-9)

    constant = diagnose.StreamingMoments(2)
    constant.update(np.column_stack([np.ones(10), np.arange(10.0)]))
    assert constant.summary()["degenerate_dims"] == 1


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(value) if path.suffix == ".yaml" else json.dumps(value)
    path.write_text(text)


def _fake_project(root: Path) -> None:
    training = {"batch_size": {"static_rgb": 2048, "time_only": 4096}, "max_epochs": 25,
                "learning_rate": {"static_rgb": 1e-3, "time_only": 1e-3}}
    _write(root / "configs/features/e2_frozen_e1_registry.yaml", {
        "dinov2": {"reader": "frame", "dimension": 4,
                   "e1_config": "configs/experiments/e1.yaml", "cache": "c1"},
        "slowfast_r50": {"reader": "clip", "dimension": 4,
                         "e1_config": "configs/experiments/e1_slowfast.yaml", "cache": "c2"},
    })
    _write(root / "configs/experiments/e1.yaml",
           {"training": training, "run": {"seeds": [0], "artifact_root": "a/e1"}})
    _write(root / "configs/experiments/e1_slowfast.yaml", {
        "training": {"batch_size": {"video_pooled": 512}, "learning_rate": {"video_pooled": 3e-4},
                     "max_epochs": 25},
        "run": {"seeds": [0], "artifact_root": "a/sf"}})
    _write(root / "configs/experiments/e2_formal.yaml", {
        "training": {"batch_size": 512, "learning_rate": 3e-4, "max_epochs": 25},
        "run": {"seeds": [0], "artifact_root": "a/e2"}})
    fold = "dev_fold_00"
    # E2 time-only records train_rows, which E1 time-only steps are derived from.
    e2 = root / "a/e2/models/time_only" / fold / "seed_0"
    _write(e2 / "result.json", {"best_epoch": 2, "optimizer_steps": 60, "train_rows": 8192,
                                "stop_reason": "early_stopping_patience_exhausted"})
    e2_scores = (16.0, 15.0, 15.5, 15.6, 15.7, 15.8, 15.9)
    _write(e2 / "training_history.json", {"epochs": [
        {"validation_episode_macro_energy_score": v} for v in e2_scores]})
    _write(e2 / "frozen_protocol.json", {"training": {"batch_size": 4096, "learning_rate": 1e-3,
                                                      "max_epochs": 25}})
    e1_static = root / "a/e1/models/static_rgb" / fold / "seed_0"
    _write(e1_static / "result.json", {"best_epoch": 25, "optimizer_steps": 100,
                                       "stop_reason": "maximum_epochs_completed"})
    _write(e1_static / "training_history.json",
           {"epochs": [{"validation": {"crps": 5.0 - 0.01 * i}} for i in range(25)]})
    e1_time = root / "a/e1/models/time_only" / fold / "seed_0"
    _write(e1_time / "result.json", {"best_epoch": 1})
    _write(e1_time / "training_history.json", {"epochs": [{"crps": 4.8}, {"crps": 4.9}]})


def test_collect_and_summarize_runs_on_fake_artifacts(tmp_path):
    _fake_project(tmp_path)
    runs, curves, missing = diagnose.collect_runs(tmp_path)
    by_key = {(r.experiment, r.model): r for r in runs.itertuples()}
    assert set(by_key) == {("e2", "time_only"), ("e1", "dinov2"), ("e1", "time_only")}
    assert by_key[("e1", "dinov2")].best_at_cap and by_key[("e1", "dinov2")].batch_size == 2048
    assert by_key[("e1", "time_only")].optimizer_steps == 2 * 2  # 2 epochs x ceil(8192/4096)
    assert by_key[("e2", "time_only")].batch_size == 4096  # from the Run's frozen protocol
    # Missing Runs are reported, never silently ignored.
    missing_keys = {(m["experiment"], m["model"]) for m in missing}
    assert missing_keys >= {("e1", "slowfast_r50"), ("e2", "dinov2")}

    summary = diagnose.summarize_runs(runs)
    row = summary[(summary.experiment == "e1") & (summary.model == "dinov2")].iloc[0]
    assert row.group == "image" and row.fraction_best_at_cap == 1.0
    assert row.median_lr_times_steps == pytest.approx(0.1)
    table = diagnose.median_normalized_curves(curves, 25)
    first = table[(table.model == "dinov2") & (table.epoch == 1)].iloc[0]
    assert first.median_relative_to_epoch1 == 1.0


def test_main_refuses_existing_output_and_writes_report(tmp_path):
    _fake_project(tmp_path)
    (tmp_path / "out_existing").mkdir()
    with pytest.raises(FileExistsError):
        diagnose.main(["--project-root", str(tmp_path), "--output", "out_existing",
                       "--skip-features"])
    diagnose.main(["--project-root", str(tmp_path), "--output", "out", "--skip-features"])
    written = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"report.md", "run_budget.csv", "model_budget_summary.csv",
            "median_learning_curves.csv", "missing_runs.json"} <= written
