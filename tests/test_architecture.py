from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from physbelief.datasets import EgoPressureAdapter
from physbelief.evaluation import (
    EvaluationResult,
    ProbabilisticRegressionEvaluator,
    aggregate_results,
)
from physbelief.experiments import build_run_record, load_experiment_protocol
from physbelief.models import NormalDistribution
from physbelief.tasks import FixedTargetRevisionTask, FutureMeanLoadTask
from physbelief.training import FoldTrainingPlan, assert_single_fold

ROOT = Path(__file__).resolve().parents[1]


class ExperimentProtocolTests(unittest.TestCase):
    def test_all_e1_to_e6_protocols_load_and_reuse_predictions(self):
        protocols = {
            experiment: load_experiment_protocol(
                ROOT / "configs" / "experiments" / f"{experiment.lower()}.yaml"
            )
            for experiment in (f"E{index}" for index in range(1, 7))
        }
        self.assertEqual(protocols["E2"].prediction_source, "E1")
        self.assertEqual(protocols["E6"].prediction_source, "E1")
        self.assertEqual(protocols["E3"].input["manifest"], "revision_observations")
        self.assertEqual(protocols["E4"].input["manifest"], "revision_observations")
        self.assertTrue(protocols["E5"].status.startswith("deferred"))

    def test_run_record_contains_reproducibility_and_prediction_contract(self):
        protocol = load_experiment_protocol(ROOT / "configs/experiments/e1.yaml")
        with patch.dict(os.environ, {"PHYSBELIEF_CODE_VERSION": "test-code-version"}):
            record = build_run_record(
                protocol,
                project_root=ROOT,
                fold_id="dev_fold_00",
                model_configuration={"family": "test-only"},
                seed=0,
                run_id="test-run",
            )
        self.assertEqual(record.code_version, "test-code-version")
        self.assertEqual(record.participant_fold, "dev_fold_00")
        self.assertEqual(
            record.prediction_provenance["required_fields"],
            ["source_id", "fold_id", "model_fold_id", "model_id"],
        )
        self.assertEqual(
            record.reproducibility["schema_version"],
            "physbelief-run-provenance-v2",
        )
        self.assertIn("snapshot_hash", record.reproducibility["source"])
        self.assertIn("lockfile_set_hash", record.reproducibility["dependencies"])
        self.assertEqual(record.reproducibility["randomness_and_precision"]["seed"], 0)


class TaskContractTests(unittest.TestCase):
    def test_future_mean_load_contract(self):
        row = {
            "target_type": "future_mean_load",
            "history_start_frame": 10,
            "history_end_frame": 25,
            "cutoff_frame": 25,
            "target_start_frame": 26,
            "target_end_frame": 34,
        }
        FutureMeanLoadTask().validate_row(row)
        row["history_end_frame"] = 26
        with self.assertRaises(ValueError):
            FutureMeanLoadTask().validate_row(row)

    def test_e4_no_new_keeps_observation_and_decision_times_distinct(self):
        row = {
            "task": "E4",
            "condition": "no_new",
            "history_start_frame": 10,
            "history_end_frame": 25,
            "observation_cutoff_frame": 25,
            "decision_frame": 29,
            "observation_age_frames": 4,
            "target_start_frame": 34,
            "target_end_frame": 42,
            "decision_to_target_start_frames": 5,
            "decision_to_target_end_frames": 13,
            "observation_to_target_start_frames": 9,
            "observation_to_target_end_frames": 17,
        }
        FixedTargetRevisionTask("E4").validate_row(row)
        row["observation_to_target_start_frames"] = 5
        with self.assertRaises(ValueError):
            FixedTargetRevisionTask("E4").validate_row(row)


class DistributionAndEvaluationTests(unittest.TestCase):
    def test_normal_distribution_and_shared_evaluator(self):
        predictions = NormalDistribution(location=[1.0, 3.0], scale=[1.0, 2.0])
        result = ProbabilisticRegressionEvaluator().evaluate(predictions, [2.0, 1.0])
        self.assertEqual(result.count, 2)
        self.assertAlmostEqual(result.metrics["mae"], 1.5)
        self.assertAlmostEqual(result.metrics["rmse"], np.sqrt(2.5))
        self.assertGreater(result.metrics["mean_nll"], 0.0)

    def test_invalid_distribution_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            NormalDistribution(location=[0.0], scale=[0.0])

    def test_fold_metrics_are_aggregated_in_evaluation_layer(self):
        aggregate = aggregate_results(
            {
                "dev_fold_00": EvaluationResult(10, {"mae": 1.0}),
                "dev_fold_01": EvaluationResult(20, {"mae": 3.0}),
            }
        )
        self.assertEqual(aggregate["mae"].folds, 2)
        self.assertAlmostEqual(aggregate["mae"].mean, 2.0)
        self.assertAlmostEqual(aggregate["mae"].standard_error, 1.0)


class FoldTrainingContractTests(unittest.TestCase):
    def test_fold_plan_and_table_reject_mixed_folds(self):
        plan = FoldTrainingPlan("dev_fold_00", seed=0)
        table = pa.table({"fold_id": [plan.fold_id, plan.fold_id]})
        assert_single_fold(table, plan.fold_id)
        mixed = pa.table({"fold_id": ["dev_fold_00", "dev_fold_01"]})
        with self.assertRaises(ValueError):
            assert_single_fold(mixed, plan.fold_id)


class _FakeFold:
    def forecast_samples(self, split: str) -> pa.Table:
        return pa.table({"fold_id": ["dev_fold_00"], "split": [split]})


class _FakeStage0Dataset:
    def __init__(self) -> None:
        self.loaded_row = None

    def for_fold(self, fold_id: str) -> _FakeFold:
        if fold_id != "dev_fold_00":
            raise ValueError("wrong fold")
        return _FakeFold()

    def load_rgb_history(self, row):
        self.loaded_row = row
        return [np.zeros((2, 2, 3), dtype=np.uint8)]


class DatasetAdapterTests(unittest.TestCase):
    def test_egopressure_adapter_wraps_stage0_authorization(self):
        stage0 = _FakeStage0Dataset()
        adapter = EgoPressureAdapter(".", "../Phy-data", stage0_dataset=stage0)
        rows = adapter.rows("dev_fold_00", "train", "forecast")
        self.assertEqual(rows["fold_id"].to_pylist(), ["dev_fold_00"])
        row = {
            "sample_id": "sample",
            "participant": "p_001",
            "sequence": "sequence",
            "fold_id": "dev_fold_00",
            "split": "train",
            "history_start_frame": 10,
            "history_end_frame": 25,
            "cutoff_frame": 25,
            "target_start_frame": 26,
        }
        observation = adapter.load_observation(row)
        self.assertEqual(observation.observation_cutoff_frame, 25)
        self.assertIsNotNone(stage0.loaded_row)


if __name__ == "__main__":
    unittest.main()
