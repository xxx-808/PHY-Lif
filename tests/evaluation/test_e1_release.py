from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from physbelief.evaluation.e1_release import (
    exact_two_sided_sign_pvalue,
    participant_cluster_interval,
)
from physbelief.evaluation.prediction_index import FrozenPredictionIndex, sha256_file


def test_participant_statistics_are_deterministic() -> None:
    values = np.asarray([-0.5, -0.4, -0.3, -0.2, -0.1, -0.6, -0.7])
    first = participant_cluster_interval(
        values, replicates=1_000, confidence=0.95, seed=17
    )
    second = participant_cluster_interval(
        values, replicates=1_000, confidence=0.95, seed=17
    )

    assert first == second
    assert first[0] < values.mean() < first[1]
    assert exact_two_sided_sign_pvalue(values) == 0.015625
    assert exact_two_sided_sign_pvalue(np.zeros(7)) == 1.0


def test_frozen_prediction_index_reads_verified_artifact(tmp_path: Path) -> None:
    prediction_path = tmp_path / "prediction.parquet"
    pq.write_table(
        pa.table({"sample_id": ["sample-1"], "location_N": [1.0]}),
        prediction_path,
    )
    index_path = tmp_path / "prediction_index.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "model_name": "example",
                    "fold_id": "dev_fold_00",
                    "participant": "p_001",
                    "seed": 0,
                    "variant": "raw",
                    "distribution": "gaussian",
                    "path": prediction_path.name,
                    "sha256": sha256_file(prediction_path),
                    "rows": 1,
                    "recommended_for_reuse": True,
                }
            ]
        ),
        index_path,
    )

    index = FrozenPredictionIndex.load(tmp_path, index_path)
    rows = index.select("example")
    prediction = index.read("example", fold_id="dev_fold_00", seed=0)

    assert len(rows) == 1
    assert prediction["sample_id"].to_pylist() == ["sample-1"]
