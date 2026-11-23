"""EgoPressure adapter backed by the backward-compatible Stage 0 reader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa

from physbelief.data.dataset import Stage0Dataset, resolve_rgb_history_bounds
from physbelief.data.load_labels import CONVERSION_VERSION

from .base import AuthorizedObservation, DatasetAdapter, MeasurementSemantics


EGOPRESSURE_OFFICIAL_REVISION = "cea37de99be44078f0e4b9796fd6f614d9110dc2"


class EgoPressureAdapter(DatasetAdapter):
    """Read EgoPressure manifests and enforce Stage 0 RGB permissions."""

    _MANIFEST_METHODS = {
        "forecast": "forecast_samples",
        "revision_chains": "revision_chains",
        "revision_observations": "revision_observations",
    }

    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        *,
        source_revision: str = EGOPRESSURE_OFFICIAL_REVISION,
        stage0_dataset: Stage0Dataset | None = None,
    ) -> None:
        self.stage0 = stage0_dataset or Stage0Dataset(project_root, raw_data_root)
        self._source_revision = source_revision

    @property
    def dataset_name(self) -> str:
        return "EgoPressure"

    @property
    def dataset_version(self) -> str:
        return self._source_revision

    @property
    def measurement(self) -> MeasurementSemantics:
        return MeasurementSemantics(
            target_name="aggregate_normal_load",
            unit="published_N",
            source_field="force",
            conversion_version=CONVERSION_VERSION,
            description="sum of the 105x185 raw Sensel counts divided by 1736",
        )

    def rows(self, fold_id: str, split: str, manifest: str) -> pa.Table:
        try:
            method_name = self._MANIFEST_METHODS[manifest]
        except KeyError as error:
            raise ValueError(
                f"unsupported manifest {manifest!r}; expected "
                f"{sorted(self._MANIFEST_METHODS)}"
            ) from error
        fold = self.stage0.for_fold(fold_id)
        return getattr(fold, method_name)(split)

    def load_observation(self, row: Mapping[str, Any]) -> AuthorizedObservation:
        sample = dict(row)
        _, _, cutoff, decision = resolve_rgb_history_bounds(sample)
        source_id = sample.get("sample_id") or sample.get("observation_id")
        if not source_id:
            raise KeyError("sample needs sample_id or observation_id")
        frames = tuple(self.stage0.load_rgb_history(sample))
        return AuthorizedObservation(
            source_id=source_id,
            participant=sample["participant"],
            sequence=sample["sequence"],
            fold_id=sample["fold_id"],
            split=sample["split"],
            observation_cutoff_frame=cutoff,
            decision_frame=decision,
            target_start_frame=int(sample["target_start_frame"]),
            rgb_history=frames,
        )
