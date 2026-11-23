"""E1.5a trainer using exact frozen-prefix tokens and trainable DINOv2 suffix."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from physbelief.experiments.protocols import ExperimentProtocol
from physbelief.models.visual import AdaptedTemporalGRUGaussian
from physbelief.vision.adaptation import DinoV2AdaptationTail
from physbelief.vision.prefix_cache import DinoPrefixStore

from .e1_adapted import E1AdaptedTrainer
from .prefix_forecast import PrefixForecastDataset


class E1PrefixAdaptedTrainer(E1AdaptedTrainer):
    def __init__(
        self,
        project_root: str | Path,
        raw_data_root: str | Path,
        protocol: ExperimentProtocol,
        *,
        device: str = "cuda",
        data_source=None,
    ) -> None:
        super().__init__(
            project_root, raw_data_root, protocol, device=device, data_source=data_source
        )
        cache_root = Path(protocol.input["prefix_token_cache"])
        if not cache_root.is_absolute():
            cache_root = self.project_root / cache_root
        self.prefix_store = DinoPrefixStore(cache_root)
        if self.prefix_store.metadata["weights_sha256"] != self.dino_config.weights_sha256:
            raise RuntimeError("prefix cache and E1.5a encoder weights do not match")
        if int(self.prefix_store.metadata["remaining_trainable_blocks"]) != int(
            self.model_config["trainable_final_blocks"]
        ):
            raise RuntimeError("prefix cache does not match the trainable block count")

    def _model(self) -> AdaptedTemporalGRUGaussian:
        config = self.model_config
        tail = DinoV2AdaptationTail(
            self.dino_config,
            prefix_blocks=int(self.prefix_store.metadata["prefix_blocks"]),
        )
        return AdaptedTemporalGRUGaussian(
            tail,
            int(config["feature_dimension"]),
            int(config["hidden_dimension"]),
            int(config["layers"]),
            dropout=float(config["dropout"]),
            head_hidden_dimension=int(config["head_hidden_dimension"]),
            minimum_scale=float(self.protocol.model["minimum_standardized_scale"]),
        ).to(self.device)

    def _dataset(
        self, table: pa.Table, *, sample_limit: int | None
    ) -> PrefixForecastDataset:
        return PrefixForecastDataset(self.prefix_store, table, sample_limit=sample_limit)

    @property
    def adaptation_input_mode(self) -> str:
        return "frozen_dinov2_prefix10_tokens_float32"

    @property
    def adaptation_source_fingerprint(self) -> str:
        return self.prefix_store.metadata["weights_sha256"]
