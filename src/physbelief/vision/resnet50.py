"""Pinned TorchVision ResNet-50 ImageNet-1K V2 frame encoder."""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .base import EncoderMetadata, FrameFeatureEncoder
from .dinov2 import sha256_file


@dataclass(frozen=True)
class ResNet50Config:
    source_repository: str
    source_revision: str
    weights_source: str
    weights_path: Path
    weights_sha256: str
    device: str = "cuda"
    batch_autocast: bool = False
    preprocess_workers: int = 1

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], project_root: Path
    ) -> ResNet50Config:
        path = Path(value["weights_path"])
        weights_path = path if path.is_absolute() else (project_root / path).resolve()
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            weights_source=str(value["weights_source"]),
            weights_path=weights_path,
            weights_sha256=str(value["weights_sha256"]),
            device=str(value.get("device", "cuda")),
            batch_autocast=bool(value.get("batch_autocast", False)),
            preprocess_workers=int(value.get("preprocess_workers", 1)),
        )


class ResNet50ImageNetV2Encoder(FrameFeatureEncoder):
    """Official ResNet-50 V2 global-average-pooled feature (2048 dimensions)."""

    def __init__(self, config: ResNet50Config) -> None:
        if config.preprocess_workers <= 0:
            raise ValueError("preprocess_workers must be positive")
        try:
            import torch
            import torchvision
            from torchvision.models import ResNet50_Weights, resnet50
        except ModuleNotFoundError as error:
            raise RuntimeError("ResNet-50 encoding requires torch and torchvision") from error
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"ResNet-50 weights are missing: {config.weights_path}")
        actual = sha256_file(config.weights_path)
        if actual != config.weights_sha256:
            raise RuntimeError(
                f"ResNet-50 weight checksum mismatch: {actual} != {config.weights_sha256}"
            )
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("ResNet-50 config requests CUDA, but CUDA is unavailable")
        expected_revision = f"torchvision-{torchvision.__version__.split('+')[0]}"
        if config.source_revision != expected_revision:
            raise RuntimeError(
                f"TorchVision runtime {expected_revision} != pinned {config.source_revision}"
            )

        self.config = config
        self._torch = torch
        self._torchvision = torchvision
        self._device = torch.device(config.device)
        self._transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
        model = resnet50(weights=None)
        state = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.fc = torch.nn.Identity()
        model.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._model = model

    @property
    def runtime_metadata(self) -> Mapping[str, Any]:
        return {
            "torch": self._torch.__version__,
            "torchvision": self._torchvision.__version__,
            "cuda_runtime": self._torch.version.cuda,
            "device": str(self._device),
            "device_name": (
                self._torch.cuda.get_device_name(self._device)
                if self._device.type == "cuda"
                else platform.processor()
            ),
            "autocast": self.config.batch_autocast and self._device.type == "cuda",
            "preprocess_workers": self.config.preprocess_workers,
            "model_training": self._model.training,
            "trainable_backbone_parameters": sum(
                parameter.numel()
                for parameter in self._model.parameters()
                if parameter.requires_grad
            ),
        }

    @property
    def metadata(self) -> EncoderMetadata:
        return EncoderMetadata(
            encoder_name="torchvision_resnet50_imagenet1k_v2",
            encoder_version="torchvision-resnet50-imagenet1k-v2-gap-v1",
            feature_strategy="final_global_average_pool_before_fc",
            feature_dim=2048,
            source_repository=self.config.source_repository,
            source_revision=self.config.source_revision,
            weights_source=self.config.weights_source,
            weights_sha256=self.config.weights_sha256,
            preprocessing_version="torchvision-resnet50-imagenet1k-v2-v1",
            preprocessing={
                "color_space": "RGB",
                "resize_shorter_edge": 232,
                "resize_interpolation": "bilinear",
                "center_crop": 224,
                "antialias": True,
                "scale": "uint8_to_float32_div_255",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "output": "avgpool_flatten_before_fc",
            },
        )

    def _preprocess(self, image: np.ndarray):
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError("ResNet-50 input must be an RGB uint8 image")
        return self._transform(Image.fromarray(array, mode="RGB"))

    def encode(self, rgb_images: Sequence[np.ndarray]) -> np.ndarray:
        if not rgb_images:
            return np.empty((0, 2048), dtype=np.float32)
        if self.config.preprocess_workers > 1:
            with ThreadPoolExecutor(self.config.preprocess_workers) as executor:
                prepared = list(executor.map(self._preprocess, rgb_images))
        else:
            prepared = [self._preprocess(image) for image in rgb_images]
        tensor = self._torch.stack(prepared).to(self._device)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type, dtype=self._torch.float16, enabled=enabled
        ):
            features = self._model(tensor)
        output = features.detach().float().cpu().numpy()
        if output.shape != (len(rgb_images), 2048):
            raise RuntimeError(f"unexpected ResNet-50 output shape: {output.shape}")
        if not np.isfinite(output).all():
            raise RuntimeError("ResNet-50 produced non-finite features")
        return output
