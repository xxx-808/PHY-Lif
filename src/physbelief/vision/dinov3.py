"""Pinned official DINOv3 ViT-S/16 global CLS encoder.

The checkpoint is license gated. Architecture inspection is separated from
pretrained construction, which refuses to fall back to random weights.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .base import EncoderMetadata, FrameFeatureEncoder


class DinoV3CheckpointUnavailableError(RuntimeError):
    """An authorized, hash-pinned official checkpoint is absent."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _dinov3_lvd_transform(resize_size: int):
    try:
        import torch
        from torchvision.transforms import v2
    except ModuleNotFoundError as error:
        raise RuntimeError("DINOv3 preprocessing needs torch and torchvision") from error
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((resize_size, resize_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def preprocess_dinov3_lvd_image(image: np.ndarray, *, resize_size: int = 256) -> np.ndarray:
    """Apply the official LVD-1689M README transform without a center crop."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("DINOv3 input must be an RGB uint8 image")
    # Stage 0 decoders may return read-only views; ToImage needs writable storage.
    array = np.array(array, copy=True, order="C")
    return _dinov3_lvd_transform(resize_size)(array).cpu().numpy()


@dataclass(frozen=True)
class DinoV3Config:
    source_repository: str
    source_revision: str
    source_dir: Path
    weights_source: str
    weights_path: Path
    weights_sha256: str | None
    license_id: str = "DINOv3 License (2025-08-19)"
    device: str = "cuda"
    resize_size: int = 256
    batch_autocast: bool = True

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], project_root: Path) -> DinoV3Config:
        def resolve(key: str) -> Path:
            path = Path(value[key])
            return path if path.is_absolute() else (project_root / path).resolve()

        declared_hash = value.get("weights_sha256")
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            source_dir=resolve("source_dir"),
            weights_source=str(value["weights_source"]),
            weights_path=resolve("weights_path"),
            weights_sha256=str(declared_hash) if declared_hash else None,
            license_id=str(value.get("license_id", "DINOv3 License (2025-08-19)")),
            device=str(value.get("device", "cuda")),
            resize_size=int(value.get("resize_size", 256)),
            batch_autocast=bool(value.get("batch_autocast", True)),
        )


def verify_official_source(config: DinoV3Config) -> dict[str, Any]:
    if not config.source_dir.is_dir():
        raise FileNotFoundError(f"DINOv3 source checkout is missing: {config.source_dir}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=config.source_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    if revision != config.source_revision:
        raise RuntimeError(f"DINOv3 source revision mismatch: {revision} != {config.source_revision}")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=config.source_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    if status:
        raise RuntimeError("DINOv3 source checkout has tracked modifications")
    return {"source_revision": revision, "source_worktree_clean": True}


def _official_constructor(config: DinoV3Config):
    source_text = str(config.source_dir)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from dinov3.hub.backbones import dinov3_vits16

    return dinov3_vits16


def build_official_architecture_model(config: DinoV3Config):
    """Build the official untrained architecture for structural tests only."""
    verify_official_source(config)
    return _official_constructor(config)(pretrained=False)


def inspect_official_architecture(config: DinoV3Config) -> dict[str, Any]:
    """Instantiate only the official random architecture for structural audit."""
    verify_official_source(config)
    model = build_official_architecture_model(config)
    return {
        "variant": "dinov3_vits16",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "embed_dim": int(model.embed_dim),
        "patch_size": int(model.patch_size),
        "depth": int(model.n_blocks),
        "storage_token_count": int(model.n_storage_tokens),
        "feature_interface": "forward_features()['x_norm_clstoken']",
    }


class DinoV3SmallGlobalEncoder(FrameFeatureEncoder):
    """Official frozen DINOv3 ViT-S/16 normalized CLS feature."""

    def __init__(self, config: DinoV3Config) -> None:
        self.config = config
        verify_official_source(config)
        if not config.weights_sha256 or len(config.weights_sha256) != 64:
            raise DinoV3CheckpointUnavailableError(
                "official DINOv3 checkpoint SHA-256 is not registered; random weights are forbidden"
            )
        if not config.weights_path.is_file():
            raise DinoV3CheckpointUnavailableError(
                f"authorized official DINOv3 checkpoint is missing: {config.weights_path}"
            )
        actual_hash = sha256_file(config.weights_path)
        if actual_hash != config.weights_sha256:
            raise RuntimeError(
                f"DINOv3 checkpoint SHA-256 mismatch: {actual_hash} != {config.weights_sha256}"
            )
        try:
            import torch
        except ModuleNotFoundError as error:
            raise RuntimeError("DINOv3 encoding needs PyTorch") from error
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("DINOv3 config requests CUDA, but CUDA is unavailable")
        self._torch = torch
        self._device = torch.device(config.device)
        # The official backbone constructor performs strict=True state loading.
        model = _official_constructor(config)(
            pretrained=True,
            weights=str(config.weights_path),
        )
        model.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if sum(parameter.numel() for parameter in model.parameters()) != 21_601_152:
            raise RuntimeError("official DINOv3 ViT-S/16 parameter count changed")
        self._model = model

    @property
    def metadata(self) -> EncoderMetadata:
        assert self.config.weights_sha256 is not None
        return EncoderMetadata(
            encoder_name="dinov3_vits16",
            encoder_version="dinov3-vits16-lvd1689m-global-normalized-cls-v1",
            feature_strategy="official_forward_features_x_norm_clstoken",
            feature_dim=384,
            source_repository=self.config.source_repository,
            source_revision=self.config.source_revision,
            weights_source=self.config.weights_source,
            weights_sha256=self.config.weights_sha256,
            preprocessing_version="dinov3-lvd-square256-imagenet-v1",
            preprocessing={
                "color_space": "RGB",
                "resize": [self.config.resize_size, self.config.resize_size],
                "resize_interpolation": "torchvision_v2_default_bilinear",
                "antialias": True,
                "crop": None,
                "scale": "uint8_to_float32_div_255",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "output": "forward_features.x_norm_clstoken",
                "storage_tokens_excluded": True,
            },
        )

    @property
    def runtime_metadata(self) -> Mapping[str, Any]:
        return {
            "torch": self._torch.__version__,
            "cuda_runtime": self._torch.version.cuda,
            "device": str(self._device),
            "device_name": (
                self._torch.cuda.get_device_name(self._device)
                if self._device.type == "cuda"
                else platform.processor()
            ),
            "autocast": self.config.batch_autocast and self._device.type == "cuda",
        }

    def encode(self, rgb_images: Sequence[np.ndarray]) -> np.ndarray:
        if not rgb_images:
            return np.empty((0, 384), dtype=np.float32)
        values = np.stack(
            [
                preprocess_dinov3_lvd_image(image, resize_size=self.config.resize_size)
                for image in rgb_images
            ]
        )
        tensor = self._torch.from_numpy(values).to(self._device)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=self._torch.float16 if self._device.type == "cuda" else None,
            enabled=enabled,
        ):
            output = self._model.forward_features(tensor)["x_norm_clstoken"]
        array = output.float().cpu().numpy()
        if array.shape != (len(rgb_images), 384) or not np.isfinite(array).all():
            raise RuntimeError("DINOv3 produced invalid normalized CLS features")
        return array
