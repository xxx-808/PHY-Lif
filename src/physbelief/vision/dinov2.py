"""Pinned DINOv2 ViT-S/14 global CLS encoder.

PyTorch is imported lazily so cache validation and the rest of PhysBelief do
not require the optional vision environment.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .base import EncoderMetadata, FrameFeatureEncoder


def preprocess_dinov2_image(
    image: np.ndarray, *, resize_shorter_edge: int = 256, crop_size: int = 224
) -> np.ndarray:
    """Apply the pinned E1.2 RGB preprocessing without detaching model gradients."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("DINOv2 input must be an RGB uint8 image")
    pil = Image.fromarray(array, mode="RGB")
    width, height = pil.size
    shorter = min(width, height)
    scale = resize_shorter_edge / shorter
    resized = (round(width * scale), round(height * scale))
    pil = pil.resize(resized, resample=Image.Resampling.BICUBIC)
    left = (pil.width - crop_size) // 2
    top = (pil.height - crop_size) // 2
    pil = pil.crop((left, top, left + crop_size, top + crop_size))
    values = np.asarray(pil, dtype=np.float32) / 255.0
    values = values.transpose(2, 0, 1)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return (values - mean) / std


@dataclass(frozen=True)
class DinoV2Config:
    source_repository: str
    source_revision: str
    source_dir: Path
    weights_source: str
    weights_path: Path
    weights_sha256: str
    device: str = "cuda"
    resize_shorter_edge: int = 256
    crop_size: int = 224
    batch_autocast: bool = True
    preprocess_workers: int = 1

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], project_root: Path) -> DinoV2Config:
        def resolve(key: str) -> Path:
            path = Path(value[key])
            return path if path.is_absolute() else (project_root / path).resolve()

        return cls(
            source_repository=value["source_repository"],
            source_revision=value["source_revision"],
            source_dir=resolve("source_dir"),
            weights_source=value["weights_source"],
            weights_path=resolve("weights_path"),
            weights_sha256=value["weights_sha256"],
            device=value.get("device", "cuda"),
            resize_shorter_edge=int(value.get("resize_shorter_edge", 256)),
            crop_size=int(value.get("crop_size", 224)),
            batch_autocast=bool(value.get("batch_autocast", True)),
            preprocess_workers=int(value.get("preprocess_workers", 1)),
        )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_dinov2_assets(config: DinoV2Config) -> dict[str, Any]:
    """Explicitly acquire the pinned source and weights; never called by build."""
    if not config.source_dir.exists():
        config.source_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                config.source_repository,
                str(config.source_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--detach", config.source_revision],
            cwd=config.source_dir,
            check=True,
        )
    source_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=config.source_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_revision != config.source_revision:
        raise RuntimeError(
            f"existing DINOv2 checkout is {source_revision}, expected "
            f"{config.source_revision}"
        )

    config.weights_path.parent.mkdir(parents=True, exist_ok=True)
    if not config.weights_path.exists():
        temporary = config.weights_path.with_suffix(config.weights_path.suffix + ".tmp")
        try:
            urllib.request.urlretrieve(config.weights_source, temporary)
            actual = sha256_file(temporary)
            if actual != config.weights_sha256:
                raise RuntimeError(
                    f"downloaded DINOv2 checksum {actual} != {config.weights_sha256}"
                )
            temporary.replace(config.weights_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    actual_weights = sha256_file(config.weights_path)
    if actual_weights != config.weights_sha256:
        raise RuntimeError(
            f"existing DINOv2 checksum {actual_weights} != {config.weights_sha256}"
        )
    return {
        "source_revision": source_revision,
        "weights_path": str(config.weights_path),
        "weights_bytes": config.weights_path.stat().st_size,
        "weights_sha256": actual_weights,
    }


class DinoV2SmallGlobalEncoder(FrameFeatureEncoder):
    """Official DINOv2 ViT-S/14 normalized CLS feature (384 dimensions)."""

    def __init__(self, config: DinoV2Config) -> None:
        self.config = config
        if config.preprocess_workers <= 0:
            raise ValueError("preprocess_workers must be positive")
        try:
            import torch
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "DINOv2 encoding needs the optional PyTorch vision environment"
            ) from error

        if not config.source_dir.is_dir():
            raise FileNotFoundError(f"DINOv2 source checkout is missing: {config.source_dir}")
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"DINOv2 weights are missing: {config.weights_path}")
        actual_weights = sha256_file(config.weights_path)
        if actual_weights != config.weights_sha256:
            raise RuntimeError(
                f"DINOv2 weight checksum mismatch: {actual_weights} != "
                f"{config.weights_sha256}"
            )
        source_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.source_dir,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if source_revision != config.source_revision:
            raise RuntimeError(
                f"DINOv2 source revision mismatch: {source_revision} != "
                f"{config.source_revision}"
            )
        source_status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=config.source_dir,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if source_status:
            raise RuntimeError("DINOv2 source checkout has uncommitted changes")
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("DINOv2 config requests CUDA, but CUDA is unavailable")

        self._torch = torch
        self._device = torch.device(config.device)
        model = torch.hub.load(
            str(config.source_dir),
            "dinov2_vits14",
            source="local",
            pretrained=False,
        )
        try:
            state = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(config.weights_path, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._model = model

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
            "preprocess_workers": self.config.preprocess_workers,
        }

    @property
    def metadata(self) -> EncoderMetadata:
        return EncoderMetadata(
            encoder_name="dinov2_vits14",
            encoder_version="dinov2-vits14-lvd142m-global-cls-v1",
            feature_strategy="global_normalized_cls_token",
            feature_dim=384,
            source_repository=self.config.source_repository,
            source_revision=self.config.source_revision,
            weights_source=self.config.weights_source,
            weights_sha256=self.config.weights_sha256,
            preprocessing_version="dinov2-eval-256-center224-imagenet-v1",
            preprocessing={
                "color_space": "RGB",
                "resize_shorter_edge": self.config.resize_shorter_edge,
                "resize_interpolation": "bicubic",
                "center_crop": self.config.crop_size,
                "scale": "uint8_to_float32_div_255",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "output": "x_norm_clstoken",
            },
        )

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        return preprocess_dinov2_image(
            image,
            resize_shorter_edge=self.config.resize_shorter_edge,
            crop_size=self.config.crop_size,
        )

    def encode(self, rgb_images: Sequence[np.ndarray]) -> np.ndarray:
        if not rgb_images:
            return np.empty((0, self.metadata.feature_dim), dtype=np.float32)
        if self.config.preprocess_workers > 1:
            with ThreadPoolExecutor(
                max_workers=self.config.preprocess_workers
            ) as executor:
                prepared = list(executor.map(self._preprocess, rgb_images))
        else:
            prepared = [self._preprocess(image) for image in rgb_images]
        batch = np.stack(prepared)
        tensor = self._torch.from_numpy(batch).to(self._device)
        device_type = self._device.type
        autocast_enabled = self.config.batch_autocast and device_type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=device_type, enabled=autocast_enabled
        ):
            features = self._model(tensor)
        output = features.detach().float().cpu().numpy()
        if output.shape != (len(rgb_images), self.metadata.feature_dim):
            raise RuntimeError(f"unexpected DINOv2 output shape: {output.shape}")
        if not np.isfinite(output).all():
            raise RuntimeError("DINOv2 produced non-finite features")
        return output
