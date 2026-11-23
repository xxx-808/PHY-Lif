"""Pinned TorchVision R(2+1)D-18 Kinetics-400 V1 video encoder."""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class R2Plus1D18Config:
    source_repository: str
    source_revision: str
    weights_source: str
    weights_path: Path
    weights_sha256: str
    weights_enum: str = "R2Plus1D_18_Weights.KINETICS400_V1"
    device: str = "cuda"
    frames: int = 16
    batch_autocast: bool = False

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], project_root: Path
    ) -> R2Plus1D18Config:
        path = Path(value["weights_path"])
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            weights_source=str(value["weights_source"]),
            weights_path=path if path.is_absolute() else (project_root / path).resolve(),
            weights_sha256=str(value["weights_sha256"]),
            weights_enum=str(value.get("weights_enum", cls.weights_enum)),
            device=str(value.get("device", "cuda")),
            frames=int(value.get("frames", 16)),
            batch_autocast=bool(value.get("batch_autocast", False)),
        )


class R2Plus1D18VideoEncoder:
    """Frozen official R(2+1)D-18 with the 400-way classifier removed."""

    def __init__(self, config: R2Plus1D18Config) -> None:
        import torch
        import torchvision
        from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

        if config.frames != 16:
            raise ValueError("R(2+1)D-18 baseline requires exactly 16 frames")
        if config.weights_enum != "R2Plus1D_18_Weights.KINETICS400_V1":
            raise ValueError("only the registered KINETICS400_V1 weights are allowed")
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"R(2+1)D-18 weights are missing: {config.weights_path}")
        actual = _sha256(config.weights_path)
        if actual != config.weights_sha256:
            raise RuntimeError(
                f"R(2+1)D-18 weight checksum mismatch: {actual} != {config.weights_sha256}"
            )
        expected_revision = f"torchvision-{torchvision.__version__.split('+')[0]}"
        if config.source_revision != expected_revision:
            raise RuntimeError(
                f"TorchVision runtime {expected_revision} != pinned {config.source_revision}"
            )
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("R(2+1)D-18 config requests CUDA, but CUDA is unavailable")

        self.config = config
        self._torch = torch
        self._torchvision = torchvision
        self._device = torch.device(config.device)
        self._transform = R2Plus1D_18_Weights.KINETICS400_V1.transforms()
        model = r2plus1d_18(weights=None)
        state = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.fc = torch.nn.Identity()
        model.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if sum(parameter.numel() for parameter in model.parameters()) != 31_300_125:
            raise RuntimeError("official R(2+1)D-18 feature-backbone parameter count changed")
        self._model = model

    @property
    def feature_dim(self) -> int:
        return 512

    @property
    def runtime_metadata(self) -> Mapping[str, Any]:
        return {
            "torch": self._torch.__version__,
            "torchvision": self._torchvision.__version__,
            "cuda_runtime": self._torch.version.cuda,
            "device": str(self._device),
            "device_name": self._torch.cuda.get_device_name(self._device)
            if self._device.type == "cuda"
            else platform.processor(),
            "autocast": self.config.batch_autocast and self._device.type == "cuda",
            "model_training": self._model.training,
            "trainable_backbone_parameters": sum(
                parameter.numel()
                for parameter in self._model.parameters()
                if parameter.requires_grad
            ),
        }

    def preprocess(self, frames: Sequence[np.ndarray]):
        if len(frames) != self.config.frames:
            raise ValueError(f"expected {self.config.frames} ordered RGB frames")
        prepared = self.preprocess_frames(frames)
        clip = prepared.permute(1, 0, 2, 3).contiguous()
        expected = (3, self.config.frames, 112, 112)
        if tuple(clip.shape) != expected:
            raise RuntimeError(f"unexpected R(2+1)D-18 clip shape {tuple(clip.shape)}")
        return clip

    def preprocess_frames(self, frames: Sequence[np.ndarray]):
        """Apply the official framewise transform once per physical frame."""
        if not frames:
            return self._torch.empty((0, 3, 112, 112), dtype=self._torch.float32)
        checked = []
        for frame in frames:
            value = np.asarray(frame)
            if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
                raise ValueError("R(2+1)D-18 frames must be RGB uint8 HWC arrays")
            checked.append(self._torch.from_numpy(np.array(value, copy=True)).permute(2, 0, 1))
        transformed = self._transform(self._torch.stack(checked))
        # Official VideoClassification returns [C,T,H,W].
        return transformed.permute(1, 0, 2, 3).contiguous()

    def encode_preprocessed(self, clips) -> np.ndarray:
        tensor = clips.to(self._device, non_blocking=True)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=self._torch.float16,
            enabled=enabled,
        ):
            features = self._model(tensor)
        output = features.float().cpu().numpy()
        if output.shape != (len(clips), self.feature_dim):
            raise RuntimeError(f"unexpected R(2+1)D-18 output shape: {output.shape}")
        if not np.isfinite(output).all():
            raise RuntimeError("R(2+1)D-18 produced non-finite features")
        return output

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        prepared = self._torch.stack([self.preprocess(clip) for clip in clips])
        return np.asarray(self.encode_preprocessed(prepared), dtype=np.float32)
