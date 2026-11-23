"""Pinned TorchVision MViT v2-S Kinetics-400 video encoder."""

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
class MViTV2SConfig:
    source_repository: str
    source_revision: str
    weights_source: str
    weights_path: Path
    weights_sha256: str
    source_files_sha256: Mapping[str, str]
    weights_enum: str = "MViT_V2_S_Weights.KINETICS400_V1"
    device: str = "cuda"
    frames: int = 16
    batch_autocast: bool = True

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], project_root: Path) -> MViTV2SConfig:
        path = Path(value["weights_path"])
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            weights_source=str(value["weights_source"]),
            weights_path=path if path.is_absolute() else (project_root / path).resolve(),
            weights_sha256=str(value["weights_sha256"]),
            source_files_sha256=dict(value.get("source_files_sha256", {})),
            weights_enum=str(value.get("weights_enum", cls.weights_enum)),
            device=str(value.get("device", "cuda")),
            frames=int(value.get("frames", 16)),
            batch_autocast=bool(value.get("batch_autocast", True)),
        )


class MViTV2SVideoEncoder:
    """Frozen official MViT v2-S with its Kinetics classifier removed."""

    _TOTAL_PARAMETERS = 34_537_744
    _BACKBONE_PARAMETERS = 34_230_144
    _FEATURE_DIMENSION = 768

    def __init__(self, config: MViTV2SConfig) -> None:
        import torch
        import torchvision
        from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

        if config.frames != 16:
            raise ValueError("MViT v2-S baseline requires exactly 16 frames")
        if config.weights_enum != "MViT_V2_S_Weights.KINETICS400_V1":
            raise ValueError("only the registered KINETICS400_V1 weights are allowed")
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"MViT v2-S weights are missing: {config.weights_path}")
        actual = _sha256(config.weights_path)
        if actual != config.weights_sha256:
            raise RuntimeError(f"MViT v2-S weight checksum mismatch: {actual} != {config.weights_sha256}")
        expected_revision = f"torchvision-{torchvision.__version__.split('+')[0]}"
        if config.source_revision != expected_revision:
            raise RuntimeError(
                f"TorchVision runtime {expected_revision} != pinned {config.source_revision}"
            )
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("MViT v2-S config requests CUDA, but CUDA is unavailable")

        package = Path(torchvision.__file__).resolve().parent
        for relative, expected in config.source_files_sha256.items():
            source = package / relative
            if not source.is_file() or _sha256(source) != expected:
                raise RuntimeError(f"TorchVision source identity mismatch: {relative}")

        self.config = config
        self._torch = torch
        self._torchvision = torchvision
        self._device = torch.device(config.device)
        self._transform = MViT_V2_S_Weights.KINETICS400_V1.transforms()

        model = mvit_v2_s(weights=None)
        state = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"unexpected MViT state mismatch: {incompatible}")
        if sum(parameter.numel() for parameter in model.parameters()) != self._TOTAL_PARAMETERS:
            raise RuntimeError("official MViT v2-S parameter count changed")
        classifier = model.head
        if not isinstance(classifier, torch.nn.Sequential):
            raise TypeError("unexpected MViT v2-S classification head")
        linear = classifier[-1]
        if not isinstance(linear, torch.nn.Linear) or (linear.in_features, linear.out_features) != (
            self.feature_dim,
            400,
        ):
            raise RuntimeError("unexpected MViT v2-S classifier dimensions")
        model.head = torch.nn.Identity()
        if sum(parameter.numel() for parameter in model.parameters()) != self._BACKBONE_PARAMETERS:
            raise RuntimeError("official MViT v2-S feature-backbone parameter count changed")

        model.eval().to(self._device)
        classifier.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in classifier.parameters():
            parameter.requires_grad_(False)
        self._model = model
        self._classification_head = classifier

    @property
    def feature_dim(self) -> int:
        return self._FEATURE_DIMENSION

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
            "autocast_dtype": "float16" if self.config.batch_autocast else None,
            "model_training": self._model.training,
            "trainable_backbone_parameters": sum(
                parameter.numel() for parameter in self._model.parameters() if parameter.requires_grad
            ),
        }

    def preprocess(self, frames: Sequence[np.ndarray]):
        if len(frames) != self.config.frames:
            raise ValueError(f"expected {self.config.frames} ordered RGB frames")
        prepared = self.preprocess_frames(frames)
        clip = prepared.permute(1, 0, 2, 3).contiguous()
        expected = (3, self.config.frames, 224, 224)
        if tuple(clip.shape) != expected:
            raise RuntimeError(f"unexpected MViT v2-S clip shape {tuple(clip.shape)}")
        return clip

    def preprocess_frames(self, frames: Sequence[np.ndarray]):
        """Apply the official TorchVision weight transform to ordered RGB frames."""
        if not frames:
            return self._torch.empty((0, 3, 224, 224), dtype=self._torch.float32)
        checked = []
        for frame in frames:
            value = np.asarray(frame)
            if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
                raise ValueError("MViT v2-S frames must be RGB uint8 HWC arrays")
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
            raise RuntimeError(f"unexpected MViT v2-S output shape: {output.shape}")
        if not np.isfinite(output).all():
            raise RuntimeError("MViT v2-S produced non-finite features")
        return np.asarray(output, dtype=np.float32)

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        prepared = self._torch.stack([self.preprocess(clip) for clip in clips])
        return self.encode_preprocessed(prepared)

    def reconstruct_logits(self, features: np.ndarray) -> np.ndarray:
        """Apply the frozen official K400 head to extracted normalized CLS tokens."""
        tensor = self._torch.as_tensor(features, device=self._device)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=self._torch.float16,
            enabled=enabled,
        ):
            logits = self._classification_head(tensor)
        output = logits.float().cpu().numpy()
        if output.shape != (len(features), 400) or not np.isfinite(output).all():
            raise RuntimeError("invalid reconstructed MViT v2-S classification logits")
        return output
