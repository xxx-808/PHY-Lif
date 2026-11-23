"""Official MIT TSM-ResNet50 Kinetics-400 frozen video encoder."""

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
class TSMResNet50Config:
    source_repository: str
    source_revision: str
    weights_source: str
    weights_path: Path
    weights_sha256: str
    device: str = "cuda"
    frames: int = 16
    shift_division: int = 8
    shift_placement: str = "blockres"
    temporal_pool: bool = False
    non_local: bool = False
    batch_autocast: bool = False

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], project_root: Path
    ) -> TSMResNet50Config:
        path = Path(value["weights_path"])
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            weights_source=str(value["weights_source"]),
            weights_path=path if path.is_absolute() else (project_root / path).resolve(),
            weights_sha256=str(value["weights_sha256"]),
            device=str(value.get("device", "cuda")),
            frames=int(value.get("frames", 16)),
            shift_division=int(value.get("shift_division", 8)),
            shift_placement=str(value.get("shift_placement", "blockres")),
            temporal_pool=bool(value.get("temporal_pool", False)),
            non_local=bool(value.get("non_local", False)),
            batch_autocast=bool(value.get("batch_autocast", False)),
        )


class TemporalShift:
    """Namespace exposing the official out-of-place offline shift."""

    @staticmethod
    def shift(values, n_segment: int, fold_div: int = 8):
        import torch

        if values.ndim != 4:
            raise ValueError("TSM shift expects flattened [B*T,C,H,W] activations")
        nt, channels, height, width = values.shape
        if n_segment <= 0 or nt % n_segment:
            raise ValueError("flattened TSM batch is not divisible by num_segments")
        batch = nt // n_segment
        clips = values.reshape(batch, n_segment, channels, height, width)
        fold = channels // fold_div
        output = torch.zeros_like(clips)
        output[:, :-1, :fold] = clips[:, 1:, :fold]
        output[:, 1:, fold : 2 * fold] = clips[:, :-1, fold : 2 * fold]
        output[:, :, 2 * fold :] = clips[:, :, 2 * fold :]
        return output.reshape(nt, channels, height, width)


def _temporal_shift_module(torch, operation, n_segment: int, fold_div: int):
    class Shift(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = operation
            self.n_segment = n_segment
            self.fold_div = fold_div

        def forward(self, values):
            return self.net(
                TemporalShift.shift(
                    values, n_segment=self.n_segment, fold_div=self.fold_div
                )
            )

    return Shift()


def inject_blockres_temporal_shift(model, *, n_segment: int = 16, fold_div: int = 8):
    """Match official ``make_temporal_shift(..., place='blockres')`` for ResNet-50."""
    import torch

    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(model, stage_name)
        for block in stage.children():
            block.conv1 = _temporal_shift_module(
                torch, block.conv1, n_segment=n_segment, fold_div=fold_div
            )
    return model


class TSMResNet50VideoEncoder:
    """Frozen official 16-segment TSM-ResNet50 with average feature consensus."""

    def __init__(self, config: TSMResNet50Config) -> None:
        import torch
        import torchvision
        from torchvision.models import resnet50

        if config.frames != 16:
            raise ValueError("official registered TSM baseline requires exactly 16 frames")
        if config.shift_division != 8 or config.shift_placement != "blockres":
            raise ValueError("registered TSM baseline requires shift8 blockres")
        if config.temporal_pool or config.non_local:
            raise ValueError("registered TSM baseline disables temporal pooling and non-local")
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"TSM weights are missing: {config.weights_path}")
        actual = _sha256(config.weights_path)
        if actual != config.weights_sha256:
            raise RuntimeError(f"TSM weight checksum mismatch: {actual} != {config.weights_sha256}")
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("TSM config requests CUDA, but CUDA is unavailable")

        self.config = config
        self._torch = torch
        self._torchvision = torchvision
        self._device = torch.device(config.device)
        model = resnet50(weights=None)
        inject_blockres_temporal_shift(
            model, n_segment=config.frames, fold_div=config.shift_division
        )

        checkpoint = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint:
            raise RuntimeError("official TSM checkpoint lacks state_dict wrapper")
        source = checkpoint["state_dict"]
        classifier = {"module.new_fc.weight", "module.new_fc.bias"}
        if {key for key in source if key.startswith("module.new_fc.")} != classifier:
            raise RuntimeError("official TSM classification head identity changed")
        backbone = {}
        for key, value in source.items():
            if key in classifier:
                continue
            prefix = "module.base_model."
            if not key.startswith(prefix):
                raise RuntimeError(f"unexpected official TSM checkpoint key: {key}")
            backbone[key.removeprefix(prefix)] = value
        expected = model.state_dict()
        # The official TSN replaces base_model.fc with dropout and stores the
        # classifier in new_fc, so no base_model.fc tensors exist in its checkpoint.
        expected_backbone = {key: value for key, value in expected.items() if not key.startswith("fc.")}
        missing = sorted(set(expected_backbone) - set(backbone))
        unexpected = sorted(set(backbone) - set(expected_backbone))
        mismatched = sorted(
            key
            for key in set(expected_backbone) & set(backbone)
            if expected_backbone[key].shape != backbone[key].shape
        )
        if missing or unexpected or mismatched:
            raise RuntimeError(
                "TSM backbone checkpoint mismatch: "
                f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
            )
        self._checkpoint_tensor_count = len(source)
        self._loaded_backbone_tensor_count = len(backbone)
        self._excluded_classifier_tensor_count = len(classifier)
        model.load_state_dict({**backbone, "fc.weight": expected["fc.weight"], "fc.bias": expected["fc.bias"]}, strict=True)
        model.fc = torch.nn.Identity()
        model.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if sum(parameter.numel() for parameter in model.parameters()) != 23_508_032:
            raise RuntimeError("TSM-ResNet50 feature-backbone parameter count changed")
        self._model = model

    @property
    def feature_dim(self) -> int:
        return 2048

    @property
    def shift_module_count(self) -> int:
        return sum(
            int(hasattr(module, "n_segment") and hasattr(module, "fold_div"))
            for module in self._model.modules()
        )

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
            "shift_module_count": self.shift_module_count,
            "checkpoint_tensor_count": self._checkpoint_tensor_count,
            "loaded_backbone_tensor_count": self._loaded_backbone_tensor_count,
            "excluded_classifier_tensor_count": self._excluded_classifier_tensor_count,
        }

    def preprocess_frames(self, frames: Sequence[np.ndarray]):
        """Apply the official RGB short-side-256, center-crop-224 transform."""
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import functional as F

        if not frames:
            return self._torch.empty((0, 3, 224, 224), dtype=self._torch.float32)
        output = []
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        for frame in frames:
            value = np.asarray(frame)
            if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
                raise ValueError("TSM frames must be RGB uint8 HWC arrays")
            tensor = self._torch.from_numpy(np.array(value, copy=True)).permute(2, 0, 1)
            tensor = F.resize(tensor, 256, interpolation=InterpolationMode.BILINEAR, antialias=True)
            tensor = F.center_crop(tensor, [224, 224])
            tensor = F.to_dtype(tensor, dtype=self._torch.float32, scale=True)
            output.append(F.normalize(tensor, mean=mean, std=std))
        return self._torch.stack(output)

    def preprocess(self, frames: Sequence[np.ndarray]):
        if len(frames) != self.config.frames:
            raise ValueError(f"expected {self.config.frames} ordered RGB frames")
        clip = self.preprocess_frames(frames)
        expected = (self.config.frames, 3, 224, 224)
        if tuple(clip.shape) != expected:
            raise RuntimeError(f"unexpected TSM clip shape {tuple(clip.shape)}")
        return clip

    def encode_preprocessed(self, clips) -> np.ndarray:
        if clips.ndim != 5 or tuple(clips.shape[1:3]) != (self.config.frames, 3):
            raise ValueError("TSM expects [B,16,3,H,W] clips")
        batch = int(clips.shape[0])
        flattened = clips.reshape(batch * self.config.frames, *clips.shape[2:])
        tensor = flattened.to(self._device, non_blocking=True)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=self._torch.float16,
            enabled=enabled,
        ):
            per_frame = self._model(tensor)
            features = per_frame.reshape(batch, self.config.frames, self.feature_dim).mean(dim=1)
        output = features.float().cpu().numpy()
        if output.shape != (batch, self.feature_dim):
            raise RuntimeError(f"unexpected TSM output shape: {output.shape}")
        if not np.isfinite(output).all():
            raise RuntimeError("TSM produced non-finite features")
        return output

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        prepared = self._torch.stack([self.preprocess(clip) for clip in clips])
        return np.asarray(self.encode_preprocessed(prepared), dtype=np.float32)
