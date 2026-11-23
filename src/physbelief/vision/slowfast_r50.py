"""Pinned official PyTorchVideo SlowFast R50 Kinetics-400 video encoder."""

from __future__ import annotations

import hashlib
import platform
import sys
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


def slow_indices(frames: int = 16, alpha: int = 4) -> tuple[int, ...]:
    """Match official PackPathway endpoint-inclusive linspace sampling."""
    import torch

    if frames <= 0 or alpha <= 0 or frames % alpha:
        raise ValueError("frames must be positive and divisible by alpha")
    return tuple(int(value) for value in torch.linspace(0, frames - 1, frames // alpha).long())


@dataclass(frozen=True)
class SlowFastR50Config:
    source_repository: str
    source_revision: str
    source_path: Path
    weights_source: str
    weights_path: Path
    weights_sha256: str
    device: str = "cuda"
    fast_frames: int = 16
    alpha: int = 4
    batch_autocast: bool = True

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], project_root: Path
    ) -> SlowFastR50Config:
        source = Path(value["source_path"])
        weights = Path(value["weights_path"])
        return cls(
            source_repository=str(value["source_repository"]),
            source_revision=str(value["source_revision"]),
            source_path=source if source.is_absolute() else (project_root / source).resolve(),
            weights_source=str(value["weights_source"]),
            weights_path=weights if weights.is_absolute() else (project_root / weights).resolve(),
            weights_sha256=str(value["weights_sha256"]),
            device=str(value.get("device", "cuda")),
            fast_frames=int(value.get("fast_frames", 16)),
            alpha=int(value.get("alpha", 4)),
            batch_autocast=bool(value.get("batch_autocast", True)),
        )


class SlowFastR50VideoEncoder:
    """Frozen official SlowFast R50 with adaptive pathway pooling."""

    def __init__(self, config: SlowFastR50Config) -> None:
        import torch

        if config.fast_frames != 16 or config.alpha != 4:
            raise ValueError("SlowFast baseline requires 16 Fast frames and alpha=4")
        if not config.source_path.is_dir():
            raise FileNotFoundError(f"PyTorchVideo source is missing: {config.source_path}")
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"SlowFast weights are missing: {config.weights_path}")
        actual = _sha256(config.weights_path)
        if actual != config.weights_sha256:
            raise RuntimeError(f"SlowFast checksum mismatch: {actual} != {config.weights_sha256}")
        head = config.source_path / ".git/HEAD"
        if head.is_file():
            import subprocess

            revision = subprocess.run(
                ["git", "-C", str(config.source_path), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if revision != config.source_revision:
                raise RuntimeError(f"PyTorchVideo revision {revision} != {config.source_revision}")
        source_text = str(config.source_path)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        from pytorchvideo.models.hub.slowfast import slowfast_r50

        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("SlowFast config requests CUDA, but CUDA is unavailable")
        model = slowfast_r50(pretrained=False)
        checkpoint = torch.load(config.weights_path, map_location="cpu", weights_only=True)
        expected_checkpoint_keys = {"cfg", "epoch", "model_state", "optimizer_state"}
        if set(checkpoint) != expected_checkpoint_keys:
            raise RuntimeError(f"unexpected SlowFast checkpoint keys: {sorted(checkpoint)}")
        embedded_config = str(checkpoint["cfg"])
        required_config_lines = (
            "  ARCH: slowfast",
            "  NUM_CLASSES: 400",
            "  NUM_FRAMES: 32",
            "  TEST_CROP_SIZE: 256",
            "  DEPTH: 50",
            "  ALPHA: 4",
            "  BETA_INV: 8",
        )
        missing_config = [line for line in required_config_lines if line not in embedded_config]
        if missing_config:
            raise RuntimeError(f"checkpoint embedded config mismatch: {missing_config}")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if len(model.blocks) != 7:
            raise RuntimeError("official SlowFast R50 block structure changed")
        self._torch = torch
        self._device = torch.device(config.device)
        self.config = config
        self._official_model = model
        self._feature_blocks = torch.nn.ModuleList(list(model.blocks[:5]))
        self._slow_pool = torch.nn.AdaptiveAvgPool3d((1, 1, 1))
        self._fast_pool = torch.nn.AdaptiveAvgPool3d((1, 1, 1))
        self._official_pool = model.blocks[5]
        self._classifier = model.blocks[6]
        self._feature_blocks.eval().to(self._device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._backbone_parameter_count = sum(
            parameter.numel() for block in self._feature_blocks for parameter in block.parameters()
        )
        if self._backbone_parameter_count != 33_644_488:
            raise RuntimeError(
                f"official SlowFast R50 backbone parameter count changed: {self._backbone_parameter_count}"
            )
        self._fusion_modules = [
            block.multipathway_fusion
            for block in self._feature_blocks
            if block.multipathway_fusion.__class__.__name__ == "FuseFastToSlow"
        ]
        if len(self._fusion_modules) != 4:
            raise RuntimeError(f"expected four Fast-to-Slow fusion modules, found {len(self._fusion_modules)}")

    @property
    def feature_dim(self) -> int:
        return 2304

    @property
    def sampling_indices(self) -> tuple[int, ...]:
        return slow_indices(self.config.fast_frames, self.config.alpha)

    @property
    def fusion_module_count(self) -> int:
        return len(self._fusion_modules)

    @property
    def backbone_parameter_count(self) -> int:
        return self._backbone_parameter_count

    @property
    def runtime_metadata(self) -> Mapping[str, Any]:
        import pytorchvideo

        return {
            "python": platform.python_version(),
            "torch": self._torch.__version__,
            "pytorchvideo": pytorchvideo.__version__,
            "cuda_runtime": self._torch.version.cuda,
            "device": str(self._device),
            "device_name": self._torch.cuda.get_device_name(self._device)
            if self._device.type == "cuda"
            else platform.processor(),
            "autocast": self.config.batch_autocast and self._device.type == "cuda",
            "autocast_dtype": "float16" if self.config.batch_autocast else None,
            "model_training": self._feature_blocks.training,
            "trainable_backbone_parameters": sum(
                parameter.numel()
                for block in self._feature_blocks
                for parameter in block.parameters()
                if parameter.requires_grad
            ),
            "fusion_modules": self.fusion_module_count,
        }

    def preprocess_frames(self, frames: Sequence[np.ndarray]):
        """Apply deterministic official inference resize/crop/normalization."""
        from torchvision.transforms import functional
        from torchvision.transforms.functional import InterpolationMode

        if not frames:
            return self._torch.empty((0, 3, 256, 256), dtype=self._torch.float32)
        tensors = []
        for frame in frames:
            value = np.asarray(frame)
            if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
                raise ValueError("SlowFast frames must be RGB uint8 HWC arrays")
            tensor = self._torch.from_numpy(np.array(value, copy=True)).permute(2, 0, 1)
            tensor = functional.convert_image_dtype(tensor, self._torch.float32)
            tensor = functional.resize(
                tensor, 256, interpolation=InterpolationMode.BILINEAR, antialias=True
            )
            tensor = functional.center_crop(tensor, [256, 256])
            tensor = functional.normalize(tensor, [0.45] * 3, [0.225] * 3)
            tensors.append(tensor)
        return self._torch.stack(tensors)

    def preprocess(self, frames: Sequence[np.ndarray]):
        if len(frames) != self.config.fast_frames:
            raise ValueError(f"expected {self.config.fast_frames} ordered RGB frames")
        values = self.preprocess_frames(frames).permute(1, 0, 2, 3).contiguous()
        if tuple(values.shape) != (3, 16, 256, 256):
            raise RuntimeError(f"unexpected SlowFast clip shape: {tuple(values.shape)}")
        return values

    def pack_pathways(self, fast):
        if fast.ndim != 5 or fast.shape[2] != self.config.fast_frames:
            raise ValueError("SlowFast expects Fast input [B,3,16,H,W]")
        index = self._torch.tensor(self.sampling_indices, device=fast.device)
        slow = self._torch.index_select(fast, 2, index)
        return [slow, fast]

    def final_pathway_features(self, fast):
        values = self.pack_pathways(fast)
        for block in self._feature_blocks:
            values = block(values)
        if len(values) != 2 or values[0].shape[1] != 2048 or values[1].shape[1] != 256:
            raise RuntimeError(
                f"unexpected final pathways: {[tuple(value.shape) for value in values]}"
            )
        return values

    def pool_pathways(self, pathways):
        slow = self._slow_pool(pathways[0]).flatten(1)
        fast = self._fast_pool(pathways[1]).flatten(1)
        return self._torch.cat((slow, fast), dim=1)

    def encode_preprocessed(self, clips) -> np.ndarray:
        tensor = clips.to(self._device, non_blocking=True)
        enabled = self.config.batch_autocast and self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=self._torch.float16,
            enabled=enabled,
        ):
            features = self.pool_pathways(self.final_pathway_features(tensor))
        output = features.float().cpu().numpy()
        if output.shape != (len(clips), self.feature_dim) or not np.isfinite(output).all():
            raise RuntimeError(f"invalid SlowFast output shape or values: {output.shape}")
        return output

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        prepared = self._torch.stack([self.preprocess(clip) for clip in clips])
        return np.asarray(self.encode_preprocessed(prepared), dtype=np.float32)

    def native_pool_equivalence(self, clips) -> float:
        """Compare adaptive pooling to the official fixed pool for native 8/32 input."""
        tensor = clips.to(self._device)
        with self._torch.inference_mode():
            values = [tensor[:, :, self._torch.linspace(0, 31, 8).long().to(self._device)], tensor]
            for block in self._feature_blocks:
                values = block(values)
            adaptive = self.pool_pathways(values)
            official = self._official_pool(values).flatten(1)
        return float((adaptive - official).abs().max().cpu())
