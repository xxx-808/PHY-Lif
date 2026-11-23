"""Pinned official V-JEPA 2.1 ViT-B/16 clip encoder integration."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class VJepa21CheckpointUnavailableError(RuntimeError):
    """Raised when the official checkpoint is absent or not hash pinned."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class VJepa21Config:
    source_repository: str
    source_revision: str
    source_dir: Path
    weights_source: str
    weights_path: Path
    weights_sha256: str | None
    device: str = "cuda"
    frames: int = 16
    resolution: int = 384
    patch_size: int = 16
    tubelet_size: int = 2
    autocast_dtype: str = "bfloat16"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], project_root: Path) -> VJepa21Config:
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
            device=str(value.get("device", "cuda")),
            frames=int(value.get("frames", 16)),
            resolution=int(value.get("resolution", 384)),
            patch_size=int(value.get("patch_size", 16)),
            tubelet_size=int(value.get("tubelet_size", 2)),
            autocast_dtype=str(value.get("autocast_dtype", "bfloat16")),
        )


def verify_vjepa21_source(config: VJepa21Config) -> dict[str, Any]:
    if not config.source_dir.is_dir():
        raise FileNotFoundError(f"V-JEPA 2.1 source checkout is missing: {config.source_dir}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=config.source_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=config.source_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    if revision != config.source_revision:
        raise RuntimeError(f"V-JEPA source revision mismatch: {revision} != {config.source_revision}")
    if status:
        raise RuntimeError("V-JEPA source checkout has tracked modifications")
    return {"source_revision": revision, "source_worktree_clean": True}


def _activate_official_source(config: VJepa21Config) -> None:
    source = str(config.source_dir)
    if source not in sys.path:
        sys.path.insert(0, source)


def _clean_encoder_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key.replace("module.", "").replace("backbone.", ""): value
        for key, value in state.items()
    }


def build_official_vjepa21_encoder(config: VJepa21Config, *, pretrained: bool):
    """Build through Meta's pinned official Hub constructor."""
    verify_vjepa21_source(config)
    _activate_official_source(config)
    import torch
    from src.hub.backbones import vjepa2_1_vit_base_384

    encoder, predictor = vjepa2_1_vit_base_384(
        pretrained=False,
        num_frames=config.frames,
        patch_size=config.patch_size,
        tubelet_size=config.tubelet_size,
    )
    del predictor
    if not pretrained:
        return encoder
    if not config.weights_sha256 or len(config.weights_sha256) != 64:
        raise VJepa21CheckpointUnavailableError(
            "official V-JEPA checkpoint SHA-256 is not registered; random weights are forbidden"
        )
    if not config.weights_path.is_file():
        raise VJepa21CheckpointUnavailableError(
            f"official V-JEPA checkpoint is missing: {config.weights_path}"
        )
    actual_hash = _sha256_file(config.weights_path)
    if actual_hash != config.weights_sha256:
        raise RuntimeError(
            f"V-JEPA checkpoint SHA-256 mismatch: {actual_hash} != {config.weights_sha256}"
        )
    checkpoint = torch.load(config.weights_path, map_location="cpu", weights_only=True)
    if "ema_encoder" not in checkpoint:
        raise RuntimeError("official V-JEPA checkpoint has no ema_encoder state")
    encoder.load_state_dict(_clean_encoder_state(checkpoint["ema_encoder"]), strict=True)
    return encoder


def official_vjepa21_preprocess(frames: Sequence[np.ndarray], config: VJepa21Config):
    """Apply the pinned official evaluation transform to an ordered RGB clip."""
    if len(frames) != config.frames:
        raise ValueError(f"V-JEPA requires exactly {config.frames} ordered frames")
    checked = []
    for frame in frames:
        value = np.asarray(frame)
        if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
            raise ValueError("V-JEPA frames must be RGB uint8 HWC arrays")
        checked.append(np.array(value, copy=True, order="C"))
    _activate_official_source(config)
    from evals.hub.preprocessor import vjepa2_preprocessor

    outputs = vjepa2_preprocessor(crop_size=config.resolution)(checked)
    if len(outputs) != 1:
        raise RuntimeError("official single-view preprocessor returned multiple views")
    clip = outputs[0]
    expected = (3, config.frames, config.resolution, config.resolution)
    if tuple(clip.shape) != expected:
        raise RuntimeError(f"unexpected V-JEPA clip shape {tuple(clip.shape)} != {expected}")
    return clip


class VJepa21VideoEncoder:
    """Frozen encoder with explicit mean pooling over all video tokens."""

    def __init__(self, config: VJepa21Config) -> None:
        import torch

        if config.frames != 16:
            raise ValueError("T1.2.4-A authorizes exactly 16 observed frames")
        if config.tubelet_size != 2 or config.frames % config.tubelet_size:
            raise ValueError("V-JEPA 2.1 requires complete temporal tubelets")
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("V-JEPA config requests CUDA, but CUDA is unavailable")
        self.config = config
        self._torch = torch
        self._device = torch.device(config.device)
        self._model = build_official_vjepa21_encoder(config, pretrained=True)
        self._model.eval().to(self._device)
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        if sum(parameter.numel() for parameter in self._model.parameters()) != 86_833_152:
            raise RuntimeError("official V-JEPA 2.1 ViT-B parameter count changed")

    @property
    def feature_dim(self) -> int:
        return 768

    @property
    def token_shape(self) -> tuple[int, int]:
        return 4608, 768

    def preprocess(self, frames: Sequence[np.ndarray]):
        return official_vjepa21_preprocess(frames, self.config)

    def encode_preprocessed(self, clips) -> tuple[np.ndarray, np.ndarray]:
        tensor = clips.to(self._device)
        dtype = (
            self._torch.bfloat16
            if self.config.autocast_dtype == "bfloat16"
            else self._torch.float16
        )
        enabled = self._device.type == "cuda"
        with self._torch.inference_mode(), self._torch.autocast(
            device_type=self._device.type,
            dtype=dtype if enabled else None,
            enabled=enabled,
        ):
            tokens = self._model(tensor)
            pooled = tokens.mean(dim=1)
        if tuple(tokens.shape[1:]) != self.token_shape:
            raise RuntimeError(f"unexpected V-JEPA token shape: {tuple(tokens.shape)}")
        if not self._torch.isfinite(tokens).all() or not self._torch.isfinite(pooled).all():
            raise RuntimeError("V-JEPA produced non-finite features")
        return tokens.float().cpu().numpy(), pooled.float().cpu().numpy()

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not clips:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        tensors = self._torch.stack([self.preprocess(clip) for clip in clips])
        _, pooled = self.encode_preprocessed(tensors)
        return np.asarray(pooled, dtype=np.float32)
