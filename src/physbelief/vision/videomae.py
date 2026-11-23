"""Pinned, unmasked Hugging Face VideoMAE ViT-B pretrained encoder."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from physbelief.experiments.provenance import sha256_file


@dataclass(frozen=True)
class VideoMAEConfig:
    weights_path: Path
    weights_sha256: str
    source_revision: str
    source_files_sha256: Mapping[str, str]
    model_files_sha256: Mapping[str, str]
    device: str = "cuda"
    batch_autocast: bool = True

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], project_root: Path) -> VideoMAEConfig:
        path = Path(value["weights_path"])
        return cls(
            path if path.is_absolute() else project_root / path,
            str(value["weights_sha256"]),
            str(value["source_revision"]),
            dict(value["source_files_sha256"]),
            dict(value["model_files_sha256"]),
            str(value.get("device", "cuda")),
            bool(value.get("batch_autocast", True)),
        )


class VideoMAEVideoEncoder:
    """Mean of all 1,568 final encoder tokens, without masking or added layers."""

    feature_dim = 768
    parameter_count = 86_227_200

    def __init__(self, config: VideoMAEConfig) -> None:
        os.environ.setdefault("USE_TF", "0")
        import torch
        import transformers
        from safetensors.torch import load_file
        from transformers import AutoImageProcessor, VideoMAEModel

        if config.source_revision != "dc740ceda42fce44faed2ea03c6d447db72f6af9":
            raise ValueError("unregistered pretrained-only VideoMAE checkpoint revision")
        if transformers.__version__ != "4.38.2":
            raise RuntimeError("VideoMAE baseline requires the pinned Transformers 4.38.2 runtime")
        if not config.weights_path.is_file():
            raise FileNotFoundError(config.weights_path)
        if sha256_file(config.weights_path) != config.weights_sha256:
            raise RuntimeError("VideoMAE checkpoint checksum mismatch")
        for name, expected in config.model_files_sha256.items():
            if sha256_file(config.weights_path.parent / name) != expected:
                raise RuntimeError(f"VideoMAE model file identity mismatch: {name}")
        package = Path(transformers.__file__).resolve().parent
        for name, expected in config.source_files_sha256.items():
            if sha256_file(package / name) != expected:
                raise RuntimeError(f"Transformers source identity mismatch: {name}")
        model, loading = VideoMAEModel.from_pretrained(
            config.weights_path.parent,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        unexpected = loading["unexpected_keys"]
        permitted = lambda key: (
            key.startswith("decoder.") or key in {"mask_token", "encoder_to_decoder.weight"}
        )
        if (
            loading["missing_keys"]
            or loading["mismatched_keys"]
            or loading["error_msgs"]
            or not all(permitted(key) for key in unexpected)
        ):
            raise RuntimeError(f"unexplained VideoMAE weight mismatch: {loading}")
        state = load_file(config.weights_path)
        for key, tensor in model.state_dict().items():
            if "videomae." + key not in state or not torch.equal(tensor, state["videomae." + key]):
                raise RuntimeError(f"pretrained encoder tensor mismatch: {key}")
        self.loading_audit = {
            **loading,
            "encoder_tensors_verified": len(model.state_dict()),
            "all_encoder_tensors_equal_checkpoint": True,
        }
        del state
        expected = {
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "num_frames": 16,
            "image_size": 224,
            "patch_size": 16,
            "tubelet_size": 2,
        }
        if any(getattr(model.config, key) != value for key, value in expected.items()):
            raise RuntimeError("unexpected VideoMAE ViT-B architecture")
        if model.config.use_mean_pooling or model.layernorm is None:
            raise RuntimeError("preserve the checkpoint's pretrained final layernorm")
        if sum(p.numel() for p in model.parameters()) != self.parameter_count:
            raise RuntimeError("VideoMAE backbone parameter count mismatch")
        self.config = config
        self._torch = torch
        self._device = torch.device(config.device)
        self._model = model.eval().requires_grad_(False).to(self._device)
        self._processor = AutoImageProcessor.from_pretrained(
            config.weights_path.parent, local_files_only=True
        )

    @property
    def runtime_metadata(self) -> dict[str, Any]:
        return {
            "torch": self._torch.__version__,
            "transformers": "4.38.2",
            "cuda_runtime": self._torch.version.cuda,
            "device": str(self._device),
            "autocast_dtype": "float16" if self.config.batch_autocast else None,
            "attention_implementation": "official_transformers_eager",
            "model_training": self._model.training,
            "trainable_backbone_parameters": sum(
                p.numel() for p in self._model.parameters() if p.requires_grad
            ),
        }

    def preprocess_frames(self, frames: Sequence[np.ndarray]):
        if not len(frames):
            return self._torch.empty((0, 3, 224, 224))
        for frame in frames:
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("VideoMAE requires ordered RGB uint8 HWC frames")
        # Frames are independent spatial transforms; no temporal subsampling.
        pixels = self._processor(list(frames), return_tensors="np").pixel_values[0]
        return self._torch.from_numpy(pixels)

    def preprocess(self, frames: Sequence[np.ndarray]):
        if len(frames) != 16:
            raise ValueError("VideoMAE requires exactly 16 chronological history frames")
        return self.preprocess_frames(frames)

    def tokens_preprocessed(self, clips):
        if tuple(clips.shape[1:]) != (16, 3, 224, 224):
            raise ValueError(f"expected [B,16,3,224,224], got {tuple(clips.shape)}")
        with (
            self._torch.inference_mode(),
            self._torch.autocast(
                device_type=self._device.type,
                dtype=self._torch.float16,
                enabled=self.config.batch_autocast and self._device.type == "cuda",
            ),
        ):
            tokens = self._model(
                pixel_values=clips.to(self._device), bool_masked_pos=None, return_dict=True
            ).last_hidden_state
        if tuple(tokens.shape) != (len(clips), 1568, 768):
            raise RuntimeError(f"unexpected unmasked VideoMAE tokens: {tuple(tokens.shape)}")
        if not bool(self._torch.isfinite(tokens).all()):
            raise RuntimeError("non-finite VideoMAE encoder tokens")
        return tokens

    def encode_preprocessed(self, clips) -> np.ndarray:
        tokens = self.tokens_preprocessed(clips)
        # FP32 reduction preserves all final encoder tokens without a new normalization.
        return tokens.float().mean(dim=1).cpu().numpy()

    def encode(self, clips: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        if not len(clips):
            return np.empty((0, self.feature_dim), dtype=np.float32)
        return self.encode_preprocessed(self._torch.stack([self.preprocess(x) for x in clips]))


class ChannelFirstCacheAdapter:
    """Adapt the existing [B,C,T,H,W] cache worker to the HF [B,T,C,H,W] API."""

    def __init__(self, encoder: VideoMAEVideoEncoder):
        self.encoder = encoder

    def preprocess_frames(self, frames):
        return self.encoder.preprocess_frames(frames)

    def encode_preprocessed(self, clips):
        return self.encoder.encode_preprocessed(clips.transpose(1, 2).contiguous())
