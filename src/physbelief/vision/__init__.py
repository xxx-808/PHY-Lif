"""Frozen RGB encoders and frame-level feature caches."""

from .base import EncoderMetadata, FrameFeatureEncoder
from .cache import CachedFeatureHistory, FeatureCache, FeatureCacheBuilder
from .dinov3 import (
    DinoV3CheckpointUnavailableError,
    DinoV3Config,
    DinoV3SmallGlobalEncoder,
    build_official_architecture_model,
    inspect_official_architecture,
    preprocess_dinov3_lvd_image,
)
from .resnet50 import ResNet50Config, ResNet50ImageNetV2Encoder
from .r2plus1d18 import R2Plus1D18Config, R2Plus1D18VideoEncoder
from .validation import validate_encoder_reproducibility
from .vjepa21 import (
    VJepa21CheckpointUnavailableError,
    VJepa21Config,
    VJepa21VideoEncoder,
    build_official_vjepa21_encoder,
    official_vjepa21_preprocess,
    verify_vjepa21_source,
)

__all__ = [
    "CachedFeatureHistory",
    "DinoV3CheckpointUnavailableError",
    "DinoV3Config",
    "DinoV3SmallGlobalEncoder",
    "EncoderMetadata",
    "FeatureCache",
    "FeatureCacheBuilder",
    "FrameFeatureEncoder",
    "ResNet50Config",
    "ResNet50ImageNetV2Encoder",
    "R2Plus1D18Config",
    "R2Plus1D18VideoEncoder",
    "VJepa21CheckpointUnavailableError",
    "VJepa21Config",
    "VJepa21VideoEncoder",
    "build_official_architecture_model",
    "build_official_vjepa21_encoder",
    "inspect_official_architecture",
    "official_vjepa21_preprocess",
    "preprocess_dinov3_lvd_image",
    "validate_encoder_reproducibility",
    "verify_vjepa21_source",
]
