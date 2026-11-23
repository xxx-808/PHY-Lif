"""Command-line entry point for E1.2 feature cache build and validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from physbelief.data.dataset import Stage0Dataset

from .cache import FeatureCacheBuilder, validate_feature_cache
from .dinov2 import (
    DinoV2Config,
    DinoV2SmallGlobalEncoder,
    prepare_dinov2_assets,
)
from .dinov3 import DinoV3Config, DinoV3SmallGlobalEncoder
from .resnet50 import ResNet50Config, ResNet50ImageNetV2Encoder
from .validation import validate_encoder_reproducibility


def load_feature_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("feature configuration must be a mapping")
    project_setting = Path(config["paths"].get("project_root", "../.."))
    project_root = (
        project_setting
        if project_setting.is_absolute()
        else (config_path.parent / project_setting).resolve()
    )
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(project_root)
    return config


def _resolve(config: dict[str, Any], key: str) -> Path:
    path = Path(config["paths"][key])
    return path if path.is_absolute() else (Path(config["_project_root"]) / path).resolve()


def build_cache(
    config: dict[str, Any],
    *,
    overwrite: bool,
    sequence_limit: int | None,
    shard_count: int,
    shard_index: int,
) -> dict[str, Any]:
    project_root = Path(config["_project_root"])
    dataset = Stage0Dataset(project_root, _resolve(config, "raw_data_root"))
    encoder_name = config["encoder"].get("name")
    if encoder_name == "dinov2_vits14":
        encoder_config = DinoV2Config.from_mapping(config["encoder"], project_root)
        encoder = DinoV2SmallGlobalEncoder(encoder_config)
    elif encoder_name == "dinov3_vits16":
        encoder_config = DinoV3Config.from_mapping(config["encoder"], project_root)
        encoder = DinoV3SmallGlobalEncoder(encoder_config)
    elif encoder_name == "torchvision_resnet50_imagenet1k_v2":
        encoder = ResNet50ImageNetV2Encoder(
            ResNet50Config.from_mapping(config["encoder"], project_root)
        )
    else:
        raise ValueError(f"unsupported feature encoder: {encoder_name}")
    builder = FeatureCacheBuilder(
        dataset,
        encoder,
        _resolve(config, "cache_root"),
        dataset_name=config["dataset"]["name"],
        dataset_version=config["dataset"]["version"],
        feature_dtype=config["cache"]["feature_dtype"],
        batch_size=int(config["cache"]["batch_size"]),
        decode_workers=int(config["cache"].get("decode_workers", 1)),
    )
    return builder.build(
        overwrite=overwrite,
        sequence_limit=sequence_limit,
        shard_count=shard_count,
        shard_index=shard_index,
    )


def verify_encoder(config: dict[str, Any]) -> dict[str, Any]:
    project_root = Path(config["_project_root"])
    dataset = Stage0Dataset(project_root, _resolve(config, "raw_data_root"))
    encoder_name = config["encoder"].get("name")
    if encoder_name == "dinov2_vits14":
        encoder = DinoV2SmallGlobalEncoder(
            DinoV2Config.from_mapping(config["encoder"], project_root)
        )
    elif encoder_name == "dinov3_vits16":
        encoder = DinoV3SmallGlobalEncoder(
            DinoV3Config.from_mapping(config["encoder"], project_root)
        )
    elif encoder_name == "torchvision_resnet50_imagenet1k_v2":
        encoder = ResNet50ImageNetV2Encoder(
            ResNet50Config.from_mapping(config["encoder"], project_root)
        )
    else:
        raise ValueError(f"unsupported feature encoder: {encoder_name}")
    return validate_encoder_reproducibility(
        dataset,
        encoder,
        _resolve(config, "cache_root") / "encoder_validation.json",
        sample_frames=int(config["cache"]["batch_size"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "verify-encoder", "build", "validate")
    )
    parser.add_argument(
        "--config", default="configs/features/dinov2_vits14_global.yaml"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sequence-limit", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    config = load_feature_config(args.config)
    if args.command == "prepare":
        if (
            args.overwrite
            or args.sequence_limit is not None
            or args.shard_count != 1
            or args.shard_index != 0
        ):
            parser.error("prepare does not accept build selection arguments")
        if config["encoder"].get("name") != "dinov2_vits14":
            parser.error("prepare is only available for DINOv2; DINOv3 weights are license-gated")
        report = prepare_dinov2_assets(
            DinoV2Config.from_mapping(config["encoder"], Path(config["_project_root"]))
        )
    elif args.command == "verify-encoder":
        if (
            args.overwrite
            or args.sequence_limit is not None
            or args.shard_count != 1
            or args.shard_index != 0
        ):
            parser.error("verify-encoder does not accept build selection arguments")
        report = verify_encoder(config)
    elif args.command == "build":
        report = build_cache(
            config,
            overwrite=args.overwrite,
            sequence_limit=args.sequence_limit,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        )
    else:
        if (
            args.overwrite
            or args.sequence_limit is not None
            or args.shard_count != 1
            or args.shard_index != 0
        ):
            parser.error("validate does not accept build selection arguments")
        report = validate_feature_cache(
            _resolve(config, "cache_root"),
            _resolve(config, "preprocessed_root"),
            Path(config["_project_root"]) / "02_benchmark_samples",
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("failure_count", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
