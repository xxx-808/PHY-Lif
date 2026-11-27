"""Reusable source, environment, configuration, and artifact provenance capture."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROVENANCE_SCHEMA_VERSION = "physbelief-run-provenance-v2"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative(path, root),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


LOCAL_CONFIG_SUFFIXES = (".local.yaml", ".local.yml")


def _is_private_local_config(path: Path, root: Path) -> bool:
    """Machine-specific configs (git-ignored) must not change the source identity."""
    relative = path.relative_to(root).as_posix()
    return relative.startswith("configs/local/") or path.name.endswith(LOCAL_CONFIG_SUFFIXES)


def _source_paths(root: Path) -> list[Path]:
    paths: set[Path] = set()
    for pattern in ("src/**/*.py", "configs/**/*.yaml", "configs/**/*.yml"):
        paths.update(
            path
            for path in root.glob(pattern)
            if path.is_file() and not _is_private_local_config(path, root)
        )
    for path in (root / "pyproject.toml",):
        if path.is_file():
            paths.add(path)
    paths.update(path for path in (root / "requirements").glob("*.txt") if path.is_file())
    return sorted(paths)


def _git_provenance(root: Path) -> dict[str, Any]:
    try:
        top_level = Path(
            subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        ).resolve()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        patch = subprocess.run(
            ["git", "diff", "--binary", "--no-ext-diff", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return {
            "available": True,
            "top_level": str(top_level),
            "commit": commit,
            "dirty": bool(status.strip()),
            "status_porcelain": status.splitlines(),
            "tracked_patch": patch,
            "tracked_patch_sha256": hashlib.sha256(patch.encode("utf-8")).hexdigest(),
        }
    except (FileNotFoundError, subprocess.SubprocessError):
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "status_porcelain": [],
            "tracked_patch": None,
            "tracked_patch_sha256": None,
            "limitation": "Git metadata is unavailable; no historical revision is inferred.",
        }


def capture_source_provenance(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    files = [_file_record(path, root) for path in _source_paths(root)]
    return {
        "git": _git_provenance(root),
        "snapshot_kind": "file_level_sha256",
        "snapshot_file_count": len(files),
        "snapshot_hash": _canonical_hash(files),
        "files": files,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _backend_flag(value: Any) -> bool | str | None:
    try:
        return bool(value()) if callable(value) else bool(value)
    except (AttributeError, RuntimeError):
        return None


def capture_environment_provenance() -> dict[str, Any]:
    from physbelief import __version__

    try:
        import torch
    except ModuleNotFoundError:
        torch = None
    packages = {
        name: _package_version(name)
        for name in (
            "numpy",
            "Pillow",
            "pyarrow",
            "PyYAML",
            "torch",
            "torchvision",
            "timm",
            "einops",
            "decord",
            "opencv-python-headless",
            "xformers",
            "flash-attn",
        )
    }
    output: dict[str, Any] = {
        "python": platform.python_version(),
        "physbelief_source_version": __version__,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "xformers_available": importlib.util.find_spec("xformers") is not None,
        "flash_attention_package_available": importlib.util.find_spec("flash_attn")
        is not None,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "CUBLAS_WORKSPACE_CONFIG",
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_TF32_OVERRIDE",
                "PYTORCH_CUDA_ALLOC_CONF",
            )
        },
    }
    if torch is None:
        output["torch_runtime"] = None
        return output
    cuda_available = torch.cuda.is_available()
    output["torch_runtime"] = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": cuda_available,
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "gpus": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count() if cuda_available else 0)
        ],
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "attention_backends": {
            "flash_sdp_enabled": _backend_flag(
                getattr(torch.backends.cuda, "flash_sdp_enabled", None)
            ),
            "math_sdp_enabled": _backend_flag(
                getattr(torch.backends.cuda, "math_sdp_enabled", None)
            ),
            "mem_efficient_sdp_enabled": _backend_flag(
                getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", None)
            ),
            "cudnn_sdp_enabled": _backend_flag(
                getattr(torch.backends.cuda, "cudnn_sdp_enabled", None)
            ),
        },
    }
    return output


def capture_dependency_provenance(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    candidates = [
        *sorted((root / "requirements").glob("*.txt")),
        *(root / name for name in ("uv.lock", "poetry.lock", "Pipfile.lock")),
    ]
    lockfiles = [_file_record(path, root) for path in candidates if path.is_file()]
    return {
        "lockfiles": lockfiles,
        "lockfile_set_hash": _canonical_hash(lockfiles),
        "environment": capture_environment_provenance(),
    }


@lru_cache(maxsize=64)
def _cached_file_record(path_text: str, root_text: str) -> dict[str, Any]:
    return _file_record(Path(path_text), Path(root_text))


def capture_file_set(paths: Iterable[str | Path], project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    records = []
    for value in paths:
        path = Path(value)
        path = path if path.is_absolute() else root / path
        if path.is_file():
            records.append(_cached_file_record(str(path.resolve()), str(root)))
    records.sort(key=lambda row: row["path"])
    return {"files": records, "set_hash": _canonical_hash(records)}


def _resolve_encoder_config(
    root: Path, preprocessing_config_path: str | Path | None
) -> Path | None:
    if preprocessing_config_path is not None:
        path = Path(preprocessing_config_path)
        return path if path.is_absolute() else (root / path).resolve()
    default = root / "configs/features/dinov2_vits14_global.yaml"
    return default if default.is_file() else None


def capture_pretrained_provenance(
    project_root: str | Path,
    preprocessing_config_path: str | Path | None,
) -> dict[str, Any] | None:
    root = Path(project_root).resolve()
    config_path = _resolve_encoder_config(root, preprocessing_config_path)
    if config_path is None or not config_path.is_file():
        return None
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    encoder = raw.get("encoder", {})
    cache = raw.get("cache", {})
    weights_path = Path(encoder.get("weights_path", ""))
    weights_path = weights_path if weights_path.is_absolute() else root / weights_path
    source_dir = Path(encoder.get("source_dir", ""))
    source_dir = source_dir if source_dir.is_absolute() else root / source_dir
    actual_weights_hash = sha256_file(weights_path) if weights_path.is_file() else None
    source_commit = None
    source_clean = None
    if source_dir.is_dir():
        try:
            source_commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=source_dir,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            source_clean = not subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=source_dir,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (FileNotFoundError, subprocess.SubprocessError):
            source_commit = None
            source_clean = None
    variant = str(encoder.get("name", ""))
    implementation_name = "dinov3.py" if variant.startswith("dinov3") else "dinov2.py"
    implementation = root / "src/physbelief/vision" / implementation_name
    preprocessing = encoder.get("preprocessing")
    if not isinstance(preprocessing, Mapping):
        preprocessing = {
            "version": "dinov2-eval-256-center224-imagenet-v1",
            "color_space": "RGB",
            "resize_shorter_edge": encoder.get("resize_shorter_edge"),
            "resize_interpolation": "bicubic",
            "center_crop": encoder.get("crop_size"),
            "input_scale": "uint8_to_float32_div_255",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "output": "x_norm_clstoken",
        }
    return {
        "configuration": _file_record(config_path, root),
        "variant": variant,
        "license_id": encoder.get("license_id"),
        "source_repository": encoder.get("source_repository"),
        "declared_source_revision": encoder.get("source_revision"),
        "actual_source_revision": source_commit,
        "source_worktree_clean": source_clean,
        "checkpoint_source": encoder.get("weights_source"),
        "checkpoint_path": _relative(weights_path, root),
        "declared_checkpoint_sha256": encoder.get("weights_sha256"),
        "actual_checkpoint_sha256": actual_weights_hash,
        "checkpoint_hash_matches": bool(encoder.get("weights_sha256"))
        and actual_weights_hash == encoder.get("weights_sha256"),
        "feature_strategy": encoder.get("feature_strategy"),
        "feature_dim": encoder.get("feature_dim"),
        "preprocessing": dict(preprocessing),
        "inference": {
            "device": encoder.get("device"),
            "batch_autocast": encoder.get("batch_autocast"),
            "cache_dtype": cache.get("feature_dtype"),
        },
        "implementation": (
            _file_record(implementation, root) if implementation.is_file() else None
        ),
    }


def capture_run_provenance(
    project_root: str | Path,
    *,
    configuration_path: str | Path,
    configuration_hash: str,
    protocol_version: str,
    task_configuration: Mapping[str, Any],
    manifest_paths: Iterable[str | Path],
    training_configuration: Mapping[str, Any],
    seed: int,
    preprocessing_config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_path = Path(configuration_path).resolve()
    precision = {
        key: value
        for key, value in training_configuration.items()
        if key in {"mixed_precision", "autocast_dtype", "precision"}
    }
    numerical_precision = training_configuration.get("numerical_precision")
    if isinstance(numerical_precision, Mapping):
        precision["numerical_precision"] = dict(numerical_precision)
    for value in training_configuration.values():
        if isinstance(value, Mapping):
            for key in ("autocast_dtype", "precision"):
                if key in value:
                    precision[key] = value[key]
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "project_root": str(root),
        "source": capture_source_provenance(root),
        "configuration": {
            **_file_record(config_path, root),
            "canonical_hash": configuration_hash,
        },
        "task_protocol": {
            "version": protocol_version,
            "task_configuration": dict(task_configuration),
            "task_hash": _canonical_hash(task_configuration),
        },
        "manifests": capture_file_set(manifest_paths, root),
        "dependencies": capture_dependency_provenance(root),
        "pretrained_model": capture_pretrained_provenance(
            root, preprocessing_config_path
        ),
        "randomness_and_precision": {
            "seed": seed,
            "precision": precision,
            "deterministic_settings": capture_environment_provenance().get(
                "torch_runtime"
            ),
        },
        "artifacts": {"status": "pending_write", "files": [], "set_hash": None},
    }


def capture_artifact_hashes(
    artifact_dir: str | Path, project_root: str | Path
) -> dict[str, Any]:
    directory = Path(artifact_dir).resolve()
    root = Path(project_root).resolve()
    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and path.name != "run.json"
        and not path.name.endswith(".tmp")
    ]
    records = [_file_record(path, root) for path in files]
    return {
        "status": "complete",
        "files": records,
        "set_hash": _canonical_hash(records),
    }
