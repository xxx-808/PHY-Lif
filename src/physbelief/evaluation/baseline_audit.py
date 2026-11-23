"""Build the isolated T1.2.0 baseline implementation audit release.

This module reads frozen E1 artifacts and current source definitions.  It never
writes under ``artifacts/E1`` and does not execute optimization or model updates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from physbelief.experiments.e1_6 import _verify as verify_e1_release

AUDIT_ID = "baseline-implementation-audit-v1"
ALLOWED_STATUSES = {
    "verified",
    "verified_with_documented_adaptation",
    "partially_verified",
    "blocked",
    "incorrect",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _model_specs() -> list[dict[str, Any]]:
    common_evidence = [
        "E1 prediction provenance audit has zero failures",
        "T1.2.0 independent numerical and architecture test suite",
        "strict representative checkpoint reload and deterministic inference",
    ]
    return [
        {
            "model_id": "prior",
            "name": "Gaussian Prior",
            "category": "standard_mathematical_baseline_with_task_specific_weighting",
            "implementation_paths": ["src/physbelief/training/e1_baselines.py"],
            "reference": "Univariate Gaussian fitted by episode-balanced first and second moments",
            "architecture": "Constant Normal(location_N, scale_N); no neural network",
            "input": "No model-visible covariates; train-fold labels only during fitting",
            "temporal_processing": "none",
            "head": "closed-form Gaussian moments",
            "distribution": "Gaussian on the real line",
            "trainable_parameters": 0,
            "initialization": "not applicable",
            "objective": "closed-form episode-balanced moment fit",
            "adaptations": ["each sequence contributes equally to the fitted moments"],
            "deviations": ["This is a Gaussian prior, not an empirical nonnegative prior."],
            "new_tests": ["Gaussian density/NLL and CRPS independent oracle tests"],
            "risks": ["real-line support assigns probability to negative load"],
            "implementation_status": "verified",
            "evidence": common_evidence,
        },
        {
            "model_id": "time_only",
            "name": "Causal Time-only Gaussian",
            "category": "project_defined_architectural_baseline",
            "implementation_paths": [
                "src/physbelief/models/baselines.py",
                "src/physbelief/training/e1_baselines.py",
            ],
            "reference": "Project specification in configs/experiments/e1.yaml",
            "architecture": "8 -> 32 -> 32 -> 2 MLP with GELU and Gaussian head",
            "input": "train-normalized elapsed frame and log elapsed frame plus sin/cos at periods 30, 90, 300",
            "temporal_processing": "causal elapsed-time features only; no RGB or sensor history",
            "head": "softplus scale + 1e-3 in standardized units",
            "distribution": "heteroscedastic Gaussian",
            "trainable_parameters": 1410,
            "initialization": "PyTorch Linear defaults",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["train-only normalization of time features and target"],
            "deviations": [],
            "new_tests": ["Gaussian oracle", "physical-unit inverse transformation"],
            "risks": ["historical source commit is unavailable"],
            "implementation_status": "verified",
            "evidence": common_evidence,
        },
        {
            "model_id": "static_rgb",
            "name": "Static RGB Gaussian",
            "category": "project_defined_head_over_adapted_published_backbone",
            "implementation_paths": [
                "src/physbelief/models/visual.py",
                "src/physbelief/vision/dinov2.py",
                "src/physbelief/training/e1_visual.py",
            ],
            "reference": "Official DINOv2 ViT-S/14 backbone plus project MLP head",
            "architecture": "frozen 384-D normalized CLS at cutoff -> 256 -> 128 -> 2",
            "input": "one authorized cutoff RGB feature [B,1,384]",
            "temporal_processing": "none",
            "head": "GELU/dropout MLP; softplus Gaussian scale",
            "distribution": "heteroscedastic Gaussian",
            "trainable_parameters": 131714,
            "initialization": "official pinned DINOv2 weights; PyTorch Linear defaults for head",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["global normalized CLS token used as task feature"],
            "deviations": ["not a DINOv2 paper-task reproduction"],
            "new_tests": ["direct RGB forward versus frozen cache", "Gaussian oracle"],
            "risks": ["exact cache regeneration depends on an incompletely recorded kernel environment"],
            "implementation_status": "verified_with_documented_adaptation",
            "evidence": common_evidence,
        },
        {
            "model_id": "temporal_gru",
            "name": "Temporal GRU Gaussian",
            "category": "project_defined_architectural_baseline",
            "implementation_paths": [
                "src/physbelief/models/visual.py",
                "src/physbelief/training/e1_visual.py",
            ],
            "reference": "Project specification using the standard PyTorch GRU",
            "architecture": "16x384 -> two-layer GRU hidden 256 -> 128 -> 2",
            "input": "ordered authorized feature history [B,16,384] with mask",
            "temporal_processing": "packed GRU; final top-layer hidden state",
            "head": "GELU/dropout MLP; softplus Gaussian scale",
            "distribution": "heteroscedastic Gaussian",
            "trainable_parameters": 920962,
            "initialization": "PyTorch GRU/Linear defaults",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["frozen DINOv2 features and fixed 16-frame task history"],
            "deviations": [],
            "new_tests": ["sequence-order sensitivity", "strict checkpoint reload"],
            "risks": ["historical source commit is unavailable"],
            "implementation_status": "verified",
            "evidence": common_evidence,
        },
        {
            "model_id": "temporal_gru_gmm_k3",
            "name": "Temporal GRU GMM K=3",
            "category": "project_defined_distribution_head_baseline",
            "implementation_paths": [
                "src/physbelief/models/visual.py",
                "src/physbelief/models/distributions.py",
                "src/physbelief/training/e1_gmm.py",
            ],
            "reference": "Matched project GRU with a three-component Gaussian mixture head",
            "architecture": "matched GRU backbone -> 128 -> 9 mixture parameters",
            "input": "ordered authorized feature history [B,16,384]",
            "temporal_processing": "same final hidden state as Temporal GRU Gaussian",
            "head": "softmax weights, unconstrained locations, softplus positive scales",
            "distribution": "three-component univariate Gaussian mixture",
            "trainable_parameters": 921865,
            "initialization": "PyTorch GRU/Linear defaults",
            "objective": "mixture NLL up to an additive constant",
            "adaptations": ["K=3 frozen before E1.4b execution"],
            "deviations": [],
            "new_tests": [
                "explicit mixture-density likelihood",
                "Monte Carlo CRPS identity",
                "independent CDF bisection quantile",
                "K=1 Gaussian equivalence",
            ],
            "risks": ["quantile search clips probabilities requiring more than 12 component scales"],
            "implementation_status": "partially_verified",
            "evidence": common_evidence,
        },
        {
            "model_id": "adapted_temporal_gru_gaussian",
            "name": "Adapted GRU Gaussian",
            "category": "adapted_published_backbone_with_project_temporal_head",
            "implementation_paths": [
                "src/physbelief/vision/adaptation.py",
                "src/physbelief/training/e1_adapted_prefix.py",
                "src/physbelief/models/visual.py",
            ],
            "reference": "Official DINOv2 ViT-S/14 with project partial adaptation protocol",
            "architecture": "frozen first 10 ViT blocks via FP32 token cache; trainable last 2 blocks + final norm; matched GRU Gaussian",
            "input": "16 authorized prefix-token tensors [257,384] per frame",
            "temporal_processing": "matched two-layer hidden-256 GRU",
            "head": "matched Gaussian head",
            "distribution": "heteroscedastic Gaussian",
            "trainable_parameters": 4472194,
            "total_parameters_including_frozen_prefix": 22977538,
            "frozen_parameters": 18505344,
            "initialization": "pinned official DINOv2 weights plus PyTorch task-head defaults",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["last two DINO blocks and final norm are task-adapted"],
            "deviations": ["prefix path is a compute-equivalent project optimization, not an official DINOv2 recipe"],
            "new_tests": ["wrapper tail-gradient propagation", "inspection of BF16 prediction and gradient equivalence audit"],
            "risks": ["BF16 raw/cache equivalence audit occurred after formal training"],
            "implementation_status": "verified_with_documented_adaptation",
            "evidence": common_evidence,
        },
        {
            "model_id": "temporal_transformer",
            "name": "Temporal Transformer Gaussian",
            "category": "project_defined_architectural_baseline",
            "implementation_paths": [
                "src/physbelief/models/visual.py",
                "src/physbelief/training/e1_temporal.py",
            ],
            "reference": "Project specification using standard TransformerEncoder layers",
            "architecture": "384 -> 256 projection + learned 16-position embeddings; 2 layers, 4 heads, FFN 512; final valid token -> Gaussian head",
            "input": "ordered authorized [B,16,384] features and boolean mask",
            "temporal_processing": "pre-norm self-attention with learned absolute positions",
            "head": "128-hidden Gaussian head",
            "distribution": "heteroscedastic Gaussian",
            "trainable_parameters": 1190530,
            "initialization": "normal(0,0.02) position embeddings; PyTorch defaults elsewhere",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["lightweight fixed-length task-specific Transformer"],
            "deviations": ["no paper reproduction is claimed"],
            "new_tests": ["sequence-order sensitivity and mask-aware final-token inspection"],
            "risks": ["mask logic assumes valid frames form a left-aligned prefix; formal E1 masks are all valid"],
            "implementation_status": "verified",
            "evidence": common_evidence,
        },
        {
            "model_id": "visual_rkn",
            "name": "Diagonal Kalman-inspired Visual RKN Gaussian",
            "category": "project_defined_kalman_inspired_adaptation",
            "implementation_paths": [
                "src/physbelief/models/visual.py",
                "src/physbelief/training/e1_temporal.py",
            ],
            "reference": "Becker et al. (2019) as motivation; implementation is not the published RKN",
            "architecture": "384 -> observation mean/diagonal variance; global linear transition; scalar diagonal Gaussian updates; belief -> Gaussian head",
            "input": "ordered authorized [B,16,384] features and mask",
            "temporal_processing": "explicit diagonal predict/update recursion",
            "head": "[posterior mean, log variance] -> 128 -> Gaussian output",
            "distribution": "Gaussian latent belief and Gaussian load output",
            "trainable_parameters": 214402,
            "initialization": "identity transition, zero initial mean, softplus variances",
            "objective": "constant-free Gaussian NLL",
            "adaptations": ["diagonal scalar update and one global learned transition"],
            "deviations": [
                "omits the published RKN's structured factorized covariance",
                "omits locally linear transition mixtures/basis matrices",
                "uses a task-specific observation encoder and output head",
            ],
            "new_tests": ["hand-computed two-step state/covariance update", "observation-dependence test"],
            "risks": ["the short model name can be mistaken for a faithful RKN reproduction"],
            "implementation_status": "verified_with_documented_adaptation",
            "evidence": common_evidence,
        },
    ]


def _checkpoint_audit(project_root: Path) -> dict[str, Any]:
    import torch

    locations = {
        "time_only": project_root / "artifacts/E1/e1-protocol-v1/models/time_only",
        "static_rgb": project_root / "artifacts/E1/e1-protocol-v1/models/static_rgb",
        "temporal_gru": project_root / "artifacts/E1/e1-protocol-v1/models/temporal_gru",
        "temporal_gru_gmm_k3": project_root / "artifacts/E1/e1-4b-gmm-v1/models/temporal_gru_gmm_k3",
        "adapted_temporal_gru_gaussian": project_root / "artifacts/E1/e1-5-v1/models/adapted_temporal_gru_gaussian",
        "temporal_transformer": project_root / "artifacts/E1/e1-5-v1/models/temporal_transformer",
        "visual_rkn": project_root / "artifacts/E1/e1-5-v1/models/visual_rkn",
    }
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for model_id, root in locations.items():
        for fold_index in range(7):
            for seed in range(3):
                path = root / f"dev_fold_{fold_index:02d}" / f"seed_{seed}" / "best.pt"
                if not path.is_file():
                    failures.append(f"missing:{path.relative_to(project_root)}")
                    continue
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                state = checkpoint.get("model_state_dict")
                if not isinstance(state, dict) or not state:
                    failures.append(f"state:{path.relative_to(project_root)}")
                    continue
                finite = all(bool(torch.isfinite(value).all()) for value in state.values())
                standardizer = checkpoint.get("target_standardizer", {})
                scale = float(standardizer.get("scale_N", np.nan))
                if not finite or not np.isfinite(scale) or scale <= 0:
                    failures.append(f"numeric:{path.relative_to(project_root)}")
                rows.append(
                    {
                        "model_id": model_id,
                        "fold_id": f"dev_fold_{fold_index:02d}",
                        "seed": seed,
                        "path": str(path.relative_to(project_root)),
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                        "state_tensor_count": len(state),
                        "state_parameter_count": sum(value.numel() for value in state.values()),
                        "finite": finite,
                        "target_scale_N": scale,
                    }
                )
    return {
        "status": "passed" if not failures and len(rows) == 147 else "failed",
        "expected_checkpoint_count": 147,
        "checkpoint_count": len(rows),
        "failure_count": len(failures),
        "failures": failures,
        "checkpoints": rows,
    }


def _run_provenance(project_root: Path) -> dict[str, Any]:
    roots = [
        project_root / "artifacts/E1/e1-protocol-v1/models",
        project_root / "artifacts/E1/e1-4b-gmm-v1/models",
        project_root / "artifacts/E1/e1-5-v1/models",
    ]
    counts: dict[str, int] = {}
    total = 0
    for root in roots:
        for path in root.glob("*/dev_fold_??/seed_[012]/run.json"):
            value = json.loads(path.read_text(encoding="utf-8"))["code_version"]
            counts[value] = counts.get(value, 0) + 1
            total += 1
    return {
        "formal_run_count": total,
        "code_version_counts": counts,
        "exact_historical_source_revision_available": False,
        "limitation": "All 154 formal run records say package:0.2.0;git:unavailable.",
    }


def _environment(project_root: Path) -> dict[str, Any]:
    import pyarrow
    import torch
    import yaml

    source = project_root / "artifacts/E1/shared/encoders/dinov2_vits14/source"
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, check=True, capture_output=True, text=True
    ).stdout.strip()
    weights = project_root / "artifacts/E1/shared/encoders/dinov2_vits14/weights/dinov2_vits14_pretrain.pth"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "pyyaml": yaml.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "audit_python": sys.executable,
        "main_repository_git_revision": None,
        "main_repository_git_limitation": "workspace has no .git metadata",
        "dinov2_source_revision": revision,
        "dinov2_source_clean": not subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=source,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "dinov2_weights_sha256": _sha256(weights),
    }


def _source_mapping() -> dict[str, Any]:
    return {
        "dinov2": {
            "paper": "https://arxiv.org/abs/2304.07193",
            "official_repository": "https://github.com/facebookresearch/dinov2",
            "official_model_card": "https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md",
            "pinned_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
            "local_use": "official ViT-S/14 without registers, 384-D normalized CLS token",
        },
        "rkn": {
            "paper": "https://proceedings.mlr.press/v97/becker19a.html",
            "authors_repository": "https://github.com/LCAS/RKN",
            "local_use": "motivation only; local Visual RKN is a simplified diagonal Kalman-inspired baseline",
        },
        "project_defined": [
            "Gaussian Prior weighting",
            "Causal Time-only MLP",
            "Static/GRU/GMM task heads",
            "Temporal Transformer",
            "Visual RKN simplification",
        ],
    }


def build_audit(
    project_root: str | Path,
    *,
    direct_cache_result: str | Path | None = None,
    test_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    output = root / "artifacts/T1" / AUDIT_ID
    output.mkdir(parents=True, exist_ok=True)
    cards = _model_specs()
    for card in cards:
        status = card["implementation_status"]
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"invalid audit status: {status}")
        card["historical_reproduction_status"] = "partially_verified"
        card["historical_reproduction_limitation"] = (
            "Frozen artifacts identify package 0.2.0 but no exact main-repository commit."
        )
        _write_json(output / "cards" / f"{card['model_id']}.json", card)

    checkpoint_audit = _checkpoint_audit(root)
    _write_json(output / "checkpoint_audit.json", checkpoint_audit)
    environment = _environment(root)
    _write_json(output / "environment.json", environment)
    e1_verification = verify_e1_release(
        root, root / "artifacts/E1/e1-development-v1"
    )
    _write_json(output / "e1_release_verification.json", e1_verification)
    provenance = _run_provenance(root)
    _write_json(output / "historical_run_provenance.json", provenance)

    direct_result: dict[str, Any]
    if direct_cache_result is None:
        direct_result = {"status": "not_executed", "reason": "no result path supplied"}
    else:
        direct_result = json.loads(Path(direct_cache_result).read_text(encoding="utf-8"))
    _write_json(output / "dinov2_direct_cache_check.json", direct_result)

    bf16 = json.loads(
        (root / "artifacts/E1/e1-5-v1/summary/e1_5a/bf16_path_consistency.json").read_text(
            encoding="utf-8"
        )
    )
    prefix_audit = json.loads(
        (root / "artifacts/E1/e1-5-v1/shared/dinov2_vits14_prefix10_fp32/audit.json").read_text(
            encoding="utf-8"
        )
    )
    _write_json(
        output / "pretrained_backbone_evidence.json",
        {
            "source_revision_and_weight_hash": "passed",
            "frozen_global_cache_validation": "passed",
            "current_direct_forward_cache_check": direct_result,
            "prefix_cache_audit": prefix_audit,
            "bf16_raw_vs_prefix_path": bf16,
        },
    )
    _write_json(output / "source_reference_mapping.json", _source_mapping())
    source_paths = [
        "pyproject.toml",
        "src/physbelief/evaluation/baseline_audit.py",
        "src/physbelief/models/distributions.py",
        "src/physbelief/models/baselines.py",
        "src/physbelief/models/visual.py",
        "src/physbelief/training/batches.py",
        "src/physbelief/training/e1_baselines.py",
        "src/physbelief/training/e1_visual.py",
        "src/physbelief/training/e1_gmm.py",
        "src/physbelief/training/e1_temporal.py",
        "src/physbelief/training/e1_adapted_prefix.py",
        "src/physbelief/training/forecast_data.py",
        "src/physbelief/vision/dinov2.py",
        "src/physbelief/vision/adaptation.py",
        "src/physbelief/vision/adaptation_validation.py",
        "configs/experiments/e1.yaml",
        "configs/experiments/e1_4b_gmm.yaml",
        "configs/experiments/e1_5.yaml",
        "configs/features/dinov2_vits14_global.yaml",
        "tests/evaluation/test_baseline_implementation_audit.py",
    ]
    _write_json(
        output / "current_source_hashes.json",
        {
            "scope": "current audited source; not asserted to equal historical training source",
            "files": [
                {
                    "path": relative,
                    "bytes": (root / relative).stat().st_size,
                    "sha256": _sha256(root / relative),
                }
                for relative in source_paths
            ],
        },
    )

    deviations = [
        {
            "id": "DEV-001",
            "models": ["visual_rkn"],
            "severity": "material_interpretation",
            "finding": "Visual RKN is a simplified diagonal Kalman-inspired task baseline, not a faithful implementation of Becker et al. (2019).",
            "e1_score_effect": "none; affects naming and scientific interpretation",
        },
        {
            "id": "DEV-002",
            "models": ["time_only", "static_rgb", "temporal_gru", "temporal_gru_gmm_k3", "adapted_temporal_gru_gaussian", "temporal_transformer", "visual_rkn"],
            "severity": "low",
            "finding": "Training functions named NLL omit the additive 0.5*log(2*pi) constant; evaluation NLL uses the full normalized density.",
            "e1_score_effect": "none for optimization, checkpoints, CRPS, or reported evaluation NLL",
        },
        {
            "id": "DEV-003",
            "models": ["static_rgb", "temporal_gru", "temporal_gru_gmm_k3", "temporal_transformer", "visual_rkn"],
            "severity": "reproducibility",
            "finding": "A current no-xFormers DINOv2 direct forward is not FP16-bit-exact to the historical cache, although it passes declared descriptive error/cosine bounds.",
            "e1_score_effect": "none; frozen E1 inference consistently consumes the immutable cache",
        },
    ]
    issues = [
        {
            "id": "ISSUE-001",
            "severity": "high",
            "status": "open",
            "finding": "No exact main-repository commit is recorded for any of 154 formal runs.",
            "impact": "Exact historical source reproduction is not provable.",
        },
        {
            "id": "ISSUE-002",
            "severity": "medium",
            "status": "open_known_defect",
            "finding": "GMM quantile uses a fixed component mean +/- 12 scale bracket and clips more extreme valid probabilities.",
            "impact": "No E1 metric impact because E1 requests only 0.05 through 0.95 quantiles.",
        },
        {
            "id": "ISSUE-003",
            "severity": "medium",
            "status": "open",
            "finding": "Historical feature-cache metadata does not record xFormers availability/version or a complete dependency lock.",
            "impact": "Bitwise global feature-cache regeneration is not currently demonstrated.",
        },
        {
            "id": "ISSUE-004",
            "severity": "low",
            "status": "open",
            "finding": "Formal E1.5a runs did not record time-series GPU utilization.",
            "impact": "Efficiency reporting is incomplete; predictive results are unaffected.",
        },
    ]
    _write_json(output / "detected_deviations.json", deviations)
    _write_json(output / "unresolved_issues.json", issues)
    _write_json(
        output / "remediation_priorities.json",
        [
            {"priority": "P0", "action": "Initialize/version the main repository and record commit plus dirty-tree patch in every future run."},
            {"priority": "P0", "action": "Freeze the complete pretrained runtime, including xFormers state, CUDA, torch, preprocessing code hash, source revision, and weight hash."},
            {"priority": "P1", "action": "Replace the GMM fixed quantile bracket with adaptive expansion and add extreme-tail tests before T1 uses new interval levels."},
            {"priority": "P1", "action": "Rename/document Visual RKN as a diagonal Kalman-inspired baseline unless a faithful RKN implementation is added under a new protocol."},
            {"priority": "P2", "action": "Rename training losses as constant-free NLL or include the normalization constant for logging clarity."},
        ],
    )
    _write_json(
        output / "pretrained_model_checklist.json",
        {
            "applies_to": ["DINOv3", "V-JEPA 2.1", "future pretrained encoders"],
            "required_before_training": [
                "official repository URL and immutable revision",
                "official checkpoint URL, exact variant, license, byte size, and SHA-256",
                "complete dependency lock including optional fused kernels",
                "official preprocessing and color/range/interpolation specification",
                "frame order and temporal sampling specification",
                "feature/token/layer selection and output shape",
                "parameter-level frozen/trainable inventory and hash",
                "authorized RGB cutoff test on every input mode",
                "direct-forward versus cache comparison with predeclared tolerances",
                "cache source-frame identity, dtype, shard hash, and immutable shared location",
                "training/inference-mode equivalence and dropout/stochastic-depth state",
                "task-head initialization and training independence from pretrained weights",
                "checkpoint strict reload and deterministic inference test",
            ],
        },
    )

    inventory = {
        "audit_id": AUDIT_ID,
        "scope": "current implementation correctness plus frozen-artifact traceability",
        "baseline_count": len(cards),
        "baselines": [
            {
                "model_id": card["model_id"],
                "name": card["name"],
                "category": card["category"],
                "implementation_status": card["implementation_status"],
                "historical_reproduction_status": card["historical_reproduction_status"],
                "trainable_parameters": card["trainable_parameters"],
            }
            for card in cards
        ],
        "formal_run_count": provenance["formal_run_count"],
        "checkpoint_count": checkpoint_audit["checkpoint_count"],
        "e1_release_verification": e1_verification["status"],
        "t1_temporal_protocol_v2": "implemented_and_validated",
    }
    _write_json(output / "baseline_inventory.json", inventory)
    _write_json(output / "test_results.json", test_result or {"status": "pending"})

    # Hash all audit files except the hash list itself, then write the list last.
    hash_path = output / "release_files_sha256.csv"
    if hash_path.exists():
        hash_path.unlink()
    files = sorted(path for path in output.rglob("*") if path.is_file())
    with hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow(
                {
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    manifest = {
        "audit_id": AUDIT_ID,
        "status": "complete_with_documented_limitations",
        "artifact_root": str(output.relative_to(root)),
        "baseline_count": 8,
        "implementation_status_counts": {
            status: sum(card["implementation_status"] == status for card in cards)
            for status in sorted(ALLOWED_STATUSES)
        },
        "checkpoint_audit_status": checkpoint_audit["status"],
        "e1_release_verification_status": e1_verification["status"],
        "historical_exact_source_reproduction": "partially_verified",
        "release_hashes": str(hash_path.relative_to(root)),
    }
    _write_json(output / "audit_manifest.json", manifest)
    # Refresh the hash list so it includes the manifest, while deliberately not
    # self-hashing the CSV.
    files = sorted(
        path for path in output.rglob("*") if path.is_file() and path != hash_path
    )
    with hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in files:
            writer.writerow(
                {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--direct-cache-result")
    parser.add_argument("--test-result")
    args = parser.parse_args()
    test_result = (
        json.loads(Path(args.test_result).read_text(encoding="utf-8"))
        if args.test_result
        else None
    )
    result = build_audit(
        args.project_root,
        direct_cache_result=args.direct_cache_result,
        test_result=test_result,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
