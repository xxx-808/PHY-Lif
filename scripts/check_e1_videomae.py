"""Pre-cache real RGB VideoMAE forward and frozen-parameter engineering audit."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from physbelief.models.visual import VideoPooledGaussian
from physbelief.vision.mvit_v2_s_cache import collect_authorized_cutoffs
from physbelief.vision.videomae import VideoMAEVideoEncoder
from physbelief.vision.videomae_cache import ARTIFACT, load_config
from physbelief.vision.vjepa21_cache import _decode, _frame_records, _load_source_payloads


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    root = Path.cwd()
    torch.set_num_threads(4)
    encoder = VideoMAEVideoEncoder(load_config(root, "cuda:0"))
    before = state_hash(encoder._model)
    row = collect_authorized_cutoffs(root)[0]
    records = _frame_records(root, row["participant"], row["sequence"])
    ids = list(range(row["history_start_frame"], row["history_end_frame"] + 1))
    payloads, _ = _load_source_payloads(root.parent / "Phy-data", records[ids[0]]["rgb_path"])
    frames = [_decode(payloads[i]) for i in ids]
    clip = encoder.preprocess(frames).unsqueeze(0)
    started = time.perf_counter()
    tokens = encoder.tokens_preprocessed(clip)
    pooled = tokens.float().mean(1).cpu().numpy()
    actual = encoder.encode([frames])
    repeated = encoder.encode([frames])
    head = VideoPooledGaussian(768, (256, 128), dropout=0.1, minimum_scale=0.001)
    # Copy inference tensors into ordinary training tensors at the frozen-cache boundary.
    location, scale = head(
        torch.tensor(actual.copy()).unsqueeze(1), torch.ones(1, 1, dtype=torch.bool)
    )
    (location.square() + scale.square()).mean().backward()
    after = state_hash(encoder._model)
    result = {
        "participant": row["participant"],
        "sequence": row["sequence"],
        "history_frame_ids": ids,
        "cutoff": row["cutoff_frame"],
        "input_shape": list(clip.shape),
        "tokens_shape": list(tokens.shape),
        "feature_shape": list(actual.shape),
        "feature_finite": bool(np.isfinite(actual).all()),
        "unmasked": True,
        "mean_pool_max_abs": float(np.max(np.abs(actual - pooled))),
        "repeat_max_abs": float(np.max(np.abs(actual - repeated))),
        "frozen_state_before": before,
        "frozen_state_after": after,
        "encoder_gradients_absent": all(p.grad is None for p in encoder._model.parameters()),
        "head_gradients_finite": all(
            p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters()
        ),
        "backbone_parameters": encoder.parameter_count,
        "runtime": encoder.runtime_metadata,
        "loading_audit": encoder.loading_audit,
        "processor": encoder._processor.to_dict(),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    result["status"] = (
        "pass"
        if (
            before == after
            and result["mean_pool_max_abs"] == 0
            and result["repeat_max_abs"] == 0
            and result["feature_finite"]
            and result["encoder_gradients_absent"]
            and result["head_gradients_finite"]
        )
        else "fail"
    )
    destination = root / ARTIFACT / "engineering/real_clip_forward.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["loading_audit", "processor"]}, indent=2
        )
    )
    if result["status"] != "pass":
        raise RuntimeError("VideoMAE engineering gate failed")


if __name__ == "__main__":
    main()
