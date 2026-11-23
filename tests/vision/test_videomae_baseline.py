"""VideoMAE-specific checks against the checkpoint and independent processor calls."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from physbelief.experiments.protocols import load_experiment_protocol
from physbelief.models.visual import VideoPooledGaussian
from physbelief.vision.videomae import ChannelFirstCacheAdapter, VideoMAEVideoEncoder
from physbelief.vision.videomae_cache import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def encoder():
    torch.set_num_threads(4)
    return VideoMAEVideoEncoder(load_config(ROOT, "cpu"))


def test_checkpoint_has_no_missing_encoder_weights_and_no_decoder(encoder):
    assert encoder.loading_audit["missing_keys"] == []
    assert encoder.loading_audit["mismatched_keys"] == []
    assert encoder.loading_audit["encoder_tensors_verified"] == 184
    assert encoder.loading_audit["all_encoder_tensors_equal_checkpoint"]
    assert sum(p.numel() for p in encoder._model.parameters()) == 86_227_200
    assert not encoder._model.training
    assert all(not p.requires_grad for p in encoder._model.parameters())
    assert not hasattr(encoder._model, "decoder")
    assert not hasattr(encoder._model.embeddings, "cls_token")
    assert encoder._model.layernorm is not None


def test_processor_preserves_rgb_and_frame_order(encoder):
    from transformers import AutoImageProcessor

    frames = [np.full((240, 320, 3), [i * 8, 32, 192], dtype=np.uint8) for i in range(16)]
    clip = encoder.preprocess(frames)
    reference = AutoImageProcessor.from_pretrained(
        encoder.config.weights_path.parent, local_files_only=True
    )(frames, return_tensors="pt").pixel_values[0]
    assert clip.shape == (16, 3, 224, 224)
    assert torch.equal(clip, reference)
    np.testing.assert_allclose(
        clip[:, 0, 0, 0].numpy(), (np.arange(16) * 8 / 255 - 0.485) / 0.229, atol=5e-7
    )
    assert torch.equal(encoder.preprocess(frames[::-1]), clip.flip(0))
    with pytest.raises(ValueError, match="exactly 16"):
        encoder.preprocess(frames[:-1])


def test_unmasked_interface_and_mean_over_every_token(encoder):
    # Capture the exact real-model call contract without repeating an expensive CPU forward.
    class Output:
        last_hidden_state = torch.arange(1568 * 768).reshape(1, 1568, 768).float()

    class Model:
        def __call__(self, *, pixel_values, bool_masked_pos, return_dict):
            assert pixel_values.shape == (1, 16, 3, 224, 224)
            assert bool_masked_pos is None and return_dict is True
            return Output()

    actual_model = encoder._model
    try:
        encoder._model = Model()
        actual = encoder.encode_preprocessed(torch.zeros(1, 16, 3, 224, 224))
    finally:
        encoder._model = actual_model
    np.testing.assert_array_equal(actual, Output.last_hidden_state.mean(1).numpy())
    assert not np.array_equal(actual, Output.last_hidden_state[:, 0].numpy())
    with pytest.raises(ValueError, match="B,16,3"):
        encoder.tokens_preprocessed(torch.zeros(1, 3, 16, 224, 224))


def test_existing_cache_layout_is_transposed_once():
    class Encoder:
        def encode_preprocessed(self, clips):
            return clips

    clip = torch.arange(2 * 3 * 16).reshape(2, 3, 16, 1, 1)
    result = ChannelFirstCacheAdapter(Encoder()).encode_preprocessed(clip)
    assert result.shape == (2, 16, 3, 1, 1)
    assert result[1, 15, 2].item() == clip[1, 2, 15].item()


def test_checkpoint_corruption_and_wrong_revision_fail_closed(encoder, tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"invalid encoder")
    with pytest.raises(RuntimeError, match="checksum"):
        VideoMAEVideoEncoder(replace(encoder.config, weights_path=path))
    with pytest.raises(ValueError, match="revision"):
        VideoMAEVideoEncoder(replace(encoder.config, source_revision="main"))


def test_shared_gaussian_head_and_protocol_match_mvit():
    protocol = load_experiment_protocol(ROOT / "configs/experiments/e1_videomae_vitb_video.yaml")
    reference = load_experiment_protocol(ROOT / "configs/experiments/e1_mvit_v2_s_video.yaml")
    for name in ["training", "task", "evaluation", "folds", "calibration"]:
        assert getattr(protocol, name) == getattr(reference, name)
    assert protocol.run["seeds"] == [0, 1, 2]
    head = VideoPooledGaussian(768, (256, 128), dropout=0.1, minimum_scale=0.001)
    location, scale = head(torch.randn(3, 1, 768), torch.ones(3, 1, dtype=torch.bool))
    (location.square() + scale.square()).mean().backward()
    assert sum(p.numel() for p in head.parameters()) == 230018
    assert bool((scale > 0).all())
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters())
