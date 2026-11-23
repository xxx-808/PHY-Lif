from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from physbelief.models.visual import (
    AdaptedTemporalGRUGaussian,
    StaticRGBGaussian,
    TemporalGRUGaussian,
    TemporalGRUGaussianMixture,
    TemporalTransformerGaussian,
    VisualRKNGaussian,
    gaussian_mixture_nll,
    gaussian_nll,
)
from physbelief.training.forecast_data import SequenceFeatureBlock


class VisualInputTests(unittest.TestCase):
    def test_sequence_block_requires_complete_ordered_history(self):
        block = SequenceFeatureBlock(
            frames=np.arange(10, 26),
            features=np.zeros((16, 3), dtype=np.float32),
        )
        self.assertEqual(block.history(10, 25).shape, (16, 3))
        with self.assertRaises(KeyError):
            block.history(9, 24)

    def test_static_and_temporal_gaussians_backpropagate(self):
        static = StaticRGBGaussian(8, hidden_dimensions=(4,), dropout=0.0)
        temporal = TemporalGRUGaussian(
            8, hidden_dimension=6, layers=2, dropout=0.0, head_hidden_dimension=4
        )
        static_features = torch.randn(3, 1, 8)
        temporal_features = torch.randn(3, 16, 8)
        static_mask = torch.ones(3, 1, dtype=torch.bool)
        temporal_mask = torch.ones(3, 16, dtype=torch.bool)
        targets = torch.randn(3)
        for model, features, mask in (
            (static, static_features, static_mask),
            (temporal, temporal_features, temporal_mask),
        ):
            location, scale = model(features, mask)
            self.assertTrue(bool((scale > 0).all()))
            loss = gaussian_nll(location, scale, targets)
            loss.backward()
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_matched_temporal_gmm_has_valid_outputs_and_backpropagates(self):
        model = TemporalGRUGaussianMixture(
            8,
            hidden_dimension=6,
            layers=2,
            dropout=0.0,
            head_hidden_dimension=4,
            components=3,
        )
        features = torch.randn(3, 16, 8)
        mask = torch.ones(3, 16, dtype=torch.bool)
        weights, locations, scales = model(features, mask)
        self.assertEqual(weights.shape, (3, 3))
        self.assertEqual(locations.shape, (3, 3))
        self.assertEqual(scales.shape, (3, 3))
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(3))
        self.assertTrue(bool((scales > 0).all()))
        loss = gaussian_mixture_nll(weights, locations, scales, torch.randn(3))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_transformer_and_rkn_gaussians_backpropagate(self):
        features = torch.randn(3, 16, 8)
        mask = torch.ones(3, 16, dtype=torch.bool)
        targets = torch.randn(3)
        transformer = TemporalTransformerGaussian(
            8,
            hidden_dimension=12,
            layers=2,
            attention_heads=3,
            feedforward_dimension=24,
            dropout=0.0,
            head_hidden_dimension=6,
        )
        rkn = VisualRKNGaussian(
            8,
            latent_dimension=6,
            observation_hidden_dimension=10,
            head_hidden_dimension=5,
            dropout=0.0,
        )
        for model in (transformer, rkn):
            location, scale = model(features, mask)
            self.assertTrue(bool(torch.isfinite(location).all()))
            self.assertTrue(bool((scale > 0).all()))
            gaussian_nll(location, scale, targets).backward()
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

        mean, variance, gain = rkn.belief_states(features, mask)
        self.assertEqual(mean.shape, (3, 6))
        self.assertTrue(bool((variance > 0).all()))
        self.assertTrue(bool(((gain > 0) & (gain < 1)).all()))

    def test_adapted_gru_routes_gradients_through_pixel_backbone(self):
        class DummyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = nn.Linear(3, 8)

            def forward(self, pixels):
                return self.projection(pixels.mean(dim=(2, 3)))

        model = AdaptedTemporalGRUGaussian(
            DummyBackbone(),
            8,
            hidden_dimension=6,
            layers=2,
            dropout=0.0,
            head_hidden_dimension=4,
        )
        pixels = torch.randn(20, 3, 4, 4)
        positions = torch.stack((torch.arange(16), torch.arange(4, 20)))
        location, scale = model(pixels, positions)
        gaussian_nll(location, scale, torch.randn(2)).backward()
        self.assertIsNotNone(model.backbone.projection.weight.grad)


if __name__ == "__main__":
    unittest.main()
