"""Public-API tests for stepcovnet.itgpt.arch_families.axial2d."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import axial2d


class Axial2dTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in axial2d.__all__))
        for sym in axial2d.__all__:
            self.assertTrue(hasattr(axial2d, sym), sym)

    def test_stage1_axial2d_forward(self) -> None:
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 4, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 4),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 4, 48))
        self.assertEqual(mdl.model_config()["arch"], "stage1_axial_2d")


if __name__ == "__main__":
    unittest.main()
