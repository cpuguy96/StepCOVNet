"""Public-API tests for stepcovnet.itgpt.arch_families.itgpt_v2."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import itgpt_v2


class ItgptV2Test(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in itgpt_v2.__all__))
        for sym in itgpt_v2.__all__:
            self.assertTrue(hasattr(itgpt_v2, sym), sym)

    def test_itgpt_v2_forward_and_config(self) -> None:
        mdl = itgpt_v2.ItgptPlacementV2(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 2, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 2, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 2),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 2, 48))
        self.assertEqual(mdl.model_config()["arch"], "itgpt_v2")


if __name__ == "__main__":
    unittest.main()
