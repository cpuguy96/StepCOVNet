"""Public-API tests for stepcovnet.itgpt.arch_families.unet_bigru."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import unet_bigru


class UnetBigruTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in unet_bigru.__all__))
        for sym in unet_bigru.__all__:
            self.assertTrue(hasattr(unet_bigru, sym), sym)

    def test_stage1_subbeat_unet_bigru_forward(self) -> None:
        mdl = unet_bigru.Stage1SubBeatUNetBiGRU(
            d_sub24=8,
            d_sub6=8,
            d_beat=16,
            gru_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            cond_dim=8,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 2, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[130.0]]),
            "difficulty": torch.tensor([[7.0]]),
            "transient": torch.randn(
                1, 2, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 2),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 2, 48))
        self.assertEqual(mdl.model_config()["arch"], "subbeat_unet_bigru")


if __name__ == "__main__":
    unittest.main()
