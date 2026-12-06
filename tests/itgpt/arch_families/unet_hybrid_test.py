"""Public-API tests for stepcovnet.itgpt.arch_families.unet_hybrid."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import unet_hybrid


class UnetHybridTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in unet_hybrid.__all__))
        for sym in unet_hybrid.__all__:
            self.assertTrue(hasattr(unet_hybrid, sym), sym)

    def test_hybrid_unet_bigla_and_deltanet_forward(self) -> None:
        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 4, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 4),
        }
        common_kw: dict[str, object] = {
            "d_sub24": 8,
            "d_sub6": 8,
            "d_beat": 16,
            "n_heads": 2,
            "n_layers": 1,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.0,
            "cond_dim": 8,
            "gla_chunk_size": 2,
            "feature_dim": 16,
        }
        for cls in (
            unet_hybrid.Stage1HybridUNetBiGLA,
            unet_hybrid.Stage1HybridUNetDeltaNet,
        ):
            mdl = cls(**common_kw).eval()  # type: ignore[arg-type]
            logits, _aux = mdl.forward_with_aux(inputs)
            self.assertEqual(tuple(logits.shape), (1, 4, 48))


if __name__ == "__main__":
    unittest.main()
