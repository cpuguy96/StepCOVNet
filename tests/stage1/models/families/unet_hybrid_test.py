from __future__ import annotations

import unittest

import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.families import unet_hybrid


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

        base_kw: dict[str, object] = {
            "d_sub24": 8,
            "d_sub6": 8,
            "d_beat": 16,
            "n_heads": 2,
            "n_layers": 1,
            "gla_chunk_size": 2,
        }
        for bad in (
            {"n_heads": 3},
            {"d_beat": 12, "n_heads": 4},
            {"n_layers": 0},
            {"drop_path_rate": 1.0},
            {"conformer_interval": -1},
            {"gla_chunk_size": 0},
        ):
            with self.assertRaises(ValueError):
                unet_hybrid.Stage1HybridUNetBiGLA(**{**base_kw, **bad})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
