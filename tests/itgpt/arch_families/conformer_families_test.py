"""Public-API tests for stepcovnet.itgpt.arch_families.conformer_families."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import conformer_families


class ConformerFamiliesTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in conformer_families.__all__))
        for sym in conformer_families.__all__:
            self.assertTrue(hasattr(conformer_families, sym), sym)

    def test_conformer_models_forward(self) -> None:
        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[145.0]]),
            "difficulty": torch.tensor([[9.0]]),
            "transient": torch.randn(
                1, 4, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 4),
        }
        base_kw: dict[str, object] = {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "cnn_hidden": 4,
            "dropout_rate": 0.0,
            "drop_path_rate": 0.0,
            "cond_dim": 8,
            "d_skip": 4,
            "feature_dim": 16,
        }
        for cls, extra in (
            (conformer_families.Stage1Conformer, {}),
            (conformer_families.Stage1BiGLAConformer, {"gla_chunk_size": 2}),
            (conformer_families.Stage1DeltaConformer, {"gla_chunk_size": 2}),
        ):
            mdl = cls(**{**base_kw, **extra}).eval()  # type: ignore[arg-type]
            logits, _aux = mdl.forward_with_aux(inputs)
            self.assertEqual(tuple(logits.shape), (1, 4, 48))


if __name__ == "__main__":
    unittest.main()
