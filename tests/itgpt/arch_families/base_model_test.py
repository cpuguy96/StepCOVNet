"""Public-API tests for stepcovnet.itgpt.arch_families.base_model."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt.arch_families import base_model


class BaseModelTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in base_model.__all__))
        for sym in base_model.__all__:
            self.assertTrue(hasattr(base_model, sym), sym)

    def test_base_contract_helpers(self) -> None:
        self.assertTrue(
            callable(base_model.BaseStage1PlacementModel.build_self_cond_draft_probs)
        )
        logits = torch.randn(1, 2, 48)
        inputs = {
            "audio": torch.randn(1, 2, 8, 8),
            "beat_mask": torch.ones(1, 2),
        }
        draft, _ = base_model.BaseStage1PlacementModel.build_self_cond_draft_probs(
            logits, inputs, dropout_p=0.0, mask_top_ratio=0.0
        )
        self.assertEqual(tuple(draft.shape), (1, 2, 48))


if __name__ == "__main__":
    unittest.main()
