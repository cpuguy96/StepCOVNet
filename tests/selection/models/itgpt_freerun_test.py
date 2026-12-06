"""Mirrored fast unit tests for ``stepcovnet.selection.models.itgpt_freerun``."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.selection.models import itgpt, itgpt_freerun


class ItgptFreerunModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in itgpt_freerun.__all__))
        for sym in itgpt_freerun.__all__:
            self.assertTrue(hasattr(itgpt_freerun, sym), msg=sym)
            self.assertTrue(hasattr(itgpt, sym), msg=sym)

    def test_init_slice_and_step_roundtrip(self) -> None:
        m = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            context_len=8,
            d_model=16,
            n_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            dropout=0.0,
            use_rvq=False,
        )
        m.eval()
        cache = itgpt_freerun.init_itgpt_freerun_cache(
            m, batch_size=2, max_cache_len=8, max_steps=4
        )
        sliced = itgpt_freerun.slice_itgpt_freerun_cache(cache, 1)
        self.assertIsInstance(sliced, dict)
        out, _ = itgpt_freerun.forward_itgpt_step(
            m,
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.float32),
            sliced,
            step_idx=0,
        )
        self.assertEqual(out["logits"].shape, (1, 1, 256))
