"""Mirrored fast unit tests for ``stepcovnet.selection.models.ddcl_freerun``."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.selection.models import ddcl, ddcl_freerun


class DdclFreerunModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in ddcl_freerun.__all__))
        for sym in ddcl_freerun.__all__:
            self.assertTrue(hasattr(ddcl_freerun, sym), msg=sym)
            self.assertTrue(hasattr(ddcl, sym), msg=sym)

    def test_init_slice_and_step_roundtrip(self) -> None:
        m = ddcl.DdclSelectionModel(
            aux_dim=4,
            lstm_units=16,
            lstm_layers=1,
            audio_feature_type="none",
        )
        m.eval()
        cache = ddcl_freerun.init_ddcl_freerun_cache(m, batch_size=2)
        sliced = ddcl_freerun.slice_ddcl_freerun_cache(cache, 1)
        self.assertIsInstance(sliced, dict)
        out, _ = ddcl_freerun.forward_ddcl_step(
            m,
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.float32),
            sliced,
            step_idx=0,
        )
        self.assertEqual(out["logits"].shape, (1, 256))
