from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import ddc, ddc_freerun


class DdcFreerunModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in ddc_freerun.__all__))
        for sym in ddc_freerun.__all__:
            self.assertTrue(hasattr(ddc_freerun, sym), msg=sym)
            self.assertTrue(hasattr(ddc, sym), msg=sym)

    def test_init_slice_and_step_roundtrip(self) -> None:
        m = ddc.DdcSelectionModel(
            aux_dim=4, lstm_units=16, lstm_layers=1, dropout_rate=0.0
        )
        m.eval()
        cache = ddc_freerun.init_ddc_freerun_cache(m, batch_size=2)
        sliced = ddc_freerun.slice_ddc_freerun_cache(cache, 1)
        self.assertIsInstance(sliced, dict)
        out, _ = ddc_freerun.forward_ddc_step(
            m,
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.float32),
            sliced,
            step_idx=0,
        )
        self.assertEqual(out["logits"].shape, (1, 256))

        cache_static = ddc_freerun.init_ddc_freerun_cache(
            m, batch_size=2, static_cache=True, max_steps=None
        )
        self.assertIsNone(cache_static["mem_state"])

        m_mem = ddc.DdcSelectionModel(
            aux_dim=4,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
        )
        m_mem.eval()
        c_mem = ddc_freerun.init_ddc_freerun_cache(
            m_mem, batch_size=1, static_cache=True, max_steps=4
        )
        out_mem, _ = ddc_freerun.forward_ddc_step(
            m_mem,
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.float32),
            c_mem,
            step_idx=0,
        )
        self.assertEqual(out_mem["logits"].shape, (1, 256))
