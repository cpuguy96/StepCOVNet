from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt, itgpt_freerun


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

        m_mert = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            cnn_hidden=8,
            dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=False,
            use_abs_pos=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            mert_dim=8,
        )
        m_mert.eval()
        aux = torch.rand(1, 2, 4)
        actx = torch.randn(1, 2, 16)
        bctx = torch.randn(1, 2, 16)
        c_t = itgpt_freerun.init_itgpt_freerun_cache(
            m_mert, batch_size=1, audio_ctx=actx, biaudio_ctx=bctx, max_steps=2
        )
        out_t, _ = itgpt_freerun.forward_itgpt_step(
            m_mert,
            torch.zeros((1,), dtype=torch.long),
            aux[:, 0],
            c_t,
            step_idx=torch.tensor(0),
        )
        self.assertEqual(out_t["logits"].shape, (1, 1, 256))
        c_mert_no_ctx = itgpt_freerun.init_itgpt_freerun_cache(
            m_mert, batch_size=1, biaudio_ctx=bctx, max_steps=2
        )
        m_mert_nomem = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            cnn_hidden=8,
            dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=False,
            use_abs_pos=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=False,
            mert_dim=8,
        ).eval()
        c_no_mem = itgpt_freerun.init_itgpt_freerun_cache(
            m_mert_nomem, batch_size=1, max_steps=2
        )
        out_n, _ = itgpt_freerun.forward_itgpt_step(
            m_mert_nomem,
            torch.zeros((1,), dtype=torch.long),
            aux[:, 0],
            c_no_mem,
            step_idx=0,
        )
        self.assertEqual(out_n["logits"].shape, (1, 1, 256))
        self.assertIsNone(c_mert_no_ctx["audio_ctx_mem"])

        m_none_mem = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            context_len=8,
            d_model=16,
            n_heads=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            dropout=0.0,
            use_rvq=False,
            use_biaudio_encoder=False,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
        ).eval()
        c_nm = itgpt_freerun.init_itgpt_freerun_cache(
            m_none_mem, batch_size=1, static_cache=True, max_steps=2
        )
        out_nm, _ = itgpt_freerun.forward_itgpt_step(
            m_none_mem,
            torch.zeros((1,), dtype=torch.long),
            aux[:, 0],
            c_nm,
            step_idx=0,
        )
        self.assertEqual(out_nm["logits"].shape, (1, 1, 256))

        m_align = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            cnn_hidden=8,
            dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            mert_dim=8,
        )
        m_align.eval()
        c_al = itgpt_freerun.init_itgpt_freerun_cache(
            m_align, batch_size=1, audio_ctx=actx, biaudio_ctx=bctx, max_steps=2
        )
        out_al_t, _ = itgpt_freerun.forward_itgpt_step(
            m_align,
            torch.zeros((1,), dtype=torch.long),
            aux[:, 0],
            c_al,
            step_idx=torch.tensor(0),
        )
        self.assertEqual(out_al_t["logits"].shape, (1, 1, 256))
        out_al_oob, _ = itgpt_freerun.forward_itgpt_step(
            m_align,
            torch.zeros((1,), dtype=torch.long),
            aux[:, 0],
            c_al,
            step_idx=5,
        )
        self.assertEqual(out_al_oob["logits"].shape, (1, 1, 256))
