from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import ddcl, ddcl_freerun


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

        c_st = ddcl_freerun.init_ddcl_freerun_cache(m, batch_size=1, static_cache=True)
        self.assertIsNone(c_st["mem_state"])

        # Multi-target with no causal memory and no copy delta.
        step_out = torch.randn(1, 3, 16)
        mt_out = ddcl_freerun.forward_ddcl_multi_target(
            m,
            prev_tokens=torch.zeros((1, 3), dtype=torch.long),
            aux=torch.zeros((1, 3, 4)),
            step_out=step_out,
            bi_ctx=None,
            valid_m=None,
            k_tgt=2,
            past_audio=None,
            future_audio=None,
            future_rhythm=None,
            precomputed_audio_feats=None,
            motif_cand_feats=None,
            motif_cand_targets=None,
            motif_cand_valid=None,
            return_future=False,
        )
        self.assertEqual(mt_out["logits"].shape, (1, 2, 256))

        # Multi-target with causal song memory and valid_m=None derives valid mask from prev_tokens.
        m_mem = ddcl.DdclSelectionModel(
            aux_dim=4,
            lstm_units=16,
            lstm_layers=1,
            audio_feature_type="none",
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_biaudio_encoder=False,
        ).eval()
        mt_mem = ddcl_freerun.forward_ddcl_multi_target(
            m_mem,
            prev_tokens=torch.zeros((1, 3), dtype=torch.long),
            aux=torch.zeros((1, 3, 4)),
            step_out=step_out,
            bi_ctx=None,
            valid_m=None,
            k_tgt=2,
            past_audio=None,
            future_audio=None,
            future_rhythm=None,
            precomputed_audio_feats=None,
            motif_cand_feats=None,
            motif_cand_targets=None,
            motif_cand_valid=None,
            return_future=False,
        )
        self.assertEqual(mt_mem["logits"].shape, (1, 2, 256))

        # CNN multi-target (raw & precomputed) and missing feature guards.
        m_cnn = ddcl.DdclSelectionModel(
            aux_dim=4,
            audio_feature_type="mel",
            audio_radius=3,
            lstm_units=16,
            lstm_layers=1,
            fc_dims=(16, 16),
            fc_dropout=0.0,
            use_cnn_audio=True,
        )
        m_cnn.eval()
        past_mel = torch.randn(1, 2, 2, 7, 80, 3)
        mt_cnn = m_cnn(
            torch.zeros((1, 3), dtype=torch.long),
            torch.zeros((1, 3, 4)),
            past_audio=past_mel,
            target_steps=2,
        )
        self.assertEqual(mt_cnn["logits"].shape, (1, 2, 256))
        pre_cnn = m_cnn.precompute_freerun_audio_features(
            past_audio_seq=past_mel, chunk_size=1
        )
        mt_cnn_pre = m_cnn(
            torch.zeros((1, 3), dtype=torch.long),
            torch.zeros((1, 3, 4)),
            precomputed_audio_feats=pre_cnn,
            target_steps=2,
        )
        self.assertEqual(mt_cnn_pre["logits"].shape, (1, 2, 256))
        step_cnn_pre, _ = ddcl_freerun.forward_ddcl_step(
            m_cnn,
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 4)),
            ddcl_freerun.init_ddcl_freerun_cache(
                m_cnn, batch_size=1, precomputed_audio_feats=pre_cnn
            ),
            step_idx=0,
        )
        self.assertEqual(step_cnn_pre["logits"].shape, (1, 256))
        with self.assertRaises(ValueError):
            ddcl_freerun.forward_ddcl_step(
                m_cnn,
                torch.zeros((1,), dtype=torch.long),
                torch.zeros((1, 4)),
                ddcl_freerun.init_ddcl_freerun_cache(m_cnn, batch_size=1),
                step_idx=0,
            )

        # MERT + future rhythm precomputed multi-target and step missing guards.
        m_mert = ddcl.DdclSelectionModel(
            aux_dim=4,
            audio_feature_type="mert",
            audio_radius=2,
            lstm_units=16,
            lstm_layers=1,
            fc_dims=(16, 16),
            fc_dropout=0.0,
            mert_dim=8,
            mert_hidden_dim=8,
            use_future_rhythm=True,
        )
        m_mert.eval()
        pre_mert = m_mert.precompute_freerun_audio_features(
            past_audio_seq=torch.randn(1, 2, 2, 2, 8),
            future_audio_seq=torch.randn(1, 2, 2, 2, 8),
            future_rhythm_seq=torch.randn(1, 2, 2, 3),
        )
        mt_mert_pre = m_mert(
            torch.zeros((1, 3), dtype=torch.long),
            torch.zeros((1, 3, 4)),
            precomputed_audio_feats=pre_mert,
            target_steps=2,
        )
        self.assertEqual(mt_mert_pre["logits"].shape, (1, 2, 256))
        with self.assertRaises(ValueError):
            ddcl_freerun.forward_ddcl_step(
                m_mert,
                torch.zeros((1,), dtype=torch.long),
                torch.zeros((1, 4)),
                ddcl_freerun.init_ddcl_freerun_cache(m_mert, batch_size=1),
                step_idx=0,
            )
        with self.assertRaises(ValueError):
            ddcl_freerun.forward_ddcl_step(
                m_mert,
                torch.zeros((1,), dtype=torch.long),
                torch.zeros((1, 4)),
                ddcl_freerun.init_ddcl_freerun_cache(
                    m_mert,
                    batch_size=1,
                    precomputed_audio_feats={
                        "past_feat": pre_mert["past_feat"],
                        "future_feat": pre_mert["future_feat"],
                    },
                ),
                step_idx=0,
            )
