from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import ddc


class SelectionModelsDdcTest(unittest.TestCase):
    def test_ddc_forward_with_mert_motif_v3_memory_mtp_and_freerun_parity(self) -> None:
        torch.manual_seed(8)
        m = ddc.DdcSelectionModel(
            aux_dim=6,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            use_aux_head_skip=True,
            aux_head_skip_dim=8,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=10,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=16,
            audio_aux_indices=(0, 1, 2),
            use_ddc_step_mert=True,
            mert_dim=8,
            ddc_step_mert_dim=8,
            ddc_step_mert_bottleneck_dim=8,
            ddc_step_mert_dropout=0.0,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            mtp_horizons=1,
        )
        m.eval()
        bs, seq_len = 2, 5
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 6)
        step_audio = torch.randn(bs, seq_len, 2, 8)
        cf = torch.randn(bs, seq_len, 3, 10)
        ct = torch.randint(0, 256, (bs, seq_len, 3, 4))
        cv = torch.ones(bs, seq_len, 3, dtype=torch.bool)
        valid_mask = torch.ones(bs, seq_len, dtype=torch.bool)

        out = m(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=valid_mask,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            return_future=True,
        )
        self.assertEqual(out["logits"].shape, (bs, seq_len, 256))
        self.assertEqual(len(out["future_logits"]), 1)

        step_mert_emb = m.encode_step_mert(step_audio, torch.float32)
        bi_ctx = m.encode_biaudio_context(
            aux, step_mert_emb=step_mert_emb, valid_mask=valid_mask
        )
        cache = m.init_freerun_cache(
            bs,
            step_mert_emb=step_mert_emb,
            biaudio_ctx=bi_ctx,
            max_steps=seq_len,
            static_cache=True,
            device=aux.device,
            dtype=torch.float32,
        )
        step_logits = []
        for t in range(seq_len):
            step_out, cache = m.forward_step(
                prev_tokens[:, t],
                aux[:, t],
                cache,
                step_idx=t,
                motif_cand_feats=cf[:, t],
                motif_cand_targets=ct[:, t],
                motif_cand_valid=cv[:, t],
            )
            step_logits.append(step_out["logits"])
        torch.testing.assert_close(
            torch.stack(step_logits, dim=1), out["logits"], atol=1e-4, rtol=1e-4
        )

        sub = m.slice_freerun_cache(cache, 1)
        assert sub["biaudio_ctx"] is not None
        self.assertEqual(sub["biaudio_ctx"].shape[0], 1)

    def test_ddc_token_emb_biaudio_heads_and_mert_window_branches(self) -> None:
        m = ddc.DdcSelectionModel(
            aux_dim=4,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            use_bag_of_arrows=False,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            biaudio_dim=18,
            use_ddc_step_mert=True,
            mert_dim=8,
            ddc_step_mert_dim=8,
            ddc_step_mert_dropout=0.0,
        )
        m.eval()
        assert m.biaudio_encoder is not None
        self.assertEqual(m.biaudio_encoder.n_heads, 3)
        with self.assertRaises(ValueError):
            m(torch.zeros((1, 3), dtype=torch.long), torch.zeros((1, 3, 4)))
        emb = m.encode_step_mert(torch.randn(2, 3, 4, 8), torch.float32)
        self.assertEqual(emb.shape, (2, 3, 8))

    def test_ddc_minimal_and_memory_without_biaudio_branches(self) -> None:
        m_min = ddc.DdcSelectionModel(
            aux_dim=4, lstm_units=16, lstm_layers=1, dropout_rate=0.0
        ).eval()
        out_min = m_min(torch.zeros((1, 3), dtype=torch.long), torch.zeros((1, 3, 4)))
        self.assertEqual(out_min["logits"].shape, (1, 3, 256))
        self.assertNotIn("memory_state", out_min)

        m_mem = ddc.DdcSelectionModel(
            aux_dim=4,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_biaudio_encoder=False,
        ).eval()
        out_mem = m_mem(torch.zeros((1, 3), dtype=torch.long), torch.zeros((1, 3, 4)))
        self.assertEqual(out_mem["logits"].shape, (1, 3, 256))
        self.assertIn("memory_state", out_mem)


if __name__ == "__main__":
    unittest.main()
