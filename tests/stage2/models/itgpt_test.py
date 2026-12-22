from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt


class SelectionModelsItgptTest(unittest.TestCase):
    def test_itgpt_forward_and_freerun_kv_cache_parity(self) -> None:
        torch.manual_seed(10)
        m = itgpt.ItgptSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            cnn_hidden=8,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_aux_head_skip=True,
            aux_head_skip_dim=8,
            audio_aux_indices=(0, 1, 2),
            prophetnet_horizons=2,
            mert_dim=8,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=10,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
        )
        m.eval()
        bs, seq_len = 2, 5
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 6)
        step_audio = torch.randn(bs, seq_len, 5, 8)
        valid_mask = torch.ones(bs, seq_len, dtype=torch.bool)
        cf = torch.randn(bs, seq_len, 3, 10)
        ct = torch.randint(0, 256, (bs, seq_len, 3, 4))
        cv = torch.ones(bs, seq_len, 3, dtype=torch.bool)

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

        audio_ctx, _ = m.encode_audio_context(step_audio, aux, valid_mask=valid_mask)
        bi_ctx = m.encode_biaudio_context(
            aux, audio_ctx=audio_ctx, valid_mask=valid_mask
        )
        cache = m.init_freerun_cache(
            bs,
            audio_ctx=audio_ctx,
            audio_valid_mask=valid_mask,
            biaudio_ctx=bi_ctx,
            max_cache_len=8,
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
            torch.cat(step_logits, dim=1), out["logits"], atol=1e-4, rtol=1e-4
        )

        sliced = m.slice_freerun_cache(cache, 1)
        assert sliced["audio_ctx_mem"] is not None
        self.assertEqual(sliced["audio_ctx_mem"].shape[0], 1)

    def test_itgpt_pre_heads_divisor_loop(self) -> None:
        m = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            context_len=8,
            d_model=64,
            n_heads=6,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=0,
            dropout=0.0,
            use_rvq=False,
        )
        self.assertEqual(m.pre_heads, 2)
        out_no_aud = m(torch.zeros((1, 3), dtype=torch.long), torch.zeros((1, 3, 4)))
        self.assertEqual(out_no_aud["logits"].shape, (1, 3, 256))

        m_no_align = itgpt.ItgptSelectionModel(
            aux_dim=4,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=0,
            cnn_hidden=8,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=False,
            mert_dim=8,
        ).eval()
        out_na = m_no_align(
            torch.zeros((1, 3), dtype=torch.long),
            torch.zeros((1, 3, 4)),
            step_audio=torch.randn(1, 3, 5, 8),
        )
        self.assertEqual(out_na["logits"].shape, (1, 3, 256))


if __name__ == "__main__":
    unittest.main()
