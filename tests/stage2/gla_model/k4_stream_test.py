from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.families.gla import k4_stream


class SelectionGlaK4StreamTest(unittest.TestCase):
    def test_k4_stream_gla_forward_with_cross_and_freerun_step_parity(self) -> None:
        torch.manual_seed(51)
        m = k4_stream.K4StreamGlaSelectionModel(
            aux_dim=10,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            stream_heads=2,
            n_layers=3,
            n_audio_layers=1,
            window_size=4,
            gla_chunk_size=4,
            local_every=3,
            ff_mult=2,
            cnn_hidden=8,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_aux_head_skip=True,
            aux_head_skip_dim=8,
            audio_aux_indices=(0, 1, 2),
            hold_state_slice=(2, 6),
            prophetnet_horizons=2,
            mert_dim=8,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            k4_gla_cross_every=3,
        ).eval()

        bs, seq_len = 2, 6
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 10)
        step_audio = torch.randn(bs, seq_len, 5, 8)
        cf = torch.randn(bs, seq_len, 3, 16)
        ct = torch.randint(0, 256, (bs, seq_len, 3, 4))
        cv = torch.ones(bs, seq_len, 3, dtype=torch.bool)

        out = m(
            prev_tokens,
            aux,
            step_audio=step_audio,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            return_future=True,
        )
        self.assertEqual(out["logits"].shape, (bs, seq_len, 256))
        self.assertEqual(len(out["future_logits"]), 1)

        audio_ctx, _ = m.encode_audio_context(step_audio, aux)
        bi_ctx = m.encode_biaudio_context(aux, audio_ctx=audio_ctx)
        cache = m.init_freerun_cache(
            aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=bi_ctx,
            max_steps=seq_len,
            static_cache=True,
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
        self.assertEqual(sliced["audio_ctx"].shape[0], 1)

        # Cross-attention without relative position bias (use_aligned_audio_fusion=False).
        m_no_rp = k4_stream.K4StreamGlaSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            stream_heads=2,
            n_layers=2,
            n_audio_layers=1,
            window_size=4,
            gla_chunk_size=4,
            local_every=2,
            ff_mult=2,
            cnn_hidden=8,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=False,
            mert_dim=8,
            k4_gla_cross_every=1,
        ).eval()
        out_nr = m_no_rp(
            torch.randint(0, 256, (1, 4)),
            torch.rand(1, 4, 6),
            step_audio=torch.randn(1, 4, 5, 8),
        )
        self.assertEqual(out_nr["logits"].shape, (1, 4, 256))

    def test_k4_stream_gla_roll_logits_forward_step_parity(self) -> None:
        torch.manual_seed(53)
        m = k4_stream.K4StreamGlaSelectionModel(
            aux_dim=10,
            audio_feature_type="none",
            context_len=8,
            d_model=16,
            n_heads=2,
            stream_heads=2,
            n_layers=3,
            window_size=4,
            gla_chunk_size=4,
            local_every=3,
            ff_mult=2,
            dropout=0.0,
            use_factored_step_input=True,
            hold_state_slice=(2, 6),
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_roll_head=True,
        ).eval()

        bs, seq_len = 2, 5
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 10)
        cf = torch.randn(bs, seq_len, 3, 16)
        ct = torch.randint(0, 256, (bs, seq_len, 3, 4))
        cv = torch.ones(bs, seq_len, 3, dtype=torch.bool)

        out = m(
            prev_tokens,
            aux,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
        )
        cache = m.init_freerun_cache(aux, max_steps=seq_len, static_cache=True)
        step_logits = []
        step_rolls = []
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
            step_rolls.append(step_out["roll_logits"])
        torch.testing.assert_close(
            torch.cat(step_logits, dim=1), out["logits"], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            torch.cat(step_rolls, dim=1), out["roll_logits"], atol=1e-4, rtol=1e-4
        )

    def test_k4_stream_gla_invalid_d_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            k4_stream.K4StreamGlaSelectionModel(
                aux_dim=6, audio_feature_type="none", d_model=14
            )

    def test_k4_stream_gla_minimal_no_cross_and_empty_seq(self) -> None:
        m = k4_stream.K4StreamGlaSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=2,
            stream_heads=2,
            n_layers=1,
            n_audio_layers=1,
            window_size=4,
            gla_chunk_size=4,
            local_every=1,
            ff_mult=2,
            dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=False,
            use_factored_step_input=False,
            use_aux_head_skip=False,
            mert_dim=8,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=16,
            k4_gla_cross_every=4,
        ).eval()
        m.bag_proj = None
        m.step_pos = None
        aux = torch.rand(1, 2, 6)
        toks = torch.randint(0, 256, (1, 2))
        actx = torch.randn(1, 2, 16)
        out = m(
            toks,
            aux,
            audio_ctx=actx,
            motif_cand_feats=torch.randn(1, 2, 2, 16),
            motif_cand_targets=None,
            motif_cand_valid=None,
            return_future=False,
        )
        self.assertEqual(out["logits"].shape, (1, 2, 256))
        self.assertEqual(
            m(
                torch.empty(1, 0, dtype=torch.long),
                torch.empty(1, 0, 6),
                audio_ctx=torch.empty(1, 0, 16),
            )["logits"].shape,
            (1, 0, 256),
        )
        c = m.init_freerun_cache(aux, audio_ctx=actx, max_steps=2, static_cache=False)
        so, _ = m.forward_step(toks[:, 0], aux[:, 0], c, step_idx=0)
        self.assertEqual(so["logits"].shape, (1, 1, 256))


if __name__ == "__main__":
    unittest.main()
