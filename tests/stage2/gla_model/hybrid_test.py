from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.families.gla import hybrid


class SelectionGlaHybridTest(unittest.TestCase):
    def test_gla_hybrid_forward_and_freerun_step_parity(self) -> None:
        torch.manual_seed(41)
        m = hybrid.GlaHybridSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=4,
            n_layers=3,
            n_audio_layers=1,
            window_size=4,
            gla_chunk_size=4,
            local_every=3,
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
            use_k4_equivariant_head=True,
        ).eval()

        bs, seq_len = 2, 6
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 6)
        step_audio = torch.randn(bs, seq_len, 5, 8)
        cf = torch.randn(bs, seq_len, 3, 10)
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

    def test_gla_hybrid_static_cache_and_tensor_step_idx_parity(self) -> None:
        torch.manual_seed(42)
        m = hybrid.GlaHybridSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            context_len=8,
            audio_radius=2,
            d_model=16,
            n_heads=4,
            n_layers=3,
            n_audio_layers=1,
            window_size=3,
            gla_chunk_size=4,
            local_every=3,
            cnn_hidden=8,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_aux_head_skip=True,
            aux_head_skip_dim=8,
            audio_aux_indices=(0, 1, 2),
            prophetnet_horizons=1,
            mert_dim=8,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
            use_k4_equivariant_head=True,
        ).eval()

        bs, seq_len = 2, 6
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 6)
        step_audio = torch.randn(bs, seq_len, 5, 8)
        out = m(prev_tokens, aux, step_audio=step_audio)

        audio_ctx, _ = m.encode_audio_context(step_audio, aux)
        bi_ctx = m.encode_biaudio_context(aux, audio_ctx=audio_ctx)
        cache = m.init_freerun_cache(
            aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=bi_ctx,
            max_steps=seq_len,
            static_cache=True,
        )
        self.assertIsInstance(cache["layer_states"][0], dict)
        self.assertIn("state", cache["layer_states"][0])
        self.assertIsInstance(cache["layer_states"][2], dict)
        self.assertIn("step_of_slot", cache["layer_states"][2])

        step_logits = []
        for t in range(seq_len):
            step_out, cache = m.forward_step(
                prev_tokens[:, t],
                aux[:, t],
                cache,
                step_idx=torch.tensor(t, dtype=torch.long),
            )
            step_logits.append(step_out["logits"])
        torch.testing.assert_close(
            torch.cat(step_logits, dim=1), out["logits"], atol=1e-4, rtol=1e-4
        )

    def test_gla_hybrid_minimal_no_audio_local_only_and_empty_seq(self) -> None:
        m = hybrid.GlaHybridSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            context_len=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            window_size=4,
            gla_chunk_size=4,
            local_every=1,
            dropout=0.0,
            use_aligned_audio_fusion=False,
            use_factored_step_input=False,
            use_aux_head_skip=False,
            use_biaudio_encoder=False,
            use_causal_song_memory=False,
            use_k4_equivariant_head=False,
        ).eval()
        m.bag_proj = None
        m.step_pos = None
        aux = torch.rand(1, 2, 4)
        toks = torch.randint(0, 256, (1, 2))
        out = m(toks, aux, return_future=False)
        self.assertEqual(out["logits"].shape, (1, 2, 256))
        out_empty = m(
            torch.empty(1, 0, dtype=torch.long),
            torch.empty(1, 0, 4),
            return_future=False,
        )
        self.assertEqual(out_empty["logits"].shape, (1, 0, 256))
        c = m.init_freerun_cache(aux, max_steps=2, static_cache=False)
        step_out, _ = m.forward_step(toks[:, 0], aux[:, 0], c, step_idx=0)
        self.assertEqual(step_out["logits"].shape, (1, 1, 256))


if __name__ == "__main__":
    unittest.main()
