from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import ddcl


class SelectionModelsDdclTest(unittest.TestCase):
    def test_ddcl_forward_multi_target_and_freerun_step_parity(self) -> None:
        torch.manual_seed(9)
        m = ddcl.DdclSelectionModel(
            aux_dim=6,
            audio_feature_type="mert",
            audio_radius=2,
            lstm_units=16,
            lstm_layers=1,
            lstm_dropout=0.0,
            fc_dims=(16, 16),
            fc_dropout=0.0,
            mert_dim=8,
            mert_hidden_dim=8,
            use_future_rhythm=True,
            use_target_aux_skip=True,
            target_aux_skip_dim=8,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=8,
            motif_v3_cand_dim=10,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            audio_aux_indices=(0, 1, 2),
            mtp_horizons=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=8,
        )
        m.eval()
        bs, seq_len, k_steps = 2, 5, 3
        prev_tokens = torch.randint(0, 256, (bs, seq_len))
        aux = torch.rand(bs, seq_len, 6)
        past_seq = torch.randn(bs, seq_len, k_steps, 2, 8)
        fut_seq = torch.randn(bs, seq_len, k_steps, 2, 8)
        rhy_seq = torch.rand(bs, seq_len, k_steps, 3)
        cf_seq = torch.randn(bs, seq_len, 3, 10)
        ct_seq = torch.randint(0, 256, (bs, seq_len, 3, 4))
        cv_seq = torch.ones(bs, seq_len, 3, dtype=torch.bool)

        # Single-target end-step forward matches incremental freerun loop at t = seq_len - 1.
        single_out = m(
            prev_tokens,
            aux,
            past_audio=past_seq[:, -1],
            future_audio=fut_seq[:, -1],
            future_rhythm=rhy_seq[:, -1],
            motif_cand_feats=cf_seq[:, -1],
            motif_cand_targets=ct_seq[:, -1],
            motif_cand_valid=cv_seq[:, -1],
            return_future=True,
        )
        self.assertEqual(single_out["logits"].shape, (bs, 256))
        self.assertEqual(len(single_out["future_logits"]), 1)

        # Multi-target training path (trailing K=2 targets)
        mt_out = m(
            prev_tokens,
            aux,
            past_audio=past_seq[:, -2:],
            future_audio=fut_seq[:, -2:],
            future_rhythm=rhy_seq[:, -2:],
            motif_cand_feats=cf_seq[:, -2:],
            motif_cand_targets=ct_seq[:, -2:],
            motif_cand_valid=cv_seq[:, -2:],
            target_steps=2,
            return_future=True,
        )
        self.assertEqual(mt_out["logits"].shape, (bs, 2, 256))
        self.assertEqual(mt_out["future_logits"][0].shape, (bs, 2, 256))

        pre = m.precompute_freerun_audio_features(
            past_audio_seq=past_seq,
            future_audio_seq=fut_seq,
            future_rhythm_seq=rhy_seq,
            step_dtype=torch.float32,
            chunk_size=2,
        )
        bi = m.encode_biaudio_context(aux)
        cache = m.init_freerun_cache(
            bs,
            precomputed_audio_feats=pre,
            biaudio_ctx=bi,
            max_cache_len=seq_len,
            max_steps=seq_len,
            static_cache=True,
            device=aux.device,
            dtype=torch.float32,
        )
        last_logits = None
        for t in range(seq_len):
            step_out, cache = m.forward_step(
                prev_tokens[:, t],
                aux[:, t],
                cache,
                step_idx=t,
                motif_cand_feats=cf_seq[:, t],
                motif_cand_targets=ct_seq[:, t],
                motif_cand_valid=cv_seq[:, t],
            )
            last_logits = step_out["logits"]
        assert last_logits is not None
        torch.testing.assert_close(
            last_logits, single_out["logits"], atol=1e-4, rtol=1e-4
        )

        sliced = m.slice_freerun_cache(cache, 1)
        assert sliced["precomputed_audio_feats"] is not None
        self.assertEqual(sliced["precomputed_audio_feats"]["past_feat"].shape[0], 1)

    def test_ddcl_token_emb_and_target_steps_guard(self) -> None:
        m = ddcl.DdclSelectionModel(
            aux_dim=4,
            audio_feature_type="none",
            lstm_units=16,
            lstm_layers=1,
            use_bag_of_arrows=False,
        )
        m.eval()
        self.assertIsNotNone(m.token_emb)
        with self.assertRaises(ValueError):
            m(
                torch.zeros((1, 2), dtype=torch.long),
                torch.zeros((1, 2, 4)),
                target_steps=3,
            )


if __name__ == "__main__":
    unittest.main()
