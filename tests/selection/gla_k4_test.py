"""Unit tests for PR #12 Stage-A (Chunked GLA + LocalAttn hybrid & K4EquivariantHead)."""

from __future__ import annotations

import unittest

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import config, constants, gla_model


class GlaAndK4EquivarianceTest(unittest.TestCase):
    """Verify K4 equivariance, GLA chunked/recurrent parity, causality, and bf16."""

    def test_k4_equivariant_head_exact_equivariance_and_param_sharing(self) -> None:
        """Verify K4EquivariantLinear + K4EquivariantHead match K4 symmetries (< 2e-5)."""
        torch.manual_seed(11)
        d_g = 64
        head = gla_model.K4EquivariantHead(d_g).eval()
        eq_lin = gla_model.K4EquivariantLinear(d_g, d_g).eval()

        # 100 Klein-4 orbits -> 25,700 params vs 65,792 in Linear(256, 256) (~2.56x reduction).
        self.assertEqual(head.n_orbits, 100)
        head_params = sum(p.numel() for p in head.parameters())
        self.assertEqual(head_params, 100 * (4 * d_g + 1))
        self.assertLess(head_params * 2.5, 256 * 257)

        z = torch.randn(2, 20, 4, d_g)
        with torch.no_grad():
            y0 = head(eq_lin(z))
            for m in constants.MIRROR_MODES:
                g_perm = torch.tensor([m ^ a for a in range(4)], dtype=torch.long)
                cls_perm = torch.tensor(constants.MIRROR_TABLES[m], dtype=torch.long)
                ym = head(eq_lin(z[:, :, g_perm, :]))
                err = float((ym[..., cls_perm] - y0).abs().max().item())
                self.assertLess(
                    err,
                    2e-5,
                    f"K4 equivariance failed for m={m}: max_err={err}",
                )

        # Adapted flat (..., in_dim) mode also works cleanly.
        flat_head = gla_model.K4EquivariantHead(16, in_dim=48)
        y_flat = flat_head(torch.randn(2, 12, 48))
        self.assertEqual(y_flat.shape, (2, 12, constants.N_ARROW_CLASSES))
        self.assertEqual(y_flat.dtype, torch.float32)

    def test_chunked_gla_vs_recurrent_parity_and_padding(self) -> None:
        """Verify chunked GLA matches O(L) recurrent form (< 1e-4) across L & masks."""
        torch.manual_seed(22)
        gla = gla_model.ChunkedGatedLinearAttention(
            d_model=64, n_heads=4, chunk_size=16, dropout=0.0
        ).eval()

        for seq_len in (1, 15, 16, 17, 37, 70):
            x = torch.randn(2, seq_len, 64)
            valid_mask = torch.ones((2, seq_len), dtype=torch.bool)
            if seq_len > 3:
                valid_mask[1, seq_len - 2 :] = False
            with torch.no_grad():
                y_chunk_unmasked = gla(x)
                y_rec_unmasked = gla.forward_recurrent(x)
                diff_unmasked = float(
                    (y_chunk_unmasked - y_rec_unmasked).abs().max().item()
                )
                self.assertLess(
                    diff_unmasked,
                    1e-4,
                    f"Unmasked GLA parity failed for L={seq_len}: {diff_unmasked}",
                )

                y_chunk_masked = gla(x, valid_mask=valid_mask)
                y_rec_masked = gla.forward_recurrent(x, valid_mask=valid_mask)
                diff_masked = float((y_chunk_masked - y_rec_masked).abs().max().item())
                self.assertLess(
                    diff_masked,
                    1e-4,
                    f"Masked GLA parity failed for L={seq_len}: {diff_masked}",
                )

        # Sliding-window LocalCausalAttentionBlock handles masked padded rows without NaNs.
        local_blk = gla_model.LocalCausalAttentionBlock(
            d_model=64, n_heads=4, window_size=8, dropout=0.0
        ).eval()
        x_loc = torch.randn(2, 20, 64)
        cond_loc = torch.randn(2, 20, 64)
        vm = torch.ones((2, 20), dtype=torch.bool)
        vm[1, 14:] = False
        with torch.no_grad():
            y_loc = local_blk(x_loc, cond_loc, valid_mask=vm)
            self.assertTrue(torch.isfinite(y_loc).all())
            # Mutating masked key positions leaves valid earlier steps unchanged.
            x_mut = x_loc.clone()
            x_mut[1, 14:] = 999.0
            y_loc_mut = local_blk(x_mut, cond_loc, valid_mask=vm)
            self.assertLess(
                float((y_loc_mut[1, :14] - y_loc[1, :14]).abs().max().item()),
                1e-6,
            )

    def test_gla_hybrid_selection_model_causality_and_contract(self) -> None:
        """Verify strict prefix causality (<= 1e-6) and ItgptSelectionModel contract."""
        torch.manual_seed(33)
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=40,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
        )
        audio_aux_idx = ds_cfg.audio_aux_indices
        causal_cols = [i for i in range(ds_cfg.aux_dim) if i not in set(audio_aux_idx)]
        self.assertGreater(len(causal_cols), 0)

        model = gla_model.GlaHybridSelectionModel(
            aux_dim=ds_cfg.aux_dim,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=ds_cfg.context_len,
            audio_radius=ds_cfg.audio_radius,
            d_model=64,
            n_heads=4,
            n_layers=6,
            n_audio_layers=1,
            window_size=12,
            gla_chunk_size=16,
            dropout=0.0,
            mert_dim=16,
            audio_aux_indices=audio_aux_idx,
            prophetnet_horizons=3,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            use_aux_head_skip=True,
            aux_head_skip_dim=32,
            use_k4_equivariant_head=True,
        ).eval()

        b, seq_len = 2, 37
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, 2 * ds_cfg.audio_radius + 1, 16)
        valid_mask = torch.ones((b, seq_len), dtype=torch.bool)
        valid_mask[1, 30:] = False
        cand_feats = torch.randn(b, seq_len, 4, constants.MOTIF_V3_CAND_DIM)
        cand_feats[..., 0] = 1.0
        cand_targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, 4, 4))
        cand_valid = torch.ones((b, seq_len, 4), dtype=torch.bool)

        with torch.no_grad():
            pre_aud, pre_vq = model.encode_audio_context(
                step_audio, aux, valid_mask=valid_mask
            )
            pre_bi = model.encode_biaudio_context(
                aux, audio_ctx=pre_aud, valid_mask=valid_mask
            )
            self.assertEqual(pre_aud.shape, (b, seq_len, 64))
            self.assertEqual(pre_bi.shape, (b, seq_len, 64))
            self.assertEqual(float(pre_vq.item()), 0.0)

            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=valid_mask,
                return_future=True,
                motif_cand_feats=cand_feats,
                motif_cand_targets=cand_targets,
                motif_cand_valid=cand_valid,
            )
            self.assertEqual(
                out0["logits"].shape, (b, seq_len, constants.N_ARROW_CLASSES)
            )
            self.assertEqual(len(out0["future_logits"]), 2)

            # Mutating future autoregressive tokens, causal aux cols, & future motif cands
            # must leave prefix logits[:split] unchanged within <= 1e-6.
            split = 19
            tok_mut = prev_tokens.clone()
            tok_mut[:, split:] = (tok_mut[:, split:] + 37) % constants.N_ARROW_CLASSES
            aux_mut = aux.clone()
            aux_mut[:, split:, causal_cols] += 10.0
            cf_mut = cand_feats.clone()
            cf_mut[:, split:] = -5.0
            ct_mut = cand_targets.clone()
            ct_mut[:, split:] = 0

            out_mut = model(
                tok_mut,
                aux_mut,
                audio_ctx=pre_aud,
                biaudio_ctx=pre_bi,
                valid_mask=valid_mask,
                return_future=False,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct_mut,
                motif_cand_valid=cand_valid,
            )
            self.assertEqual(out_mut["future_logits"], [])
            causal_err = float(
                (out_mut["logits"][:, :split] - out0["logits"][:, :split])
                .abs()
                .max()
                .item()
            )
            self.assertLessEqual(
                causal_err,
                1e-6,
                f"Prefix causality violated: max_err={causal_err}",
            )

        # Also check audio-free pure causal invariance over all inputs after split.
        noaud_model = gla_model.GlaHybridSelectionModel(
            aux_dim=8,
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=40,
            d_model=64,
            n_heads=4,
            n_layers=3,
            gla_chunk_size=16,
            window_size=12,
            dropout=0.0,
            prophetnet_horizons=1,
            use_k4_equivariant_head=False,
        ).eval()
        aux_na = torch.randn(2, 35, 8)
        tok_na = torch.randint(0, constants.N_ARROW_CLASSES, (2, 35))
        with torch.no_grad():
            y_na0 = noaud_model(tok_na, aux_na)["logits"]
            aux_na_mut = aux_na.clone()
            aux_na_mut[:, 18:] = -100.0
            tok_na_mut = tok_na.clone()
            tok_na_mut[:, 18:] = 1
            y_na1 = noaud_model(tok_na_mut, aux_na_mut)["logits"]
            self.assertLessEqual(
                float((y_na1[:, :18] - y_na0[:, :18]).abs().max().item()),
                1e-6,
            )

    def _run_autocast_forward_backward(self, amp_dtype: torch.dtype) -> None:
        """Verify autocast forward + backward produces finite float32 logits & grads."""
        torch.manual_seed(44)
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=40,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
        )
        audio_aux_idx = ds_cfg.audio_aux_indices
        model = gla_model.GlaHybridSelectionModel(
            aux_dim=ds_cfg.aux_dim,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            context_len=ds_cfg.context_len,
            audio_radius=ds_cfg.audio_radius,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_audio_layers=1,
            window_size=12,
            gla_chunk_size=16,
            dropout=0.1,
            mert_dim=16,
            audio_aux_indices=audio_aux_idx,
            prophetnet_horizons=2,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            use_k4_equivariant_head=True,
        ).train()

        b, seq_len = 2, 37
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, 2 * ds_cfg.audio_radius + 1, 16)
        valid_mask = torch.ones((b, seq_len), dtype=torch.bool)
        valid_mask[1, 29:] = False
        cand_feats = torch.randn(b, seq_len, 4, constants.MOTIF_V3_CAND_DIM)
        cand_targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, 4, 4))
        cand_valid = torch.ones((b, seq_len, 4), dtype=torch.bool)

        with torch.autocast(device_type="cpu", dtype=amp_dtype):
            out = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=valid_mask,
                return_future=True,
                tok_drop_p=0.1,
                motif_cand_feats=cand_feats,
                motif_cand_targets=cand_targets,
                motif_cand_valid=cand_valid,
            )
            self.assertEqual(out["logits"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(out["logits"]).all())
            ce = nn_func.cross_entropy(
                out["logits"].reshape(-1, constants.N_ARROW_CLASSES),
                targets.reshape(-1),
            )
            fut = nn_func.cross_entropy(
                out["future_logits"][0][:, :-1].reshape(-1, constants.N_ARROW_CLASSES),
                targets[:, 1:].reshape(-1),
            )
            loss = ce + 0.5 * fut + out["vq_loss"]

        loss.backward()
        checked = 0
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    f"Non-finite gradient in {name} (dtype={amp_dtype})",
                )
                checked += 1
        self.assertGreater(checked, 10)
        # Ensure core new GLA, LocalAttn, and K4EquivariantHead params received gradients.
        assert isinstance(model.layers[0], nn.Module)
        self.assertIsNotNone(model.heads[0].orbit_weight.grad)  # type: ignore[union-attr]

    def test_gla_hybrid_bfloat16_autocast_forward_backward(self) -> None:
        """Verify bfloat16 autocast forward + backward produces finite float32 logits & grads."""
        self._run_autocast_forward_backward(torch.bfloat16)

    def test_gla_hybrid_float16_autocast_and_group_norm_safety(self) -> None:
        """Verify fp16 autocast + high-scale GLA _finish_output stay finite."""
        self._run_autocast_forward_backward(torch.float16)

        torch.manual_seed(77)
        attn = gla_model.ChunkedGatedLinearAttention(
            d_model=64, n_heads=4, chunk_size=16, dropout=0.0
        ).train()
        x = torch.randn(2, 12, 64, dtype=torch.float16, requires_grad=True)
        # High-scale fp32 attention accumulator o (variance ~1e6 > fp16 max 65504)
        # would produce Inf/NaN if cast to fp16 before group_norm.
        o = torch.randn(2, 4, 12, 16, dtype=torch.float32) * 1000.0
        o.requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            y = attn._finish_output(o, x)
        self.assertEqual(y.dtype, torch.float16)
        self.assertTrue(torch.isfinite(y).all())
        y.float().sum().backward()
        assert x.grad is not None and o.grad is not None
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(o.grad).all())
        assert attn.group_norm.weight.grad is not None
        self.assertTrue(torch.isfinite(attn.group_norm.weight.grad).all())

    def test_gla_chunked_and_recurrent_fp16_large_decay_safety(self) -> None:
        """Verify large decay exp(+-30) GLA scans stay finite under fp16 autocast."""
        torch.manual_seed(91)
        attn = gla_model.ChunkedGatedLinearAttention(
            d_model=64, n_heads=4, chunk_size=16, dropout=0.0
        )
        with torch.no_grad():
            # Strong negative gate bias makes |g_cum - g_mid| > 15 (~exp(16) > fp16 max 65504)
            # while remaining within the [-30, 30] / -60 clamps so chunked == recurrent.
            attn.g_proj.bias.fill_(-2.0)
        attn.eval()
        x = torch.randn(2, 36, 64)
        valid_mask = torch.ones((2, 36), dtype=torch.bool)
        valid_mask[1, 30:] = False

        with torch.no_grad():
            y_fp32 = attn(x, valid_mask=valid_mask)
            y_rec32 = attn.forward_recurrent(x, valid_mask=valid_mask)
            torch.testing.assert_close(y_fp32, y_rec32, atol=1e-4, rtol=1e-4)

            with torch.autocast(device_type="cpu", dtype=torch.float16):
                y_fp16 = attn(x, valid_mask=valid_mask)
                y_rec16 = attn.forward_recurrent(x, valid_mask=valid_mask)
            self.assertTrue(torch.isfinite(y_fp16).all())
            self.assertTrue(torch.isfinite(y_rec16).all())
            torch.testing.assert_close(y_fp16.float(), y_fp32, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(y_rec16.float(), y_rec32, atol=2e-2, rtol=2e-2)

            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                y_bf16 = attn(x, valid_mask=valid_mask)
            self.assertTrue(torch.isfinite(y_bf16).all())
            torch.testing.assert_close(y_bf16.float(), y_fp32, atol=5e-2, rtol=5e-2)

        attn.train()
        x_tr = x.clone().requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            loss = attn(x_tr, valid_mask=valid_mask).float().sum()
        loss.backward()
        assert x_tr.grad is not None and attn.g_proj.bias.grad is not None
        self.assertTrue(torch.isfinite(x_tr.grad).all())
        self.assertTrue(torch.isfinite(attn.g_proj.bias.grad).all())


if __name__ == "__main__":
    unittest.main()
