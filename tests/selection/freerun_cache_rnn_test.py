"""Unit tests for PR #39: Free-run KV-cache, RNN state & audio precompute."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.selection import config, constants, k4_ddcl_model, models


def _make_ds_cfg(
    *,
    audio_feature_type: str = constants.AUDIO_TYPE_MERT,
    context_len: int = 16,
    audio_radius: int = 2,
    ddcl_audio_steps: int = 4,
    ddcl_target_steps: int = 4,
    use_future_rhythm: bool = True,
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=audio_feature_type,
        audio_radius=audio_radius,
        context_len=context_len,
        ddcl_audio_steps=ddcl_audio_steps,
        ddcl_target_steps=ddcl_target_steps,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_motif_v3_prev_cont=True,
        use_motif_v3_rhythm_context=True,
        use_future_rhythm_lookahead=use_future_rhythm,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )


def _rand_motif_cands(
    b: int, seq_len: int, cand_dim: int, k_cand: int = 4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cf = torch.randn(b, seq_len, k_cand, cand_dim)
    ct = torch.randint(0, 4, (b, seq_len, k_cand, 4))
    cv = torch.ones((b, seq_len, k_cand), dtype=torch.bool)
    cv[:, :, -1] = False
    return cf, ct, cv


class FreerunCacheRnnTest(unittest.TestCase):
    """Parity, slicing, sliding-window, and K4 equivariance for PR #39 caches."""

    def test_ddc_precomputed_step_mert_parity(self) -> None:
        """DdcSelectionModel precomputed step_mert_emb matches uncached <= 1e-5."""
        torch.manual_seed(3901)
        ds_cfg = _make_ds_cfg(context_len=12, use_future_rhythm=False)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=32,
            lstm_layers=2,
            dropout_rate=0.0,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=16,
            ddc_step_mert_bottleneck_dim=8,
            ddc_step_mert_dropout=0.0,
            mert_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, models.DdcSelectionModel)

        b, seq_len, win = 2, 10, 2 * ds_cfg.audio_radius + 1
        prev = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, win, mc.mert_dim)
        cf, ct, cv = _rand_motif_cands(
            b, seq_len, config.effective_motif_v3_cand_dim(ds_cfg, mc)
        )

        with torch.no_grad():
            ref = model(
                prev,
                aux,
                step_audio=step_audio,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]

            step_mert_emb = model.encode_step_mert(step_audio, aux.dtype)
            bi_ctx = model.encode_biaudio_context(aux, step_mert_emb=step_mert_emb)
            cached = model(
                prev,
                aux,
                step_mert_emb=step_mert_emb,
                biaudio_ctx=bi_ctx,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]
        self.assertLessEqual(float((ref - cached).abs().max().item()), 1e-5)

    def test_itgpt_forward_step_parity_slice_and_sliding_window(self) -> None:
        """ItgptSelectionModel forward_step matches forward, supports slice & max_cache_len."""
        torch.manual_seed(3902)
        ds_cfg = _make_ds_cfg(context_len=16, use_future_rhythm=False)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=32,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            mert_dim=16,
            use_aligned_audio_fusion=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, models.ItgptSelectionModel)

        b, seq_len, win = 2, 10, 2 * ds_cfg.audio_radius + 1
        prev = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, win, mc.mert_dim)
        cf, ct, cv = _rand_motif_cands(
            b, seq_len, config.effective_motif_v3_cand_dim(ds_cfg, mc)
        )

        with torch.no_grad():
            audio_ctx, _ = model.encode_audio_context(step_audio, aux)
            bi_ctx = model.encode_biaudio_context(aux, audio_ctx=audio_ctx)
            cache = model.init_freerun_cache(b, audio_ctx=audio_ctx, biaudio_ctx=bi_ctx)
            step_logits = []
            for t in range(seq_len):
                out_s, cache = model.forward_step(
                    prev[:, t : t + 1],
                    aux[:, t : t + 1, :],
                    cache,
                    step_idx=t,
                    motif_cand_feats=cf[:, t : t + 1],
                    motif_cand_targets=ct[:, t : t + 1],
                    motif_cand_valid=cv[:, t : t + 1],
                )
                self.assertEqual(tuple(out_s["logits"].shape), (b, 1, 256))
                step_logits.append(out_s["logits"])
            inc_logits = torch.cat(step_logits, dim=1)
            ref_logits = model(
                prev,
                aux,
                audio_ctx=audio_ctx,
                biaudio_ctx=bi_ctx,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                return_future=False,
            )["logits"]
        self.assertLessEqual(float((inc_logits - ref_logits).abs().max().item()), 1e-4)

        # Mid-batch slice_freerun_cache across descending lengths [10, 7, 4].
        lengths = [10, 7, 4]
        max_n = max(lengths)
        prev3 = torch.randint(0, constants.N_ARROW_CLASSES, (3, max_n))
        prev3[:, 0] = constants.START_TOKEN_ID
        aux3 = torch.randn(3, max_n, ds_cfg.aux_dim)
        aud3 = torch.randn(3, max_n, win, mc.mert_dim)
        cf3, ct3, cv3 = _rand_motif_cands(
            3, max_n, config.effective_motif_v3_cand_dim(ds_cfg, mc)
        )
        vm3 = torch.zeros((3, max_n), dtype=torch.bool)
        for i, ln in enumerate(lengths):
            vm3[i, :ln] = True
        with torch.no_grad():
            actx3, _ = model.encode_audio_context(aud3, aux3, valid_mask=vm3)
            bctx3 = model.encode_biaudio_context(aux3, audio_ctx=actx3, valid_mask=vm3)
            c_batched = model.init_freerun_cache(
                3, audio_ctx=actx3, audio_valid_mask=vm3, biaudio_ctx=bctx3
            )
            active_b = 3
            preds: list[list[torch.Tensor]] = [[] for _ in range(3)]
            for t in range(max_n):
                while active_b > 0 and t >= lengths[active_b - 1]:
                    active_b -= 1
                    c_batched = model.slice_freerun_cache(c_batched, active_b)
                out_s, c_batched = model.forward_step(
                    prev3[:active_b, t : t + 1],
                    aux3[:active_b, t : t + 1, :],
                    c_batched,
                    step_idx=t,
                    motif_cand_feats=cf3[:active_b, t : t + 1],
                    motif_cand_targets=ct3[:active_b, t : t + 1],
                    motif_cand_valid=cv3[:active_b, t : t + 1],
                )
                for i in range(active_b):
                    preds[i].append(out_s["logits"][i : i + 1])

            for i, ln in enumerate(lengths):
                batched_i = torch.cat(preds[i], dim=1)
                ref_i = model(
                    prev3[i : i + 1, :ln],
                    aux3[i : i + 1, :ln, :],
                    audio_ctx=actx3[i : i + 1],
                    audio_valid_mask=vm3[i : i + 1],
                    biaudio_ctx=bctx3[i : i + 1, :ln],
                    motif_cand_feats=cf3[i : i + 1, :ln],
                    motif_cand_targets=ct3[i : i + 1, :ln],
                    motif_cand_valid=cv3[i : i + 1, :ln],
                    return_future=False,
                )["logits"]
                self.assertLessEqual(
                    float((batched_i - ref_i).abs().max().item()), 1e-4
                )

        # Sliding window KV truncation keeps KV length <= max_cache_len and finite.
        with torch.no_grad():
            aud12 = torch.randn(1, 12, win, mc.mert_dim)
            aux12 = torch.randn(1, 12, ds_cfg.aux_dim)
            prev12 = torch.randint(0, constants.N_ARROW_CLASSES, (1, 12))
            actx12, _ = model.encode_audio_context(aud12, aux12)
            bctx12 = model.encode_biaudio_context(aux12, audio_ctx=actx12)
            c_win = model.init_freerun_cache(
                1, audio_ctx=actx12, biaudio_ctx=bctx12, max_cache_len=6
            )
            for t in range(12):
                out_w, c_win = model.forward_step(
                    prev12[:, t : t + 1], aux12[:, t : t + 1], c_win, step_idx=t
                )
                self.assertTrue(torch.isfinite(out_w["logits"]).all())
            for kv_group in (
                c_win["pre_cross_kv"],
                c_win["cross_self_kv"],
                c_win["post_cross_kv"],
            ):
                for kv in kv_group:
                    self.assertLessEqual(int(kv[0].shape[2]), 6)

    def test_ddcl_precompute_forward_step_and_slice(self) -> None:
        """DdclSelectionModel precompute + forward_step + slice match forward."""
        torch.manual_seed(3903)
        ds_cfg = _make_ds_cfg(context_len=12, use_future_rhythm=True)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=32,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(32, 16),
            fc_dropout=0.0,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=8,
            mert_dim=16,
            ddcl_mert_hidden_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            dropout_rate=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, models.DdclSelectionModel)

        lengths = [10, 7, 4]
        max_n = max(lengths)
        s_win = ds_cfg.ddcl_audio_steps
        win = 2 * ds_cfg.audio_radius + 1
        prev = torch.randint(0, constants.N_ARROW_CLASSES, (3, max_n))
        prev[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(3, max_n, ds_cfg.aux_dim)
        past_seq = torch.randn(3, max_n, s_win, win, mc.mert_dim)
        fut_seq = torch.randn(3, max_n, s_win, win, mc.mert_dim)
        rhy_seq = torch.randn(3, max_n, s_win, constants.DDCL_FUTURE_RHYTHM_DIM)
        cf, ct, cv = _rand_motif_cands(
            3, max_n, config.effective_motif_v3_cand_dim(ds_cfg, mc)
        )

        with torch.no_grad():
            paf = model.precompute_freerun_audio_features(
                past_audio_seq=past_seq,
                future_audio_seq=fut_seq,
                future_rhythm_seq=rhy_seq,
                step_dtype=aux.dtype,
                chunk_size=4,
            )
            # 1) Forward precomputed parity for k_tgt=1 and k_tgt=4.
            ref_1 = model(
                prev,
                aux,
                past_audio=past_seq[:, -1],
                future_audio=fut_seq[:, -1],
                future_rhythm=rhy_seq[:, -1],
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                target_steps=1,
            )["logits"]
            pre_1 = model(
                prev,
                aux,
                precomputed_audio_feats={k: v[:, -1] for k, v in paf.items()},
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                target_steps=1,
            )["logits"]
            self.assertLessEqual(float((ref_1 - pre_1).abs().max().item()), 1e-5)

            k_tgt = 4
            ref_4 = model(
                prev,
                aux,
                past_audio=past_seq[:, -k_tgt:],
                future_audio=fut_seq[:, -k_tgt:],
                future_rhythm=rhy_seq[:, -k_tgt:],
                motif_cand_feats=cf[:, -k_tgt:],
                motif_cand_targets=ct[:, -k_tgt:],
                motif_cand_valid=cv[:, -k_tgt:],
                target_steps=k_tgt,
            )["logits"]
            pre_4 = model(
                prev,
                aux,
                precomputed_audio_feats={k: v[:, -k_tgt:] for k, v in paf.items()},
                motif_cand_feats=cf[:, -k_tgt:],
                motif_cand_targets=ct[:, -k_tgt:],
                motif_cand_valid=cv[:, -k_tgt:],
                target_steps=k_tgt,
            )["logits"]
            self.assertLessEqual(float((ref_4 - pre_4).abs().max().item()), 1e-5)

            # 2) Descending slice_freerun_cache + step-by-step forward_step parity.
            vm = torch.zeros((3, max_n), dtype=torch.bool)
            for i, ln in enumerate(lengths):
                vm[i, :ln] = True
            bi_ctx = model.encode_biaudio_context(aux, valid_mask=vm)
            cache = model.init_freerun_cache(
                3, precomputed_audio_feats=paf, biaudio_ctx=bi_ctx
            )
            preds: list[list[torch.Tensor]] = [[] for _ in range(3)]
            active_b = 3
            for t in range(max_n):
                while active_b > 0 and t >= lengths[active_b - 1]:
                    active_b -= 1
                    cache = model.slice_freerun_cache(cache, active_b)
                    self.assertIsNotNone(cache["lstm_hidden"])
                    self.assertTrue(cache["lstm_hidden"][0].is_contiguous())
                    self.assertTrue(cache["lstm_hidden"][1].is_contiguous())
                out_s, cache = model.forward_step(
                    prev[:active_b, t : t + 1],
                    aux[:active_b, t : t + 1, :],
                    cache,
                    step_idx=t,
                    motif_cand_feats=cf[:active_b, t],
                    motif_cand_targets=ct[:active_b, t],
                    motif_cand_valid=cv[:active_b, t],
                )
                self.assertEqual(tuple(out_s["logits"].shape), (active_b, 256))
                for i in range(active_b):
                    preds[i].append(out_s["logits"][i : i + 1])

            # Confirm exact contiguity on sliced DDCL LSTM state for cuDNN.
            self.assertIsNotNone(cache["lstm_hidden"])
            sliced_h = model.slice_freerun_cache(cache, 1)["lstm_hidden"]
            self.assertIsNotNone(sliced_h)
            self.assertTrue(sliced_h[0].is_contiguous())
            self.assertTrue(sliced_h[1].is_contiguous())

            for i, ln in enumerate(lengths):
                for t in range(ln):
                    ref_t = model(
                        prev[i : i + 1, : t + 1],
                        aux[i : i + 1, : t + 1, :],
                        past_audio=past_seq[i : i + 1, t],
                        future_audio=fut_seq[i : i + 1, t],
                        future_rhythm=rhy_seq[i : i + 1, t],
                        biaudio_ctx=bi_ctx[i : i + 1, : t + 1],
                        motif_cand_feats=cf[i : i + 1, t],
                        motif_cand_targets=ct[i : i + 1, t],
                        motif_cand_valid=cv[i : i + 1, t],
                        target_steps=1,
                    )["logits"]
                    self.assertLessEqual(
                        float((preds[i][t] - ref_t).abs().max().item()), 1e-4
                    )

    def test_k4_ddcl_precompute_forward_step_slice_and_equivariance(self) -> None:
        """K4StreamDdclSelectionModel w/ ddcl_attn_layers=2 parity, slice, & K4 equiv."""
        torch.manual_seed(3904)
        ds_cfg = _make_ds_cfg(context_len=12, use_future_rhythm=True)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=128,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(64, 32),
            fc_dropout=0.0,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=16,
            mert_dim=16,
            ddcl_mert_hidden_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            ddcl_attn_layers=2,
            ddcl_attn_heads=8,
            dropout_rate=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_ddcl_model.K4StreamDdclSelectionModel)
        with torch.no_grad():
            for blk in model.step_attn_blocks:
                blk.cross_gate.fill_(0.5)

        lengths = [10, 7, 4]
        max_n = max(lengths)
        s_win = ds_cfg.ddcl_audio_steps
        win = 2 * ds_cfg.audio_radius + 1
        prev = torch.randint(0, constants.N_ARROW_CLASSES, (3, max_n))
        prev[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(3, max_n, ds_cfg.aux_dim)
        past_seq = torch.randn(3, max_n, s_win, win, mc.mert_dim)
        fut_seq = torch.randn(3, max_n, s_win, win, mc.mert_dim)
        rhy_seq = torch.randn(3, max_n, s_win, constants.DDCL_FUTURE_RHYTHM_DIM)
        cf, ct, cv = _rand_motif_cands(
            3, max_n, config.effective_motif_v3_cand_dim(ds_cfg, mc)
        )

        with torch.no_grad():
            paf = model.precompute_freerun_audio_features(
                past_audio_seq=past_seq,
                future_audio_seq=fut_seq,
                future_rhythm_seq=rhy_seq,
                step_dtype=aux.dtype,
                chunk_size=4,
            )
            ref_1 = model(
                prev,
                aux,
                past_audio=past_seq[:, -1],
                future_audio=fut_seq[:, -1],
                future_rhythm=rhy_seq[:, -1],
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                target_steps=1,
            )["logits"]
            pre_1 = model(
                prev,
                aux,
                precomputed_audio_feats={k: v[:, -1] for k, v in paf.items()},
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                target_steps=1,
            )["logits"]
            self.assertLessEqual(float((ref_1 - pre_1).abs().max().item()), 1e-5)

            k_tgt = 4
            ref_4 = model(
                prev,
                aux,
                past_audio=past_seq[:, -k_tgt:],
                future_audio=fut_seq[:, -k_tgt:],
                future_rhythm=rhy_seq[:, -k_tgt:],
                motif_cand_feats=cf[:, -k_tgt:],
                motif_cand_targets=ct[:, -k_tgt:],
                motif_cand_valid=cv[:, -k_tgt:],
                target_steps=k_tgt,
            )["logits"]
            pre_4 = model(
                prev,
                aux,
                precomputed_audio_feats={k: v[:, -k_tgt:] for k, v in paf.items()},
                motif_cand_feats=cf[:, -k_tgt:],
                motif_cand_targets=ct[:, -k_tgt:],
                motif_cand_valid=cv[:, -k_tgt:],
                target_steps=k_tgt,
            )["logits"]
            self.assertLessEqual(float((ref_4 - pre_4).abs().max().item()), 1e-5)

            vm = torch.zeros((3, max_n), dtype=torch.bool)
            for i, ln in enumerate(lengths):
                vm[i, :ln] = True
            bi_ctx = model.encode_biaudio_context(aux, valid_mask=vm)
            cache = model.init_freerun_cache(
                3, precomputed_audio_feats=paf, biaudio_ctx=bi_ctx
            )
            preds: list[list[torch.Tensor]] = [[] for _ in range(3)]
            active_b = 3
            for t in range(max_n):
                while active_b > 0 and t >= lengths[active_b - 1]:
                    active_b -= 1
                    cache = model.slice_freerun_cache(cache, active_b)
                    self.assertIsNotNone(cache["lstm_hidden"])
                    self.assertTrue(cache["lstm_hidden"][0].is_contiguous())
                    self.assertTrue(cache["lstm_hidden"][1].is_contiguous())
                out_s, cache = model.forward_step(
                    prev[:active_b, t : t + 1],
                    aux[:active_b, t : t + 1, :],
                    cache,
                    step_idx=t,
                    motif_cand_feats=cf[:active_b, t],
                    motif_cand_targets=ct[:active_b, t],
                    motif_cand_valid=cv[:active_b, t],
                )
                self.assertEqual(tuple(out_s["logits"].shape), (active_b, 256))
                for i in range(active_b):
                    preds[i].append(out_s["logits"][i : i + 1])

            # Confirm exact contiguity on sliced DDCL LSTM state for cuDNN.
            self.assertIsNotNone(cache["lstm_hidden"])
            sliced_h = model.slice_freerun_cache(cache, 1)["lstm_hidden"]
            self.assertIsNotNone(sliced_h)
            self.assertTrue(sliced_h[0].is_contiguous())
            self.assertTrue(sliced_h[1].is_contiguous())

            for i, ln in enumerate(lengths):
                for t in range(ln):
                    ref_t = model(
                        prev[i : i + 1, : t + 1],
                        aux[i : i + 1, : t + 1, :],
                        past_audio=past_seq[i : i + 1, t],
                        future_audio=fut_seq[i : i + 1, t],
                        future_rhythm=rhy_seq[i : i + 1, t],
                        biaudio_ctx=bi_ctx[i : i + 1, : t + 1],
                        motif_cand_feats=cf[i : i + 1, t],
                        motif_cand_targets=ct[i : i + 1, t],
                        motif_cand_valid=cv[i : i + 1, t],
                        target_steps=1,
                    )["logits"]
                    self.assertLessEqual(
                        float((preds[i][t] - ref_t).abs().max().item()), 1e-4
                    )

            # Exact K4 equivariance of incremental forward_step across m in {0..3}.
            ln0 = lengths[0]
            cand_dim = int(cf.shape[-1])
            for m in constants.MIRROR_MODES:
                prev_m = model.k4_tok_table[m, prev[:1, :ln0]]
                aux_m = aux[:1, :ln0, model.aux_k4_perm[m]]
                cf_m = cf[:1, :ln0][..., model.cand_k4_perm[m, :cand_dim]]
                ct_m = ct[:1, :ln0][..., model.cand_target_k4_perm[m]]
                cv_m = cv[:1, :ln0]
                c_m = model.init_freerun_cache(
                    1,
                    precomputed_audio_feats={k: v[:1] for k, v in paf.items()},
                    biaudio_ctx=bi_ctx[:1],
                )
                for t in range(ln0):
                    out_m, c_m = model.forward_step(
                        prev_m[:, t : t + 1],
                        aux_m[:, t : t + 1, :],
                        c_m,
                        step_idx=t,
                        motif_cand_feats=cf_m[:, t],
                        motif_cand_targets=ct_m[:, t],
                        motif_cand_valid=cv_m[:, t],
                    )
                    perm_orig = preds[0][t][:, model.k4_cls_table[m]]
                    self.assertLessEqual(
                        float((out_m["logits"] - perm_orig).abs().max().item()), 2e-5
                    )


if __name__ == "__main__":
    unittest.main()
