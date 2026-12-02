"""Unit tests for PR #36: K4-DDCL-Attn causal RoPE self-attn & Wave-15 config."""

from __future__ import annotations

import dataclasses
import pathlib
import unittest

import torch

from stepcovnet.selection import config, constants, k4_ddcl_model, models, trainers


def _make_ddcl_dataset_cfg(**overrides: object) -> config.SelectionDatasetConfig:
    params: dict[str, object] = {
        "training_index_path": "unused.json",
        "audio_feature_type": constants.AUDIO_TYPE_MERT,
        "audio_radius": 2,
        "context_len": 10,
        "ddcl_audio_steps": 4,
        "ddcl_target_steps": 4,
        "mirror_augment": True,
        "mirror_modes": (0,),
        "use_beat_phase": True,
        "use_hold_state_input": True,
        "use_panel_recency_input": True,
        "use_density_input": True,
        "use_difficulty_input": True,
        "use_mert_accent_input": True,
        "use_motif_input": True,
        "motif_version": 3,
        "use_motif_v3_prev_cont": True,
        "use_motif_v3_rhythm_context": True,
        "use_future_rhythm_lookahead": True,
        "use_foot_stance_input": True,
        "use_sustain_to_next_input": True,
    }
    params.update(overrides)
    return config.SelectionDatasetConfig(**params)  # type: ignore[arg-type]


class K4DdclAttnTest(unittest.TestCase):
    """Verify PR #36: ddcl_attn_layers parity, causality, K4 equiv, bf16/fp16, & cfg."""

    def test_ddcl_attn_zero_parity_causality_equivariance_and_amp(self) -> None:
        """Verify (a) default=0 parity, (b) causality, (c) K4 equiv, (d) k_tgt, (e) AMP."""
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=128,
                ddcl_attn_layers=-1,
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=128,
                ddcl_attn_heads=0,
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=128,
                ddcl_attn_layers=2,
                ddcl_attn_heads=3,
            )

        ds_cfg = _make_ddcl_dataset_cfg()
        base_mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            lstm_units=128,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(64, 32),
            fc_dropout=0.0,
            use_bag_of_arrows=True,
            use_ddcl_future_rhythm=True,
            use_ddcl_target_aux_skip=True,
            ddcl_target_aux_skip_dim=16,
            mert_dim=16,
            ddcl_mert_hidden_dim=32,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
            mtp_horizons=2,
            dropout_rate=0.0,
        )
        self.assertEqual(base_mc.ddcl_attn_layers, 0)
        self.assertEqual(base_mc.ddcl_attn_heads, 8)

        torch.manual_seed(36)
        m_default = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=base_mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(m_default, k4_ddcl_model.K4StreamDdclSelectionModel)
        self.assertEqual(len(m_default.step_attn_blocks), 0)

        m_zero = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=dataclasses.replace(base_mc, ddcl_attn_layers=0),
                run=config.SelectionRunConfig(),
            )
        ).eval()
        m_zero.load_state_dict(m_default.state_dict(), strict=True)

        b, ctx_len, k_tgt, s_aud, k_cap = 2, ds_cfg.context_len, 4, 4, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, ctx_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, ctx_len, ds_cfg.aux_dim)
        past_audio = torch.randn(b, k_tgt, s_aud, 2, 16)
        future_audio = torch.randn(b, k_tgt, s_aud, 2, 16)
        future_rhythm = torch.randn(b, k_tgt, s_aud, constants.DDCL_FUTURE_RHYTHM_DIM)
        cf = torch.randn(b, k_tgt, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, k_tgt, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, k_tgt, k_cap), dtype=torch.bool)

        with torch.no_grad():
            ref_def = m_default(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
            ref_zero = m_zero(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
        # (a) ddcl_attn_layers=0 preserves exact weights & logits.
        self.assertEqual(float((ref_def - ref_zero).abs().max().item()), 0.0)

        # Build ddcl_attn_layers=2, ddcl_attn_heads=8 (stream_dim=32 -> head_dim=4).
        torch.manual_seed(37)
        mc_attn = dataclasses.replace(base_mc, ddcl_attn_layers=2, ddcl_attn_heads=8)
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_attn, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_ddcl_model.K4StreamDdclSelectionModel)
        self.assertEqual(len(model.step_attn_blocks), 2)
        for blk in model.step_attn_blocks:
            self.assertEqual(float(blk.cross_gate.abs().max().item()), 0.0)
            # Open cross_gate non-trivially to verify equivariant cross-stream mixing.
            with torch.no_grad():
                blk.cross_gate.fill_(0.5)

        with torch.no_grad():
            out4 = model(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                return_future=True,
                target_steps=k_tgt,
            )
            out1 = model(
                prev_tokens,
                aux,
                past_audio=past_audio[:, -1],
                future_audio=future_audio[:, -1],
                future_rhythm=future_rhythm[:, -1],
                motif_cand_feats=cf[:, -1],
                motif_cand_targets=ct[:, -1],
                motif_cand_valid=cv[:, -1],
                return_future=True,
                target_steps=1,
            )

        # (d) k_tgt=1 vs k_tgt=4 parity at final step.
        self.assertLessEqual(
            float((out4["logits"][:, -1, :] - out1["logits"]).abs().max().item()), 1e-5
        )
        for fl4, fl1 in zip(out4["future_logits"], out1["future_logits"], strict=True):
            self.assertLessEqual(float((fl4[:, -1, :] - fl1).abs().max().item()), 1e-5)

        # (b) Strict causality <= 1e-6 with BiAudio active and BiAudio off.
        prev_mut = prev_tokens.clone()
        prev_mut[:, -1] = (prev_mut[:, -1] + 5) % constants.N_ARROW_CLASSES
        aux_causal_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        aux_causal_mut[:, -1, non_audio_cols] += 1.5
        cf_mut = cf.clone()
        cf_mut[:, -1] = torch.randn_like(cf_mut[:, -1])
        cf_mut[:, -1, :, 0] = 1.0
        with torch.no_grad():
            out4_mut = model(
                prev_mut,
                aux_causal_mut,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )
        self.assertLessEqual(
            float(
                (out4_mut["logits"][:, :-1, :] - out4["logits"][:, :-1, :])
                .abs()
                .max()
                .item()
            ),
            1e-6,
        )

        m_nb = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=dataclasses.replace(mc_attn, use_biaudio_encoder=False),
                run=config.SelectionRunConfig(),
            )
        ).eval()
        for blk in m_nb.step_attn_blocks:
            with torch.no_grad():
                blk.cross_gate.fill_(0.5)
        with torch.no_grad():
            base_nb = m_nb(
                prev_tokens,
                aux,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
            aux_full_mut = aux.clone()
            aux_full_mut[:, -1, :] += 2.0
            pa_mut = past_audio.clone()
            pa_mut[:, -1] += 1.0
            fa_mut = future_audio.clone()
            fa_mut[:, -1] += 1.0
            fr_mut = future_rhythm.clone()
            fr_mut[:, -1] += 1.0
            mut_nb = m_nb(
                prev_mut,
                aux_full_mut,
                past_audio=pa_mut,
                future_audio=fa_mut,
                future_rhythm=fr_mut,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                target_steps=k_tgt,
            )["logits"]
        self.assertLessEqual(
            float((mut_nb[:, :-1, :] - base_nb[:, :-1, :]).abs().max().item()), 1e-6
        )

        # (c) Exact K4 equivariance < 2e-5 across all m in {0, 1, 2, 3}.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta_accum = out4["logits"].clone() * 0.0
        for m in constants.MIRROR_MODES:
            if m == 0:
                p_m, a_m, cf_m, ct_m = prev_tokens, aux, cf, ct
                cls_perm = torch.arange(constants.N_ARROW_CLASSES, dtype=torch.long)
            else:
                p_m = mirror.tok_perms[m][prev_tokens]
                a_m = mirror.mirror_aux(aux, m)
                cands_m = mirror.mirror_motif_cands(
                    {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                )
                cf_m = cands_m["motif_cand_feats"]
                ct_m = cands_m["motif_cand_targets"]
                cls_perm = mirror.cls_perms[m]
            with torch.no_grad():
                out4_m = model(
                    p_m,
                    a_m,
                    past_audio=past_audio,
                    future_audio=future_audio,
                    future_rhythm=future_rhythm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_tgt,
                )
            unm4 = out4_m["logits"][..., cls_perm]
            err = float((unm4 - out4["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            tta_accum = tta_accum + unm4 * 0.25
        self.assertLess(float((tta_accum - out4["logits"]).abs().max().item()), 2e-5)

        # (e) Finite grads under fp32 and bf16 end-to-end, plus fp16 on attn blocks.
        model.train()
        for amp_dtype in (torch.float32, torch.bfloat16):
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cpu",
                dtype=amp_dtype,
                enabled=(amp_dtype == torch.bfloat16),
            ):
                out_tr = model(
                    prev_tokens,
                    aux,
                    past_audio=past_audio,
                    future_audio=future_audio,
                    future_rhythm=future_rhythm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_tgt,
                )
                loss = out_tr["logits"].float().square().mean() + sum(
                    fl.float().square().mean() for fl in out_tr["future_logits"]
                )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"missing grad for {name}")
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

        model.zero_grad(set_to_none=True)
        x_fp16 = torch.randn(
            b * 4,
            ctx_len,
            model.lstm_stream_dim,
            dtype=torch.float32,
            requires_grad=True,
        )
        with torch.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
            y_fp16 = x_fp16
            for blk in model.step_attn_blocks:
                y_fp16 = blk(y_fp16, batch_size=b)
            loss_fp16 = y_fp16.float().square().mean()
        self.assertTrue(torch.isfinite(loss_fp16))
        loss_fp16.backward()
        assert x_fp16.grad is not None
        self.assertTrue(torch.isfinite(x_fp16.grad).all())
        for b_idx, blk in enumerate(model.step_attn_blocks):
            for p_name, param in blk.named_parameters():
                self.assertIsNotNone(param.grad, f"step_attn_blocks.{b_idx}.{p_name}")
                assert param.grad is not None
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_wave15_k4_ddcl_attn2_config_validates_and_builds(self) -> None:
        """Verify (f) Wave-15 K4-DDCL-Attn2 config validates and builds cleanly."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_path = (
            repo_root
            / "configs"
            / "selection"
            / "k4_ddcl_attn2_mert_allpad_2048u_ctx384_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_rdrop05_mtp2_ema_kdv6_s777_cos60.json"
        )
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        exp = config.SelectionExperimentConfig.from_json(cfg_path)
        self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_K4_DDCL)
        self.assertEqual(exp.model.lstm_units, 2048)
        self.assertEqual(exp.model.ddcl_attn_layers, 2)
        self.assertEqual(exp.model.ddcl_attn_heads, 8)
        self.assertEqual(exp.run.seed, 777)
        self.assertFalse(exp.run.k4_rdrop)
        self.assertEqual(exp.dataset.mirror_modes, (0,))
        self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, cfg_path.stem)
        mdl = models.build_selection_model(exp)
        assert isinstance(mdl, k4_ddcl_model.K4StreamDdclSelectionModel)
        self.assertEqual(mdl.lstm_stream_dim, 512)
        self.assertEqual(mdl.ddcl_attn_layers, 2)
        self.assertEqual(len(mdl.step_attn_blocks), 2)
        self.assertGreater(sum(p.numel() for p in mdl.parameters()), 8_000_000)


if __name__ == "__main__":
    unittest.main()
