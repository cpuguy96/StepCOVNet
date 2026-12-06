"""Unit tests for k4_gla Wave 8 configs, chunk32 cross attention, and R-Drop parity."""

from __future__ import annotations

import dataclasses
import pathlib
import unittest

import torch

from stepcovnet.selection import (
    config,
    constants,
    gla_model,
    models,
    trainers,
)
from tests.selection._k4_gla_helpers import (
    _make_full_feature_dataset_cfg,
)


class K4GlaCrossRdropTest(unittest.TestCase):
    """Unit tests for k4_gla Wave 8 configs, chunk32 cross attention, and R-Drop parity."""

    def test_wave8_k4_gla_and_tpu_i10_configs_validate_and_build(self) -> None:
        """Verify Wave-8 K4-GLA 320d s123, 384d/11L s42, & TPU I10-Full configs."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "k4_gla_mert_allpad_320d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s123_bs24_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                320,
                123,
                True,
            ),
            (
                "k4_gla_mert_allpad_384d_11l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs24_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                384,
                42,
                True,
            ),
            (
                "itgpt_mert_allpad_large_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s123_bs24_s180_cos32.json",
                constants.MODEL_TYPE_ITGPT,
                384,
                123,
                False,
            ),
        )
        for fname, mtype, d_mod, exp_seed, exp_compile in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, mtype)
            self.assertEqual(exp.model.d_model, d_mod)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(exp.run.compile_model, exp_compile)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v5/allpad_w6_k4_top64.npz",
            )
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            if mtype == constants.MODEL_TYPE_K4_GLA:
                assert isinstance(mdl, gla_model.K4StreamGlaSelectionModel)
                self.assertEqual(mdl.stream_dim, d_mod // 4)
                self.assertEqual(mdl.d_audio, 256)
                self.assertEqual(mdl.stream_heads, 4)
                self.assertEqual(exp.dataset.mirror_modes, (0,))
                self.assertFalse(exp.run.k4_rdrop)
            else:
                self.assertIsInstance(mdl, models.ItgptSelectionModel)
                self.assertEqual(exp.dataset.batch_size, 24)
                self.assertEqual(exp.run.steps_per_epoch, 180)
                self.assertEqual(exp.run.tpu_sync_every_steps, 6)
                self.assertTrue(exp.run.tpu_compile_step_tail)
                self.assertEqual(exp.run.eval_every_epochs, 2)
                self.assertAlmostEqual(exp.run.learning_rate, 0.0004)

    def test_pr31_k4_gla_cross_every_chunk32_causality_and_equivariance(self) -> None:
        """Verify PR #31: default cross_every=0 parity, cross_every=3, & chunk_size=32."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=38)
        mc_default = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_layers=6,
            n_audio_layers=1,
            gla_chunk_size=32,
            gla_local_window=8,
            gla_local_every=3,
            mert_dim=16,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
        )
        self.assertEqual(mc_default.k4_gla_cross_every, 0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA,
                d_model=64,
                k4_gla_cross_every=-1,
            )

        # 1) k4_gla_cross_every=0 preserves exact state_dict keys & forward logits.
        torch.manual_seed(31)
        m_ref = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_default, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(m_ref, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(len(m_ref.cross_layers), 0)
        self.assertIsNone(m_ref.cross_audio_proj)
        self.assertNotIn(
            "cross_audio_proj.weight",
            m_ref.state_dict(),
        )

        # ChunkedGatedLinearAttention chunk_size=32 parity vs forward_recurrent.
        gla_blk = m_ref.layers[0].mixer
        assert isinstance(gla_blk, gla_model.ChunkedGatedLinearAttention)
        self.assertEqual(gla_blk.chunk_size, 32)
        self.assertEqual(tuple(gla_blk._tril_mask.shape), (1, 1, 1, 32, 32))
        x_gla = torch.randn(2, 38, m_ref.stream_dim)
        vm_gla = torch.ones((2, 38), dtype=torch.bool)
        vm_gla[1, 33:] = False
        with torch.no_grad():
            y_chunk = gla_blk(x_gla, valid_mask=vm_gla)
            y_rec = gla_blk.forward_recurrent(x_gla, valid_mask=vm_gla)
        self.assertLess(float((y_chunk - y_rec).abs().max().item()), 1e-4)

        b, seq_len, k_cap = 2, 38, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, 2, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 33:] = False

        # Reload identical state_dict into an explicit k4_gla_cross_every=0 build.
        mc_zero = dataclasses.replace(mc_default, k4_gla_cross_every=0)
        m_zero = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_zero, run=config.SelectionRunConfig()
            )
        ).eval()
        m_zero.load_state_dict(m_ref.state_dict(), strict=True)
        with torch.no_grad():
            out_ref = m_ref(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]
            out_zero = m_zero(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )["logits"]
        self.assertEqual(float((out_ref - out_zero).abs().max().item()), 0.0)

        # 2) k4_gla_cross_every=3: 6 layers -> 2 interleaved shared-audio cross layers.
        torch.manual_seed(32)
        mc_cross = dataclasses.replace(mc_default, k4_gla_cross_every=3)
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_cross, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(len(model.cross_layers), 2)
        self.assertEqual(model._layer_to_cross_idx, {2: 0, 5: 1})
        self.assertIsNotNone(model.cross_audio_proj)

        with torch.no_grad():
            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )

        # Strict causality <= 1e-6: perturb t >= k_split.
        k_split = 19
        prev_mut = prev_tokens.clone()
        prev_mut[:, k_split:] = torch.randint(
            0, constants.N_ARROW_CLASSES, (b, seq_len - k_split)
        )
        step_aux_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        step_aux_mut[:, k_split:, non_audio_cols] = torch.randn(
            b, seq_len - k_split, len(non_audio_cols)
        )
        cf_mut = cf.clone()
        cf_mut[:, k_split:] = torch.randn(b, seq_len - k_split, k_cap, cand_dim)
        cf_mut[:, k_split:, :, 0] = 1.0
        ct_mut = ct.clone()
        ct_mut[:, k_split:] = ct[:, k_split:].flip(dims=(2,))
        cv_mut = cv.clone()
        cv_mut[:, k_split:, 2:] = False

        with torch.no_grad():
            out_mut = model(
                prev_mut,
                aux,
                step_aux=step_aux_mut,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct_mut,
                motif_cand_valid=cv_mut,
            )
        causal_err = float(
            (out_mut["logits"][:, :k_split] - out0["logits"][:, :k_split])
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(causal_err, 1e-6)

        # Exact K4 equivariance < 2e-5 across m in (0, 1, 2, 3) & 1-pass == 4-pass TTA.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta_accum = out0["logits"].clone() * 0.0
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
                out_m = model(
                    p_m,
                    a_m,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                )
            unmirrored = out_m["logits"][..., cls_perm]
            err = float((unmirrored - out0["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            tta_accum = tta_accum + unmirrored * 0.25
        self.assertLess(float((tta_accum - out0["logits"]).abs().max().item()), 2e-5)

        # Incremental pre-encoded audio_ctx + audio_valid_mask parity (T_aud > L_cur).
        with torch.no_grad():
            pre_aud, _ = model.encode_audio_context(step_audio, aux, valid_mask=vm)
            pre_bi = model.encode_biaudio_context(aux, audio_ctx=pre_aud, valid_mask=vm)
            inc_out = model(
                prev_tokens[:, :14],
                aux[:, :14],
                audio_ctx=pre_aud,
                biaudio_ctx=pre_bi,
                audio_valid_mask=vm,
                motif_cand_feats=cf[:, :14],
                motif_cand_targets=ct[:, :14],
                motif_cand_valid=cv[:, :14],
            )["logits"]
        self.assertLess(
            float((inc_out - out0["logits"][:, :14]).abs().max().item()), 1e-6
        )

        # Finite bf16 & fp32 fwd+bwd across all parameters (incl. chunk=32 & cross_layers).
        model.train()
        for dtype in (torch.float32, torch.bfloat16):
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)
            ):
                out_tr = model(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
                loss = out_tr["logits"].float().square().mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"missing grad for {name}")
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_k4_gla_rdrop_dedup_cross_and_unmasked_grad_parity(self) -> None:
        """Verify K4StreamGlaSelectionModel rdrop_dedup_audio & valid_mask=None parity."""
        torch.manual_seed(97)
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_layers=6,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=3,
            k4_gla_cross_every=3,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)

        b, seq_len, k_cap = 4, 16, 4
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux_half = torch.randn(b // 2, seq_len, ds_cfg.aux_dim)
        aux = torch.cat((aux_half, aux_half), dim=0)
        aud_half = torch.randn(b // 2, seq_len, 2 * ds_cfg.audio_radius + 1, 16)
        step_audio = torch.cat((aud_half, aud_half), dim=0)
        vm_ones = torch.ones((b, seq_len), dtype=torch.bool)
        cf = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        ct = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap, 4))
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        out_full = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=vm_ones,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=False,
        )
        out_full["logits"].square().mean().backward()
        grads_full = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        model.zero_grad(set_to_none=True)
        out_fast = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=None,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=True,
        )
        out_fast["logits"].square().mean().backward()

        self.assertLess(
            float((out_fast["logits"] - out_full["logits"]).abs().max().item()), 1e-5
        )
        for name, param in model.named_parameters():
            if name in grads_full and param.grad is not None:
                diff = float((param.grad - grads_full[name]).abs().max().item())
                self.assertLess(diff, 1e-5, f"grad mismatch for {name}: {diff}")


if __name__ == "__main__":
    unittest.main()
