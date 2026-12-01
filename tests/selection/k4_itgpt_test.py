"""Unit tests for PR #27: k4_itgpt 6th family, Wave-10 configs, and routing."""

from __future__ import annotations

import dataclasses
import pathlib
import sys
import unittest

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    gla_model,
    k4_itgpt_model,
    models,
    trainers,
)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _make_full_feature_dataset_cfg(
    **overrides: object,
) -> config.SelectionDatasetConfig:
    params: dict[str, object] = {
        "training_index_path": "unused.json",
        "audio_feature_type": constants.AUDIO_TYPE_MERT,
        "audio_radius": 2,
        "context_len": 16,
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


class K4StreamItgptTest(unittest.TestCase):
    """Verify k4_itgpt causality, exact K4 equivariance, AMP, configs, and routing."""

    def test_k4_itgpt_causality_equivariance_rdrop_and_amp(self) -> None:
        """Verify <=1e-6 causality, <2e-5 K4 equivariance, rdrop dedup, & bf16/fp32."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc_384 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=384,
            n_heads=8,
            n_audio_layers=1,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=64,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        m384 = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_384, run=config.SelectionRunConfig()
            )
        )
        assert isinstance(m384, k4_itgpt_model.K4StreamItgptSelectionModel)
        self.assertEqual(m384.stream_dim, 96)
        self.assertEqual(m384.stream_heads, 4)
        self.assertEqual(m384.d_audio, 256)
        self.assertEqual(m384.audio_heads, 8)
        self.assertTrue(models.is_attention_seq_model(m384))

        torch.manual_seed(42)
        mc = dataclasses.replace(
            mc_384,
            d_model=64,
            n_heads=4,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=1,
            prophetnet_horizons=2,
            dropout_rate=0.0,
            audio_dropout=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_itgpt_model.K4StreamItgptSelectionModel)
        self.assertEqual(model.stream_dim, 16)
        self.assertEqual(model.d_audio, 64)

        b, seq_len, k_cap = 2, 16, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        # MERT attack/sustain fast path uses 2-frame pre-pooled audio windows.
        step_audio = torch.randn(b, seq_len, 2, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 13:] = False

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

        # 1) Strict autoregressive causality <= 1e-6: mutate t >= 8.
        k_split = 8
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

        # 2) Exact K4 equivariance < 2e-5 across all m in {0, 1, 2, 3}.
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
            fut_err = float(
                (out_m["future_logits"][0][..., cls_perm] - out0["future_logits"][0])
                .abs()
                .max()
                .item()
            )
            self.assertLess(fut_err, 2e-5)
            tta_accum = tta_accum + unmirrored * 0.25
        self.assertLess(float((tta_accum - out0["logits"]).abs().max().item()), 2e-5)

        # 3) rdrop_dedup_audio parity & finite bfloat16 / float32 fwd+bwd.
        dup_prev = torch.cat([prev_tokens, prev_tokens], dim=0)
        dup_aux = torch.cat([aux, aux], dim=0)
        dup_aud = torch.cat([step_audio, step_audio], dim=0)
        dup_vm = torch.cat([vm, vm], dim=0)
        dup_cf = torch.cat([cf, cf], dim=0)
        dup_ct = torch.cat([ct, ct], dim=0)
        dup_cv = torch.cat([cv, cv], dim=0)
        with torch.no_grad():
            ref_rdrop = model(
                dup_prev,
                dup_aux,
                step_audio=dup_aud,
                valid_mask=dup_vm,
                audio_valid_mask=dup_vm,
                motif_cand_feats=dup_cf,
                motif_cand_targets=dup_ct,
                motif_cand_valid=dup_cv,
                rdrop_dedup_audio=False,
            )["logits"]
            dedup_rdrop = model(
                dup_prev,
                dup_aux,
                step_audio=dup_aud,
                valid_mask=dup_vm,
                audio_valid_mask=dup_vm,
                motif_cand_feats=dup_cf,
                motif_cand_targets=dup_ct,
                motif_cand_valid=dup_cv,
                rdrop_dedup_audio=True,
            )["logits"]
        self.assertLess(float((ref_rdrop - dedup_rdrop).abs().max().item()), 1e-6)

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

        # Incremental pre-encoded audio_ctx + audio_valid_mask check (T_aud > L_cur).
        model.eval()
        with torch.no_grad():
            pre_audio, _ = model.encode_audio_context(step_audio, aux, valid_mask=vm)
            pre_bi = model.encode_biaudio_context(
                aux, audio_ctx=pre_audio, valid_mask=vm
            )
            inc_out = model(
                prev_tokens[:, :6],
                aux[:, :6],
                audio_ctx=pre_audio,
                biaudio_ctx=pre_bi,
                audio_valid_mask=vm,
                return_future=False,
                motif_cand_feats=cf[:, :6],
                motif_cand_targets=ct[:, :6],
                motif_cand_valid=cv[:, :6],
            )
            self.assertLess(
                float((inc_out["logits"] - out0["logits"][:, :6]).abs().max().item()),
                1e-6,
            )

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT, d_model=66
            )

    def test_wave10_configs_and_6th_family_routing(self) -> None:
        """Verify Wave-10 configs validate/build and ensemble detects 6th family."""
        root = _repo_root()
        specs = (
            (
                "k4_itgpt_mert_allpad_384d_8l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs24_s180_cos32.json",
                constants.MODEL_TYPE_K4_ITGPT,
                256,
                24,
                180,
                32,
                False,
            ),
            (
                "k4_gla_mert_allpad_320d_9l_ctx512_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs16_s150_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                512,
                16,
                150,
                40,
                True,
            ),
        )
        for name, mtype, ctx, bs, steps, epochs, use_compile in specs:
            exp = config.SelectionExperimentConfig.from_json(
                root / "configs" / "selection" / name
            )
            self.assertEqual(exp.model.model_type, mtype)
            self.assertEqual(exp.dataset.context_len, ctx)
            self.assertEqual(exp.dataset.batch_size, bs)
            self.assertEqual(exp.model.prophetnet_horizons, 1)
            self.assertEqual(exp.run.steps_per_epoch, steps)
            self.assertEqual(exp.run.epoch, epochs)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.compile_model, use_compile)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, name[:-5])
            ds_smoke = dataclasses.replace(
                exp.dataset, audio_feature_type=constants.AUDIO_TYPE_NONE
            )
            mc_smoke = dataclasses.replace(exp.model, d_model=64, n_heads=4)
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_smoke, model=mc_smoke, run=exp.run
                )
            )
            if mtype == constants.MODEL_TYPE_K4_ITGPT:
                assert isinstance(mdl, k4_itgpt_model.K4StreamItgptSelectionModel)
                self.assertEqual(exp.run.tpu_sync_every_steps, 6)
                self.assertTrue(exp.run.tpu_compile_step_tail)
            else:
                assert isinstance(mdl, gla_model.K4StreamGlaSelectionModel)

        scripts_dir = str(root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import eval_selection_ensemble  # noqa: PLC0415

        rng = np.random.default_rng(7)
        families = [
            constants.MODEL_TYPE_DDCL,
            constants.MODEL_TYPE_DDC,
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_ITGPT,
        ]
        charts: list[datasets.SelectionChart] = []
        per_chart_logits: list[list[np.ndarray]] = []
        for si in range(4):
            n_steps = 8
            codes = rng.integers(0, 16, size=(n_steps,), dtype=np.int64)
            beats = np.linspace(0.0, 3.5, n_steps, dtype=np.float32)
            charts.append(
                datasets.SelectionChart(
                    song_key=f"song_{si}",
                    difficulty="hard",
                    meter=9,
                    bpm=120.0,
                    density=2.0,
                    times_sec=np.linspace(0.25, 2.0, n_steps, dtype=np.float32),
                    beats=beats,
                    arrow_codes=codes,
                    delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
                    delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
                    beat_phase=(beats % 1.0).astype(np.float32),
                    hold_states=np.zeros((n_steps, 4), dtype=np.float32),
                    audio_path="",
                )
            )
            per_chart_logits.append(
                [
                    rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(
                        np.float32
                    )
                    for _ in families
                ]
            )
        report = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart_logits,
            [1.0 / len(families)] * len(families),
            n_folds=2,
            model_families=families,
            hierarchical_families=True,
        )
        self.assertEqual(sorted(families), report["family_names"])
        self.assertIn(constants.MODEL_TYPE_K4_ITGPT, report["family_names"])
        self.assertEqual(len(report["family_names"]), 6)


if __name__ == "__main__":
    unittest.main()
