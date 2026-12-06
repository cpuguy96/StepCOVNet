"""Unit & integration tests for PR #19 k4_gla causality, equivariance, AMP, and Wave 7."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    gla_model,
    models,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)
from tests.selection._k4_gla_helpers import (
    _make_full_feature_dataset_cfg,
    _write_two_corpus_dataset,
)


class K4StreamGlaTest(unittest.TestCase):
    """Unit & integration tests for PR #19 k4_gla causality, equivariance, AMP, and Wave 7."""

    def test_k4_perm_tables_match_k4_batch_mirror_bit_exact(self) -> None:
        """Verify aux_k4_perm & cand_k4_perm match _K4BatchMirror with atol=0."""
        torch.manual_seed(17)
        ds_cfg = _make_full_feature_dataset_cfg()
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))

        aux_perm = gla_model.build_aux_k4_perm_table(
            ds_cfg.aux_dim,
            hold_state_slice=ds_cfg.hold_state_slice,
            panel_recency_slice=ds_cfg.panel_recency_slice,
            motif_slice=ds_cfg.motif_slice,
            foot_stance_slice=ds_cfg.foot_stance_slice,
        )
        aux = torch.randn(2, 12, ds_cfg.aux_dim)
        torch.testing.assert_close(aux[..., aux_perm[0]], aux, atol=0.0, rtol=0.0)
        for m in (1, 2, 3):
            expected_aux = mirror.mirror_aux(aux, m)
            torch.testing.assert_close(
                aux[..., aux_perm[m]], expected_aux, atol=0.0, rtol=0.0
            )
            # Check Klein-4 group closure: stream s on m-mirrored == stream s ^ m.
            for s in constants.MIRROR_MODES:
                torch.testing.assert_close(
                    expected_aux[..., aux_perm[s]],
                    aux[..., aux_perm[s ^ m]],
                    atol=0.0,
                    rtol=0.0,
                )

        for cand_dim in (
            constants.MOTIF_V3_CAND_DIM,
            constants.MOTIF_V3_CAND_PLUS_DIM,
        ):
            cand_perm = gla_model.build_cand_k4_perm_table(cand_dim)
            cf = torch.randn(2, 10, 6, cand_dim)
            ct = torch.randint(0, constants.N_ARROW_CLASSES, (2, 10, 6, 4))
            torch.testing.assert_close(cf[..., cand_perm[0]], cf, atol=0.0, rtol=0.0)
            for m in (1, 2, 3):
                mirrored = mirror.mirror_motif_cands(
                    {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                )
                torch.testing.assert_close(
                    cf[..., cand_perm[m]],
                    mirrored["motif_cand_feats"],
                    atol=0.0,
                    rtol=0.0,
                )

    def test_k4_gla_d_audio_cap_causality_and_exact_equivariance(self) -> None:
        """Verify d_audio=min(256,d_model), causality <= 1e-6, & K4 equiv < 2e-5."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc_320 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=320,
            n_heads=8,
            n_layers=2,
            n_audio_layers=1,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=2,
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
        )
        m320 = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_320, run=config.SelectionRunConfig()
            )
        )
        assert isinstance(m320, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(m320.stream_dim, 80)
        self.assertEqual(m320.stream_heads, 4)
        self.assertEqual(m320.d_audio, 256)
        self.assertEqual(m320.audio_heads, 8)
        self.assertTrue(models.is_attention_seq_model(m320))

        torch.manual_seed(29)
        mc = dataclasses.replace(
            mc_320,
            d_model=64,
            n_heads=4,
            n_layers=3,
            gla_local_every=3,
            prophetnet_horizons=2,
            dropout_rate=0.0,
            audio_dropout=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(model.stream_dim, 16)
        self.assertEqual(model.d_audio, 64)

        b, seq_len, k_cap = 2, 16, 4
        win_len = 2 * ds_cfg.audio_radius + 1
        cand_dim = (
            constants.MOTIF_V3_CAND_PLUS_DIM
            if ds_cfg.use_motif_v3_rhythm_context
            else constants.MOTIF_V3_CAND_DIM
        )
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, win_len, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        # Build mutually consistent K4 cand_targets[b, t, j, k] = MIRROR_TABLES[k, base_c].
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)  # (4, 256)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()  # (B, L, K, 4)
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 13:] = False

        with torch.no_grad():
            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )

        # 1) Strict causality <= 1e-6: mutate tokens, causal aux, & cands at t >= 8.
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
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                )
            unmirrored_logits = out_m["logits"][..., cls_perm]
            err = float((unmirrored_logits - out0["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            fut_err = float(
                (out_m["future_logits"][0][..., cls_perm] - out0["future_logits"][0])
                .abs()
                .max()
                .item()
            )
            self.assertLess(
                fut_err, 2e-5, f"K4 future head equivariance failed for m={m}"
            )
            tta_accum = tta_accum + unmirrored_logits * 0.25

        # 1-pass vs 4-pass K4-TTA parity.
        tta_diff = float((tta_accum - out0["logits"]).abs().max().item())
        self.assertLess(tta_diff, 2e-5)

        # Config validation rejects bad d_model for k4_gla.
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA, d_model=66
            )

    def test_k4_gla_amp_fp16_and_bf16_finite_forward_backward(self) -> None:
        """Verify fp16 & bf16 autocast forward/backward produce finite grads on CPU."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_GLA,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_audio_layers=1,
            gla_chunk_size=8,
            gla_local_window=8,
            gla_local_every=3,
            mert_dim=16,
            use_rvq=False,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
        )
        for amp_dtype in (torch.bfloat16, torch.float16):
            torch.manual_seed(37)
            model = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                )
            ).train()
            prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12))
            prev_tokens[:, 0] = constants.START_TOKEN_ID
            aux = torch.randn(2, 12, ds_cfg.aux_dim)
            step_audio = torch.randn(2, 12, 2 * ds_cfg.audio_radius + 1, 16)
            mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
            base_c = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12, 3))
            cf = torch.randn(2, 12, 3, constants.MOTIF_V3_CAND_PLUS_DIM)
            cf[..., 0] = 1.0
            ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
            cv = torch.ones((2, 12, 3), dtype=torch.bool)
            targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 12))

            with torch.autocast(device_type="cpu", dtype=amp_dtype):
                out = model(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
            logits = out["logits"]
            self.assertEqual(logits.dtype, torch.float32)
            self.assertTrue(torch.isfinite(logits).all())
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, constants.N_ARROW_CLASSES), targets.reshape(-1)
            )
            loss.backward()
            grad_norms = [
                p.grad.abs().max().item()
                for p in model.parameters()
                if p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 0)
            self.assertTrue(all(np.isfinite(g) for g in grad_norms))

    def test_k4_gla_e2e_train_eval_freerun_and_wave7_config(self) -> None:
        """Verify k4_gla trains, evaluates (bs=1 vs bs=4 & K4-TTA), freerun, & Wave-7 JSON."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_path = (
            repo_root
            / "configs/selection/k4_gla_mert_allpad_320d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv4_s42_bs24_cos40.json"
        )
        wave7_exp = config.SelectionExperimentConfig.from_json(cfg_path)
        self.assertEqual(wave7_exp.model.model_type, constants.MODEL_TYPE_K4_GLA)
        self.assertEqual(wave7_exp.model.d_model, 320)
        self.assertEqual(wave7_exp.model.n_layers, 9)
        self.assertEqual(wave7_exp.model.prophetnet_horizons, 1)
        self.assertEqual(wave7_exp.dataset.mirror_modes, (0,))
        self.assertFalse(wave7_exp.run.k4_rdrop)
        self.assertAlmostEqual(wave7_exp.run.rdrop_kl_weight, 0.5)
        wave7_model = models.build_selection_model(wave7_exp)
        assert isinstance(wave7_model, gla_model.K4StreamGlaSelectionModel)
        self.assertEqual(wave7_model.stream_dim, 80)
        self.assertEqual(wave7_model.d_audio, 256)
        self.assertEqual(wave7_model.stream_heads, 4)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            final_idx, frax_idx = _write_two_corpus_dataset(
                root, n_steps_short=12, n_steps_long=20
            )
            run_dir = root / "k4_gla_run"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(final_idx),
                    data_root=str(root / "final_data"),
                    extra_sources=(
                        (str(frax_idx), str(root / "literature_fraxtil_orig")),
                    ),
                    audio_feature_type=constants.AUDIO_TYPE_MERT,
                    audio_radius=2,
                    context_len=16,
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
                    motif_min_lag_beats=4.0,
                    motif_min_sim=0.5,
                    motif_top_k=4,
                    use_motif_v3_prev_cont=True,
                    use_motif_v3_rhythm_context=True,
                    use_future_rhythm_lookahead=True,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_K4_GLA,
                    d_model=64,
                    n_heads=4,
                    n_layers=3,
                    n_audio_layers=1,
                    gla_chunk_size=8,
                    gla_local_window=8,
                    gla_local_every=3,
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
                    mert_dim=16,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=16,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=False,
                    fuse_rdrop_batch=True,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    mixed_precision=False,
                    eval_precision="fp32",
                    seed=42,
                    model_output_dir=str(run_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((run_dir / "best.pt").is_file())

            reloaded, _, _ = models.load_selection_checkpoint(
                run_dir / "best.pt", device="cpu"
            )
            val_charts = datasets.load_selection_split(exp.dataset, split="val")
            rep_bs1 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                exp,
                device=torch.device("cpu"),
                eval_chart_batch_size=1,
            )
            rep_bs4 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                exp,
                device=torch.device("cpu"),
                eval_chart_batch_size=4,
            )
            self.assertAlmostEqual(
                float(rep_bs1["micro"]["loss"]),
                float(rep_bs4["micro"]["loss"]),
                places=5,
            )

            eval_dir = run_dir / "eval_out"
            rc = selection_eval.main(
                [
                    "--checkpoints",
                    str(run_dir / "best.pt"),
                    "--output_dir",
                    str(eval_dir),
                    "--corpus_breakdown",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--diagnose_freerun",
                    "--freerun_batch_size",
                    "2",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads((eval_dir / "best.json").read_text("utf-8"))
            self.assertIn("eval", report)
            self.assertIn("k4_tta", report)
            self.assertIn("corpus_breakdown", report)
            self.assertIn("final_data", report["corpus_breakdown"])
            self.assertIn("fraxtil", report["corpus_breakdown"])
            # 1-pass k4_gla loss equals 4-pass K4-TTA loss by exact equivariance.
            self.assertAlmostEqual(
                float(report["eval"]["micro"]["loss"]),
                float(report["k4_tta"]["micro"]["loss"]),
                places=4,
            )
            self.assertAlmostEqual(
                float(report["freerun_constrained"]["hard_validity"]), 1.0, places=5
            )


if __name__ == "__main__":
    unittest.main()
