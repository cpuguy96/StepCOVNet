"""Tests for Wave 8/9 structural KDv5 configs and PR #26 dual-EMA parity."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    losses,
    models,
    trainers,
)
from tests.selection._perf_rsi_helpers import (
    _write_tiny_mert_dataset,
)


class Pr26StructuralKdv5Test(unittest.TestCase):
    """Tests for structural KDv5 configs and PR #26 dual-EMA validation."""

    def test_wave8_d13_configs_validate_and_build(self) -> None:
        """Verify Wave-8 D13b-XXL & D13b-XL configs validate & build with K=8."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_768u_ctx256_s10_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s42_cos56.json",
                256,
                8.5e-4,
                56,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s42_cos52.json",
                160,
                9e-4,
                52,
            ),
        )
        for fname, exp_ctx, exp_lr, exp_ep in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_DDCL)
            self.assertEqual(exp.dataset.context_len, exp_ctx)
            self.assertEqual(exp.dataset.batch_size, 32)
            self.assertEqual(exp.dataset.ddcl_target_steps, 8)
            self.assertEqual(exp.dataset.ddcl_steps_per_chart, 2)
            self.assertEqual(exp.run.epoch, exp_ep)
            self.assertEqual(exp.run.steps_per_epoch, 250)
            self.assertEqual(exp.run.warmup_epochs, 4)
            self.assertEqual(exp.run.eval_every_epochs, 4)
            self.assertAlmostEqual(exp.run.learning_rate, exp_lr)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertTrue(exp.run.compile_model)
            self.assertEqual(exp.run.early_stopping_min_epochs, 20)
            self.assertEqual(exp.run.early_stopping_patience, 4)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsInstance(mdl, models.DdclSelectionModel)

    def test_wave9_structural_kdv5_configs_validate_and_smoke(self) -> None:
        """Verify all 5 Wave-9 structural KDv5 configs validate, build, & run fwd+bwd."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_1024u_ctx320_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s123_cos56.json",
                constants.MODEL_TYPE_DDCL,
                123,
            ),
            (
                "ddcl_mert_allpad_xl_ctx256_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s123_cos52.json",
                constants.MODEL_TYPE_DDCL,
                123,
            ),
            (
                "gla_mert_allpad_256d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s42_bs24_cos40.json",
                constants.MODEL_TYPE_GLA,
                42,
            ),
            (
                "itgpt_mert_allpad_deep10l_mtp2_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s42_bs24_s180_cos32.json",
                constants.MODEL_TYPE_ITGPT,
                42,
            ),
            (
                "ddc_mert_allpad_1024u_3l_ctx256_mertbn64_biaudio_causalmem_motifv3plus_futrhythm_k4rdrop_mtp2_ema_kdv5_s42_cos32.json",
                constants.MODEL_TYPE_DDC,
                42,
            ),
        )
        loaded_exps: dict[str, config.SelectionExperimentConfig] = {}
        for fname, exp_mtype, exp_seed in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, exp_mtype)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v5/allpad_w6_k4_top64.npz",
            )
            self.assertTrue(exp.run.compile_model)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsNotNone(mdl)
            loaded_exps[fname] = exp

        # Spot-check key Wave-9 structural differences.
        e_xxl = loaded_exps[specs[0][0]]
        self.assertEqual(e_xxl.model.lstm_units, 1024)
        self.assertEqual(e_xxl.model.fc_dims, (896, 448))
        self.assertEqual(e_xxl.dataset.context_len, 320)
        self.assertEqual(e_xxl.dataset.ddcl_audio_steps, 12)
        self.assertAlmostEqual(e_xxl.run.learning_rate, 7e-4)

        e_k4eq = loaded_exps[specs[1][0]]
        self.assertEqual(e_k4eq.dataset.context_len, 256)
        self.assertEqual(e_k4eq.dataset.ddcl_audio_steps, 12)
        self.assertTrue(e_k4eq.model.use_k4_equivariant_head)

        e_i10 = loaded_exps[specs[3][0]]
        self.assertEqual(e_i10.model.n_pre_cross_layers, 5)
        self.assertEqual(e_i10.model.n_cross_layers, 3)
        self.assertEqual(e_i10.model.n_post_cross_layers, 2)
        self.assertEqual(e_i10.model.prophetnet_horizons, 2)
        self.assertAlmostEqual(e_i10.dataset.motif_min_sim, 0.75)
        self.assertEqual(e_i10.dataset.batch_size, 24)
        self.assertEqual(e_i10.run.steps_per_epoch, 180)
        self.assertAlmostEqual(e_i10.run.learning_rate, 3.8e-4)

        e_c12 = loaded_exps[specs[4][0]]
        self.assertEqual(e_c12.dataset.lazy_audio_cache_size, 64)
        self.assertEqual(e_c12.run.eval_every_epochs, 4)
        self.assertEqual(e_c12.run.early_stopping_patience, 4)

        # Tiny CPU forward+backward loss smoke passes across all 5 structural setups
        # (including ItgptSelectionModel prophetnet_horizons=2 + trainers._forward_step_loss).
        torch.manual_seed(17)
        b, seq_len, mert_dim = 2, 10, 16
        for fname, exp in loaded_exps.items():
            tiny_ds = dataclasses.replace(
                exp.dataset,
                context_len=seq_len,
                ddcl_audio_steps=4,
                ddcl_target_steps=4,
                batch_size=b,
                motif_top_k=4,
            )
            cand_dim = config.effective_motif_v3_cand_dim(tiny_ds)
            cand_slots = 4 + (
                constants.MOTIF_V3_PREV_CONT_SLOTS
                if tiny_ds.use_motif_v3_prev_cont
                else 0
            )
            tiny_mc = dataclasses.replace(
                exp.model,
                lstm_units=16,
                lstm_layers=1,
                fc_dims=(16, 16),
                ddcl_target_aux_skip_dim=12,
                ddcl_mert_hidden_dim=12,
                d_model=16,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_layers=3,
                gla_chunk_size=4,
                gla_local_window=4,
                itgpt_aux_head_skip_dim=12,
                ddc_aux_head_skip_dim=12,
                ddc_step_mert_bottleneck_dim=12,
                biaudio_dim=16,
                biaudio_layers=1,
                causal_song_memory_dim=16,
                motif_v3_dim=12,
                mert_dim=mert_dim,
            )
            tiny_exp = config.SelectionExperimentConfig(
                dataset=tiny_ds,
                model=tiny_mc,
                run=dataclasses.replace(exp.run, mixed_precision=False),
            )
            mdl = models.build_selection_model(tiny_exp)
            mdl.train()
            prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
            aux_t = torch.randn(b, seq_len, tiny_ds.aux_dim)

            if tiny_mc.model_type == constants.MODEL_TYPE_DDCL:
                k_t = tiny_ds.ddcl_target_steps
                pa = torch.randn(b, k_t, tiny_ds.ddcl_audio_steps, 2, mert_dim)
                fa = torch.randn(b, k_t, tiny_ds.ddcl_audio_steps, 2, mert_dim)
                fr = torch.randn(
                    b, k_t, tiny_ds.ddcl_audio_steps, constants.DDCL_FUTURE_RHYTHM_DIM
                )
                cf = torch.randn(b, k_t, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, k_t, cand_slots, 4))
                cv = torch.ones(b, k_t, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, k_t))
                ft = torch.randint(
                    0, constants.N_ARROW_CLASSES, (b, k_t, tiny_mc.mtp_horizons)
                )
                out = mdl(
                    prev_t,
                    aux_t,
                    past_audio=pa,
                    future_audio=fa,
                    future_rhythm=fr,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_t,
                )
                loss, _ = losses.compute_selection_loss(
                    out["logits"],
                    tgt,
                    future_logits=out.get("future_logits"),
                    future_targets=ft,
                    horizon_weights=[1.0, 0.1, 0.1],
                )
            elif tiny_mc.model_type == constants.MODEL_TYPE_ITGPT:
                # Exercise trainers._forward_step_loss w/ prophetnet_horizons=2 + rdrop_dedup_audio.
                aud_half = torch.randn(b, seq_len, 2, mert_dim)
                prev_cat = torch.cat([prev_t, prev_t], dim=0)
                aux_cat = torch.cat([aux_t, aux_t], dim=0)
                tgt_cat = torch.randint(0, constants.N_ARROW_CLASSES, (2 * b, seq_len))
                valid_cat = torch.ones(2 * b, seq_len, dtype=torch.bool)
                cf_cat = torch.randn(2 * b, seq_len, cand_slots, cand_dim)
                ct_cat = torch.randint(0, 4, (2 * b, seq_len, cand_slots, 4))
                cv_cat = torch.ones(2 * b, seq_len, cand_slots, dtype=torch.bool)
                logits, loss, _ = trainers._forward_step_loss(
                    mdl,
                    is_ddcl=False,
                    is_itgpt=True,
                    prev_t=prev_cat,
                    aux_t=aux_cat,
                    step_aux_t=aux_cat,
                    targets_t=tgt_cat,
                    ddcl_kwargs={},
                    valid_t=valid_cat,
                    aud_t=aud_half,
                    teacher_probs_t=None,
                    motif_cand_kwargs={
                        "motif_cand_feats": cf_cat,
                        "motif_cand_targets": ct_cat,
                        "motif_cand_valid": cv_cat,
                    },
                    mc_cfg=tiny_mc,
                    run_cfg=tiny_exp.run,
                    global_step=1,
                    total_opt_steps=10,
                    rdrop_dedup_audio=True,
                )
                self.assertEqual(
                    logits.shape, (2 * b, seq_len, constants.N_ARROW_CLASSES)
                )
            elif tiny_mc.model_type == constants.MODEL_TYPE_GLA:
                aud_t = torch.randn(b, seq_len, 2, mert_dim)
                valid_m = torch.ones(b, seq_len, dtype=torch.bool)
                cf = torch.randn(b, seq_len, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, seq_len, cand_slots, 4))
                cv = torch.ones(b, seq_len, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
                out = mdl(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
                loss, _ = losses.compute_selection_loss(out["logits"], tgt)
            else:
                aud_t = torch.randn(b, seq_len, 2, mert_dim)
                valid_m = torch.ones(b, seq_len, dtype=torch.bool)
                cf = torch.randn(b, seq_len, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, seq_len, cand_slots, 4))
                cv = torch.ones(b, seq_len, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
                _, loss, _ = trainers._forward_step_loss(
                    mdl,
                    is_ddcl=False,
                    is_itgpt=False,
                    prev_t=prev_t,
                    aux_t=aux_t,
                    step_aux_t=aux_t,
                    targets_t=tgt,
                    ddcl_kwargs={},
                    valid_t=valid_m,
                    aud_t=aud_t,
                    teacher_probs_t=None,
                    motif_cand_kwargs={
                        "motif_cand_feats": cf,
                        "motif_cand_targets": ct,
                        "motif_cand_valid": cv,
                    },
                    mc_cfg=tiny_mc,
                    run_cfg=tiny_exp.run,
                    global_step=1,
                    total_opt_steps=10,
                )

            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {fname}")
            mdl.zero_grad(set_to_none=True)
            loss.backward()
            has_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in mdl.parameters()
            )
            self.assertTrue(has_grad, f"Missing/non-finite grads for {fname}")

    def test_pr26_dual_ema_val_parity_and_shared_ddcl_gather(self) -> None:
        """Verify PR #26 bit-exact raw+EMA parity, 50% DDCL gather reduction, and CUDA bs."""
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cuda"), None), 1024
        )
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cpu"), None), 128
        )
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cuda"), 256), 256
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds_ddcl = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=12,
                batch_size=4,
                mirror_augment=False,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                fc_dims=(16, 16),
                use_ddcl_future_rhythm=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                use_k4_equivariant_head=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                mtp_horizons=2,
            )
            val_charts = datasets.load_selection_split(ds_ddcl, split="val")
            datasets.precompute_selection_aux(
                val_charts, ds_ddcl, include_ddcl_mert_pooled=True
            )
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=ds_ddcl,
                model=mc_ddcl,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    ema_decay=0.5,
                    eval_ema_from_epoch=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "out_ddcl"),
                    seed=17,
                ),
            )
            torch.manual_seed(17)
            mdl = models.build_selection_model(exp_ddcl)
            ema = runtime.ModelEMA(mdl, momentum=0.5)
            with torch.no_grad():
                for p in mdl.parameters():
                    p.add_(0.05)
            ema.update(mdl)
            with torch.no_grad():
                for p in mdl.parameters():
                    p.sub_(0.03)
            raw_param_snapshot = [p.detach().clone() for p in mdl.parameters()]

            # Separate baseline passes vs shared evaluate_selection_charts_with_ema
            # while counting build_ddcl_step_examples invocations.
            call_count = 0
            orig_build = datasets.build_ddcl_step_examples

            def _counting_build(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
                nonlocal call_count
                call_count += 1
                return orig_build(*args, **kwargs)

            cpu_dev = torch.device("cpu")
            with mock.patch.object(
                datasets, "build_ddcl_step_examples", side_effect=_counting_build
            ):
                sep_raw = evaluation.evaluate_selection_charts(
                    mdl, val_charts, exp_ddcl, device=cpu_dev, seed=17, precision="fp32"
                )
                with ema.average_parameters(mdl):
                    sep_ema = evaluation.evaluate_selection_charts(
                        mdl,
                        val_charts,
                        exp_ddcl,
                        device=cpu_dev,
                        seed=17,
                        precision="fp32",
                    )
                sep_calls = call_count
                call_count = 0
                sh_raw, sh_ema = evaluation.evaluate_selection_charts_with_ema(
                    mdl,
                    val_charts,
                    exp_ddcl,
                    ema=ema,
                    ema_target_model=mdl,
                    device=cpu_dev,
                    seed=17,
                    precision="fp32",
                )
                shared_calls = call_count

            self.assertGreater(sep_calls, 0)
            self.assertEqual(shared_calls * 2, sep_calls)
            for snap, cur in zip(raw_param_snapshot, mdl.parameters(), strict=True):
                self.assertEqual(float((cur.detach() - snap).abs().max()), 0.0)
            for got, want in ((sh_raw, sep_raw), (sh_ema, sep_ema)):
                for key, w_val in want["micro"].items():
                    self.assertAlmostEqual(
                        float(got["micro"][key]), float(w_val), delta=1e-6
                    )
                for key, w_val in want["macro"].items():
                    self.assertAlmostEqual(
                        float(got["macro"][key]), float(w_val), delta=1e-6
                    )

            # Verify ITGPT/DDC paths (covering both batched_pairs <= ctx and single_pairs > ctx)
            # also maintain atol=1e-6 parity.
            for mtype, ctx_len in (
                (constants.MODEL_TYPE_DDC, 12),
                (constants.MODEL_TYPE_ITGPT, 8),
            ):
                ds_seq = dataclasses.replace(ds_ddcl, context_len=ctx_len)
                mc_seq = (
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=16,
                        lstm_layers=1,
                        mert_dim=16,
                        use_ddc_step_mert=True,
                        ddc_step_mert_bottleneck_dim=8,
                    )
                    if mtype == constants.MODEL_TYPE_DDC
                    else config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        mert_dim=16,
                    )
                )
                exp_seq = config.SelectionExperimentConfig(
                    dataset=ds_seq,
                    model=mc_seq,
                    run=config.SelectionRunConfig(mixed_precision=False, seed=19),
                )
                torch.manual_seed(19)
                m_seq = models.build_selection_model(exp_seq)
                e_seq = runtime.ModelEMA(m_seq, momentum=0.5)
                with torch.no_grad():
                    for p in m_seq.parameters():
                        p.add_(0.04)
                e_seq.update(m_seq)
                with torch.no_grad():
                    for p in m_seq.parameters():
                        p.sub_(0.02)
                s_raw = evaluation.evaluate_selection_charts(
                    m_seq,
                    val_charts,
                    exp_seq,
                    device=cpu_dev,
                    seed=19,
                    precision="fp32",
                )
                with e_seq.average_parameters(m_seq):
                    s_ema = evaluation.evaluate_selection_charts(
                        m_seq,
                        val_charts,
                        exp_seq,
                        device=cpu_dev,
                        seed=19,
                        precision="fp32",
                    )
                c_raw, c_ema = evaluation.evaluate_selection_charts_with_ema(
                    m_seq,
                    val_charts,
                    exp_seq,
                    ema=e_seq,
                    device=cpu_dev,
                    seed=19,
                    precision="fp32",
                )
                self.assertAlmostEqual(
                    float(c_raw["micro"]["loss"]),
                    float(s_raw["micro"]["loss"]),
                    delta=1e-6,
                )
                self.assertAlmostEqual(
                    float(c_ema["micro"]["loss"]),
                    float(s_ema["micro"]["loss"]),
                    delta=1e-6,
                )

            # Verify train_selection end-to-end dual-EMA validation works cleanly.
            with contextlib.redirect_stdout(io.StringIO()):
                summary = trainers.train_selection(
                    exp_ddcl, device="cpu", precision="fp32"
                )
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
            self.assertTrue((root / "out_ddcl" / "best.pt").exists())
            self.assertTrue((root / "out_ddcl" / "best_ema.pt").exists())


if __name__ == "__main__":
    unittest.main()
