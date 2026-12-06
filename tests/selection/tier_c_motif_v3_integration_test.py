from __future__ import annotations

import dataclasses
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
    hold_state,
    models,
    trainers,
)
from tests.selection._selection_test_helpers import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class TierCMotifV3IntegrationTest(unittest.TestCase):
    def test_tier_c_itgpt_causality_freerun_parity_and_train_eval(self) -> None:
        """Full Tier-C ITGPT: train/eval, label-free biaudio, causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "itgpt_tier_c"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=32,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                    motif_top_k=8,
                    motif_fallback_min_lag_beats=0.5,
                    motif_dropout_prob=0.25,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=32,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=32,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.ItgptSelectionModel)
            self.assertIsNotNone(trained.motif_v3_head)
            self.assertIsNotNone(trained.biaudio_encoder)
            trained.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            aux_gt = datasets.build_aux_features(ch_gt, loaded_exp.dataset)
            cf_gt, ct_gt, cv_gt = ch_gt.get_motif_v3_candidates(
                loaded_exp.dataset, top_k=8
            )
            song_aud = ch_gt.load_song_audio()
            assert song_aud is not None
            step_aud = datasets.gather_step_audio_windows(
                song_aud, ch_gt.times_sec, radius=loaded_exp.dataset.audio_radius
            )
            prev_np = np.empty((n,), dtype=np.int64)
            prev_np[0] = constants.START_TOKEN_ID
            prev_np[1:] = ch_gt.arrow_codes[:-1]

            prev_t = torch.from_numpy(prev_np[np.newaxis])
            aux_t = torch.from_numpy(aux_gt[np.newaxis])
            aud_t = torch.from_numpy(step_aud[np.newaxis]).float()
            cf_t = torch.from_numpy(cf_gt[np.newaxis])
            ct_t = torch.from_numpy(ct_gt[np.newaxis])
            cv_t = torch.from_numpy(cv_gt[np.newaxis])
            valid_m = torch.ones((1, n), dtype=torch.bool)

            with torch.no_grad():
                # 1. Biaudio encoder strictly ignores hold/recency/foot/motif label slices.
                aux_mut_labels = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_mut_labels[:, :, sl[0] : sl[1]] += 9.0
                ac_a, _ = trained.encode_audio_context(aud_t, aux_t, valid_mask=valid_m)
                ac_b, _ = trained.encode_audio_context(
                    aud_t, aux_mut_labels, valid_mask=valid_m
                )
                torch.testing.assert_close(ac_a, ac_b, atol=0.0, rtol=0.0)
                bi_a = trained.encode_biaudio_context(
                    aux_t, audio_ctx=ac_a, valid_mask=valid_m
                )
                bi_b = trained.encode_biaudio_context(
                    aux_mut_labels, audio_ctx=ac_b, valid_mask=valid_m
                )
                torch.testing.assert_close(bi_a, bi_b, atol=0.0, rtol=0.0)

                # 2. Strict <= 1e-6 autoregressive causality on future labels (t >= k).
                k = n // 2
                prev_fut = prev_t.clone()
                prev_fut[:, k:] = (prev_fut[:, k:] + 11) % constants.VOCAB_SIZE
                aux_fut = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_fut[:, k:, sl[0] : sl[1]] += 4.5
                cf_fut = cf_t.clone()
                cf_fut[:, k:, :, :] += 2.0
                ct_fut = ct_t.clone()
                ct_fut[:, k:, :, :] = (
                    ct_fut[:, k:, :, :] + 3
                ) % constants.N_ARROW_CLASSES
                cv_fut = cv_t.clone()
                cv_fut[:, k:, :] = ~cv_fut[:, k:, :]

                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                out_fut = trained(
                    prev_fut,
                    aux_fut,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_fut,
                    motif_cand_valid=cv_fut,
                    return_future=False,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_fut[:, :k], atol=1e-6, rtol=1e-6
                )

            # 3. Teacher-forced vs incremental autoregressive logit parity <= 1e-5.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_logits)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            # 4. Free-run generation must NOT depend on chart.arrow_codes.
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            # 5. Grounding diagnostics run cleanly.
            g_rep = evaluation.diagnose_selection_grounding(
                trained, val_charts, loaded_exp, device=torch.device("cpu")
            )
            self.assertTrue(np.isfinite(g_rep["modes"]["none"]["micro"]["loss"]))

            # 6. K4-TTA Klein-4 equivariance with Motif v3 + K4 pointer-copy + 2-foot stance + biaudio.
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig,
                hold_state.mirror_class_distribution(k4_lr, 1),
                atol=1e-4,
            )

    def test_tier_c_ddc_and_ddcl_causality_parity_and_ensemble(self) -> None:
        """Verify Tier-C features on DDC + DDCL: train, causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=8,
                motif_fallback_min_lag_beats=0.5,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )

            ddc_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=24,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddc_tier_c"),
                ),
            )
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=24,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddcl_tier_c"),
                ),
            )
            trainers.train_selection(ddc_exp, device="cpu", precision="fp32")
            trainers.train_selection(ddcl_exp, device="cpu", precision="fp32")

            ddc_m, ddc_loaded, _ = models.load_selection_checkpoint(
                root / "ddc_tier_c" / "best.pt", device="cpu"
            )
            ddcl_m, ddcl_loaded, _ = models.load_selection_checkpoint(
                root / "ddcl_tier_c" / "best.pt", device="cpu"
            )
            assert isinstance(ddc_m, models.DdcSelectionModel)
            assert isinstance(ddcl_m, models.DdclSelectionModel)
            ddc_m.eval()
            ddcl_m.eval()

            val_charts = datasets.load_selection_split(ds_cfg, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )

            # DDC strict causality <= 1e-6 on future labels.
            aux_gt = datasets.build_aux_features(ch_gt, ds_cfg)
            cf_gt, ct_gt, cv_gt = ch_gt.get_motif_v3_candidates(ds_cfg, top_k=8)
            prev_np = np.empty((n,), dtype=np.int64)
            prev_np[0] = constants.START_TOKEN_ID
            prev_np[1:] = ch_gt.arrow_codes[:-1]
            prev_t = torch.from_numpy(prev_np[np.newaxis])
            aux_t = torch.from_numpy(aux_gt[np.newaxis])
            cf_t = torch.from_numpy(cf_gt[np.newaxis])
            ct_t = torch.from_numpy(ct_gt[np.newaxis])
            cv_t = torch.from_numpy(cv_gt[np.newaxis])
            k = n // 2
            prev_fut = prev_t.clone()
            prev_fut[:, k:] = 7
            aux_fut = aux_t.clone()
            for sl in (
                ds_cfg.hold_state_slice,
                ds_cfg.panel_recency_slice,
                ds_cfg.motif_slice,
                ds_cfg.foot_stance_slice,
            ):
                assert sl is not None
                aux_fut[:, k:, sl[0] : sl[1]] += 3.0
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 2.0
            with torch.no_grad():
                ddc_a = ddc_m(
                    prev_t,
                    aux_t,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                ddc_b = ddc_m(
                    prev_fut,
                    aux_fut,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                torch.testing.assert_close(
                    ddc_a[:, :k], ddc_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # Teacher-forced vs incremental step-by-step parity <= 1e-5 for both DDC & DDCL.
            for mdl, exp_loaded in ((ddc_m, ddc_loaded), (ddcl_m, ddcl_loaded)):
                tf_logits = evaluation.predict_chart_logits(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu")
                )
                state = evaluation._init_ensemble_member_state(
                    mdl, exp_loaded, ch_gt, device=torch.device("cpu")
                )
                holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
                last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
                has_active = np.zeros((constants.N_PANELS,), dtype=bool)
                foot_st = hold_state.FootStanceState()
                inc_logits = np.zeros_like(tf_logits)
                for t in range(n):
                    inc_logits[t] = evaluation._step_ensemble_member_logits(
                        state,
                        t,
                        generated=ch_gt.arrow_codes[:t],
                        holding=holding,
                        last_active_beat=last_active,
                        has_active=has_active,
                        device=torch.device("cpu"),
                        foot_state=foot_st,
                    )
                    code_t = int(ch_gt.arrow_codes[t])
                    holding = hold_state.update_hold_state(holding, code_t)
                    last_active, has_active = hold_state.update_panel_recency_state(
                        last_active, has_active, code_t, float(ch_gt.beats[t])
                    )
                    foot_st = hold_state.update_foot_stance_state(
                        foot_st,
                        code_t,
                        float(ch_gt.beats[t]),
                        float(ch_gt.times_sec[t]),
                    )
                np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

                gen_a = evaluation.generate_chart_autoregressive(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu"), greedy=True
                )
                gen_b = evaluation.generate_chart_autoregressive(
                    mdl, ch_zero, exp_loaded, device=torch.device("cpu"), greedy=True
                )
                np.testing.assert_array_equal(gen_a, gen_b)

                # K4-TTA Klein-4 equivariance on Motif v3 DDC / DDCL.
                k4_orig = evaluation.predict_chart_logits_k4_tta(
                    mdl, ch_gt, exp_loaded, device=torch.device("cpu")
                )
                ch_gt_lr = dataclasses.replace(
                    ch_gt,
                    arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                    hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                    panel_recency=(
                        hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                        if ch_gt.panel_recency is not None
                        else None
                    ),
                    foot_stance=(
                        hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                        if ch_gt.foot_stance is not None
                        else None
                    ),
                )
                k4_lr = evaluation.predict_chart_logits_k4_tta(
                    mdl, ch_gt_lr, exp_loaded, device=torch.device("cpu")
                )
                np.testing.assert_allclose(
                    k4_orig,
                    hold_state.mirror_class_distribution(k4_lr, 1),
                    atol=1e-4,
                )

            # Heterogeneous Tier-C DDC + DDCL ensemble free-run works cleanly.
            ens_gen = evaluation.generate_chart_ensemble_autoregressive(
                [(ddc_m, ddc_loaded), (ddcl_m, ddcl_loaded)],
                [ch_zero, ch_zero],
                [0.5, 0.5],
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
            )
            self.assertEqual(ens_gen.shape, (n,))

    def test_motif_v3_prev_cont_train_causality_parity_and_k4_tta(self) -> None:
        """Verify use_motif_v3_prev_cont end-to-end: (B,L,K+2,55), causality <=1e-6, parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_prev_cont=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "itgpt_prev_cont"),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            trained, loaded_exp, _ = models.load_selection_checkpoint(
                root / "itgpt_prev_cont" / "best.pt", device="cpu"
            )
            trained.eval()
            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps

            rng = np.random.default_rng(123)
            seq_b = datasets.sample_sequence_batch(
                val_charts, loaded_exp.dataset, rng, batch_size=2
            )
            self.assertEqual(
                seq_b["motif_cand_feats"].shape,
                (2, 32, 6, constants.MOTIF_V3_CAND_DIM),
            )
            ddcl_b = datasets.sample_ddcl_batch(
                val_charts, loaded_exp.dataset, rng, batch_size=3
            )
            self.assertEqual(
                ddcl_b["motif_cand_feats"].shape, (3, 6, constants.MOTIF_V3_CAND_DIM)
            )

            # Autoregressive causality <= 1e-6 when mutating future steps >= k.
            k = min(8, n // 2)
            prev_t = torch.from_numpy(seq_b["prev_tokens"])
            aux_t = torch.from_numpy(seq_b["aux"])
            aud_t = torch.from_numpy(seq_b["step_audio"])
            valid_m = torch.from_numpy(seq_b["valid_mask"])
            cf_t = torch.from_numpy(seq_b["motif_cand_feats"])
            ct_t = torch.from_numpy(seq_b["motif_cand_targets"])
            cv_t = torch.from_numpy(seq_b["motif_cand_valid"])
            prev_fut = prev_t.clone()
            prev_fut[:, k:] = (prev_fut[:, k:] + 7) % constants.N_ARROW_CLASSES
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 1.5
            with torch.no_grad():
                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                out_b = trained(
                    prev_fut,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                    return_future=False,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # Teacher-forced vs incremental step-by-step logit parity <= 1e-5.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_logits)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            # Free-run independence + K4-TTA equivariance.
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            np.testing.assert_array_equal(
                evaluation.generate_chart_autoregressive(
                    trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
                ),
                evaluation.generate_chart_autoregressive(
                    trained,
                    ch_zero,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                ),
            )
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig, hold_state.mirror_class_distribution(k4_lr, 1), atol=1e-4
            )


if __name__ == "__main__":
    unittest.main()
