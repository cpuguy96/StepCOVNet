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
    motif,
    trainers,
)
from tests.selection._selection_test_helpers import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class MotifV3RhythmAndFutureLookaheadTest(unittest.TestCase):
    """Tests for Wave-4 Motif v3 rhythm context and future rhythm lookahead."""

    def test_wave4_config_defaults_and_aux_slices(self) -> None:
        """Default Wave-4 flags stay False; enabling keeps aux & BiAudio intact."""
        ds_def = config.SelectionDatasetConfig(training_index_path="dummy.csv")
        self.assertFalse(ds_def.use_motif_v3_rhythm_context)
        self.assertFalse(ds_def.use_future_rhythm_lookahead)
        self.assertIsNone(ds_def.future_rhythm_lookahead_slice)
        self.assertEqual(
            config.effective_motif_v3_cand_dim(ds_def),
            constants.MOTIF_V3_CAND_DIM,
        )

        ds_base = config.SelectionDatasetConfig(
            training_index_path="dummy.csv",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            use_sustain_to_next_input=True,
        )
        ds_w4 = dataclasses.replace(
            ds_base,
            use_motif_v3_rhythm_context=True,
            use_future_rhythm_lookahead=True,
        )
        self.assertEqual(
            ds_w4.aux_dim,
            ds_base.aux_dim + constants.FUTURE_RHYTHM_LOOKAHEAD_DIM,
        )
        s2n_sl = ds_w4.sustain_to_next_slice
        look_sl = ds_w4.future_rhythm_lookahead_slice
        self.assertIsNotNone(s2n_sl)
        self.assertIsNotNone(look_sl)
        assert s2n_sl is not None and look_sl is not None
        self.assertEqual(look_sl[0], s2n_sl[1])
        self.assertEqual(look_sl[1] - look_sl[0], constants.FUTURE_RHYTHM_LOOKAHEAD_DIM)
        self.assertEqual(look_sl[1], ds_w4.aux_dim)
        # Future rhythm lookahead contains zero arrow labels, so BiAudio retains it.
        audio_idx = set(ds_w4.audio_aux_indices)
        for col in range(look_sl[0], look_sl[1]):
            self.assertIn(col, audio_idx)
        self.assertEqual(
            config.effective_motif_v3_cand_dim(ds_w4),
            constants.MOTIF_V3_CAND_PLUS_DIM,
        )
        self.assertEqual(constants.MOTIF_V3_CAND_PLUS_DIM, 59)

        # Round-trip serialization preserves both flags.
        exp = config.SelectionExperimentConfig(
            dataset=ds_w4,
            model=config.SelectionModelConfig(),
            run=config.SelectionRunConfig(),
        )
        loaded = config.SelectionExperimentConfig.from_dict(exp.as_dict())
        self.assertTrue(loaded.dataset.use_motif_v3_rhythm_context)
        self.assertTrue(loaded.dataset.use_future_rhythm_lookahead)

    def test_motif_v3_rhythm_context_exact_causality_k4_and_step_parity(self) -> None:
        """Verify Wave-4 [55..58] values, strict causality, K4 invariance, and cache."""
        # Sequence engineered with repeated motifs and consecutive D/U chains:
        # 0:L(0100->64? no, use _arrow_code), let's spell exact rows:
        # 0:D, 1:U, 2:D -> at s=3: consec_du[3]=3
        # 3:L -> resets -> at s=4: consec_du[4]=0
        # 4:D, 5:U, 6:R -> at s=7: D(7), U(8), R? No: use D(4),U(5),D(6) so at s=7 consec_du=3,
        # and at s=7 match candidate j=3? Let's test exact values cleanly!
        rows = [
            "0100",  # 0: D (consec_du before 0 = 0)
            "0010",  # 1: U (consec_du before 1 = 1)
            "0100",  # 2: D (consec_du before 2 = 2)
            "1000",  # 3: L (consec_du before 3 = 3)
            "0100",  # 4: D (consec_du before 4 = 0)
            "0010",  # 5: U (consec_du before 5 = 1)
            "0100",  # 6: D (consec_du before 6 = 2)
            "0001",  # 7: R (consec_du before 7 = 3)
        ]
        codes = np.array([_arrow_code(r) for r in rows], dtype=np.int64)
        # Beats: bar 0 (0.0..3.5) and bar 1 (4.0, 4.5, 5.0, 7.9 -> 7.9%4=3.9 vs 3.5 diff=0.4;
        # set beat[6]=2.0, beat[7]=4.0 and beat[3]=7.9 for circular wrap test: |(3.9)-(0.0)| -> 0.1<=0.125)
        beats = np.array([0.0, 0.5, 1.0, 7.9, 1.5, 2.0, 2.5, 4.0], dtype=np.float64)
        n = len(codes)
        top_k = 2
        cand_idx = np.full((n, top_k), -1, dtype=np.int64)
        cand_sim = np.zeros((n, top_k), dtype=np.float32)
        cand_lag = np.zeros((n, top_k), dtype=np.float32)
        # At t=7: candidate j=3 shares L<->R (m=1 LR flip) across p1(D==D), p2(U==U), p3(D==D),
        # consec_du[7]=3 == consec_du[3]=3, and circular bar phase |4.0%4 - 7.9%4| = 0.1 <= 0.125!
        cand_idx[7, 0] = 3
        cand_sim[7, 0] = 0.9
        cand_lag[7, 0] = 3.9
        # Candidate j=4 has p1(D!=L) -> p12_same_m=0, p123_same_m=0, consec_du[4]=0!=3 -> 0,
        # bar phase |0.0 - 1.5|=1.5 > 0.125 -> 0.
        cand_idx[7, 1] = 4
        cand_sim[7, 1] = 0.5
        cand_lag[7, 1] = 2.5
        motif_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0],
            match_sim=cand_sim[:, 0],
            match_beat_lag=cand_lag[:, 0],
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        self.assertEqual(cf_seq.shape, (n, top_k + 2, 59))
        # Candidate 0 at t=7 matches all 4 context flags.
        np.testing.assert_allclose(cf_seq[7, 0, 55:59], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        # Candidate 1 at t=7 matches none.
        np.testing.assert_allclose(cf_seq[7, 1, 55:59], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        # Bit-exact step-by-step vs vectorized sequence parity.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t,
                codes[:t],
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(cf_s, cf_seq[t], atol=1e-6)
            np.testing.assert_array_equal(ct_s, ct_seq[t])
            np.testing.assert_array_equal(cv_s, cv_seq[t])

        # Strict causality: mutating codes[6:] must not change features[<=6].
        codes_fut = codes.copy()
        codes_fut[6:] = _arrow_code("1111")
        cf_fut, _, _ = motif.compute_motif_v3_candidates_sequence(
            codes_fut,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        np.testing.assert_allclose(cf_seq[:7], cf_fut[:7], atol=1e-6)

        # Klein-4 invariance of [55:59] across all mirror modes 0..3.
        for mode in range(4):
            m_codes = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, _, _ = motif.compute_motif_v3_candidates_sequence(
                m_codes,
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(
                cf_m[:, :, 55:59], cf_seq[:, :, 55:59], atol=1e-6
            )

        # Cache key separation in SelectionChart.get_motif_v3_candidates.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_rhythm_context=False,
            )
            ds_on = dataclasses.replace(ds_off, use_motif_v3_rhythm_context=True)
            ch = datasets.load_selection_split(ds_off, split="val")[0]
            cf_55, _, _ = ch.get_motif_v3_candidates(ds_off, mirror_mode=0)
            cf_59, _, _ = ch.get_motif_v3_candidates(ds_on, mirror_mode=0)
            self.assertEqual(cf_55.shape[-1], 55)
            self.assertEqual(cf_59.shape[-1], 59)
            np.testing.assert_allclose(cf_59[:, :, :55], cf_55, atol=1e-6)

    def test_future_rhythm_lookahead_exact_and_arrow_invariant(self) -> None:
        """Verify future rhythm lookahead values, zero arrow dependence, and cache key."""
        # Beats: 3 fast 16ths (0.25) -> gap (1.0) -> 2 fast 16ths (0.25)
        beats = np.array([0.0, 0.25, 0.5, 0.75, 1.75, 2.0, 2.25], dtype=np.float32)
        dt_prev = np.zeros_like(beats)
        dt_prev[1:] = beats[1:] - beats[:-1]
        dt_next = np.zeros_like(beats)
        dt_next[:-1] = beats[1:] - beats[:-1]

        feat = motif.compute_future_rhythm_lookahead_features(dt_prev, dt_next)
        self.assertEqual(feat.shape, (len(beats), 8))
        denom = float(np.log1p(constants.MAX_DELTA_BEATS))
        # At t=0: dt_next[0..3] = [0.25, 0.25, 0.25, 1.0]; dt_next[3]=1.0, dt_next[4]=0.25
        self.assertAlmostEqual(
            float(feat[0, 0]), float(np.log1p(1.0) / denom), places=5
        )  # dt_next_3
        self.assertAlmostEqual(
            float(feat[0, 1]), float(np.log1p(0.25) / denom), places=5
        )  # dt_next_4
        self.assertAlmostEqual(
            float(feat[0, 2]), float(np.log1p(1.0) / denom), places=5
        )  # max_ahead
        self.assertAlmostEqual(
            float(feat[0, 3]), float(np.log1p(0.25) / denom), places=5
        )  # min_ahead
        # From t=0, steps 0,1,2 have dt_next=0.25 (stream_len_ahead=3 -> 3/8).
        self.assertAlmostEqual(float(feat[0, 4]), 3.0 / 8.0, places=5)
        self.assertAlmostEqual(float(feat[0, 5]), 0.0, places=5)
        # Step t=3 is exiting fast stream into gap (dt_prev[3]=0.25, dt_next[3]=1.0).
        self.assertAlmostEqual(float(feat[3, 6]), 1.0, places=6)
        self.assertAlmostEqual(float(feat[3, 7]), 0.0, places=6)
        # Step t=4 is entering fast stream from gap (dt_prev[4]=1.0, dt_next[4]=0.25).
        self.assertAlmostEqual(float(feat[4, 6]), 0.0, places=6)
        self.assertAlmostEqual(float(feat[4, 7]), 1.0, places=6)
        # Behind step t=3 has 3 fast steps (dt_prev[1,2,3]=0.25 -> 3/8).
        self.assertAlmostEqual(float(feat[3, 5]), 3.0 / 8.0, places=5)

        # Chart-level aux invariance to future/all arrow mutations and K4 mirroring.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_future_rhythm_lookahead=False,
            )
            ds_on = dataclasses.replace(ds_off, use_future_rhythm_lookahead=True)
            ch = datasets.load_selection_split(ds_on, split="val")[0]
            aux_off = datasets.build_aux_features(ch, ds_off)
            aux_on = datasets.build_aux_features(ch, ds_on)
            self.assertEqual(aux_on.shape[1] - aux_off.shape[1], 8)
            zero_codes = np.zeros_like(ch.arrow_codes)
            ch_mut = dataclasses.replace(
                ch,
                arrow_codes=zero_codes,
                hold_states=hold_state.compute_causal_hold_states(zero_codes),
            )
            aux_mut = datasets.build_aux_features(ch_mut, ds_on)
            sl = ds_on.future_rhythm_lookahead_slice
            assert sl is not None
            np.testing.assert_allclose(
                aux_on[:, sl[0] : sl[1]], aux_mut[:, sl[0] : sl[1]], atol=1e-6
            )
            for mode in range(4):
                aux_m = datasets.build_aux_features(ch, ds_on, mirror_mode=mode)
                np.testing.assert_allclose(
                    aux_m[:, sl[0] : sl[1]], aux_on[:, sl[0] : sl[1]], atol=1e-6
                )

    def test_wave4_e2e_ddc_ddcl_itgpt_train_causality_parity_k4(self) -> None:
        """Train/eval DDC, DDCL, and ITGPT w/ Wave-4 + BiAudio; verify causality <=1e-6 & parity <=1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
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
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_w4",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                    ),
                ),
                (
                    "ddcl_w4",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(32, 32),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=16,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_w4",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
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
                        biaudio_layers=1,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    trained, loaded_exp, _ = models.load_selection_checkpoint(
                        root / name / "best.pt", device="cpu"
                    )
                    trained.eval()
                    val_charts = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )
                    ch_gt = val_charts[0]
                    n = ch_gt.n_steps

                    # Batch shapes carry cand_dim=59.
                    rng = np.random.default_rng(7)
                    seq_b = datasets.sample_sequence_batch(
                        val_charts, loaded_exp.dataset, rng, batch_size=2
                    )
                    exp_slots = config.effective_motif_v3_num_candidates(
                        loaded_exp.dataset, loaded_exp.model
                    )
                    self.assertEqual(
                        seq_b["motif_cand_feats"].shape,
                        (2, 32, exp_slots, constants.MOTIF_V3_CAND_PLUS_DIM),
                    )

                    # Strict autoregressive causality <= 1e-6 via predict_chart_logits.
                    k = min(8, n // 2)
                    fut_codes = ch_gt.arrow_codes.copy()
                    fut_codes[k:] = (fut_codes[k:] + 9) % constants.N_ARROW_CLASSES
                    ch_fut = dataclasses.replace(
                        ch_gt,
                        arrow_codes=fut_codes,
                        hold_states=hold_state.compute_causal_hold_states(fut_codes),
                        panel_recency=None,
                        foot_stance=None,
                    )
                    tf_logits = evaluation.predict_chart_logits(
                        trained, ch_gt, loaded_exp, device=torch.device("cpu")
                    )
                    tf_fut = evaluation.predict_chart_logits(
                        trained, ch_fut, loaded_exp, device=torch.device("cpu")
                    )
                    np.testing.assert_allclose(
                        tf_logits[: k + 1], tf_fut[: k + 1], atol=1e-6, rtol=1e-6
                    )

                    # Incremental decoding vs predict_chart_logits parity <= 1e-5.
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
                            foot_st,
                            code_t,
                            float(ch_gt.beats[t]),
                            float(ch_gt.times_sec[t]),
                        )
                    np.testing.assert_allclose(
                        tf_logits, inc_logits, atol=1e-5, rtol=1e-5
                    )

                    # Free-run independence + K4-TTA equivariance.
                    ch_zero = dataclasses.replace(
                        ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
                    )
                    np.testing.assert_array_equal(
                        evaluation.generate_chart_autoregressive(
                            trained,
                            ch_gt,
                            loaded_exp,
                            device=torch.device("cpu"),
                            greedy=True,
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
                        hold_states=hold_state.mirror_panel_features(
                            ch_gt.hold_states, 1
                        ),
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
                        k4_orig,
                        hold_state.mirror_class_distribution(k4_lr, 1),
                        atol=1e-4,
                    )


if __name__ == "__main__":
    unittest.main()
