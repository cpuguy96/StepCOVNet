"""Tier-C motif candidate, foot stance, and ITGPT causality integration tests."""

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
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class TierCMotifCandidatesTest(unittest.TestCase):
    def test_tier_c_config_defaults_and_slices(self) -> None:
        """All Tier-C flags default False; motif_version=3 defaults motif_top_k=8."""
        ds_def = config.SelectionDatasetConfig(training_index_path="idx.json")
        mc_def = config.SelectionModelConfig()
        self.assertEqual(ds_def.motif_version, 1)
        self.assertEqual(ds_def.motif_top_k, 5)
        self.assertFalse(ds_def.use_foot_stance_input)
        self.assertFalse(ds_def.use_sustain_to_next_input)
        self.assertFalse(ds_def.use_motif_v3_prev_cont)
        self.assertFalse(mc_def.use_motif_v3_attention)
        self.assertFalse(mc_def.use_motif_v3_pointer_copy)
        self.assertFalse(mc_def.use_biaudio_encoder)
        self.assertFalse(config.uses_motif_v3(ds_def, mc_def))

        ds_v3 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=3,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
        )
        self.assertEqual(ds_v3.motif_top_k, 8)
        self.assertEqual(ds_v3.active_motif_top_k, 8)
        self.assertEqual(ds_v3.motif_feature_dim, 84)
        # 104 (v2) + 15 (foot_stance) + 6 (sustain_to_next) = 125
        self.assertEqual(ds_v3.aux_dim, 125)
        self.assertEqual(ds_v3.foot_stance_slice, (104, 119))
        self.assertEqual(ds_v3.sustain_to_next_slice, (119, 125))
        aud_idx = set(ds_v3.audio_aux_indices)
        for col in range(104, 119):
            self.assertNotIn(col, aud_idx)
        for col in range(119, 125):
            self.assertIn(col, aud_idx)

        mc_v3 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=32,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            use_rvq=False,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=24,
            use_biaudio_encoder=True,
            biaudio_layers=2,
        )
        self.assertEqual(config.effective_motif_top_k(ds_v3, mc_v3), 8)
        self.assertEqual(config.effective_motif_v3_num_candidates(ds_v3, mc_v3), 8)
        ds_prev_cont = dataclasses.replace(ds_v3, use_motif_v3_prev_cont=True)
        self.assertEqual(config.effective_motif_top_k(ds_prev_cont, mc_v3), 8)
        self.assertEqual(
            config.effective_motif_v3_num_candidates(ds_prev_cont, mc_v3), 10
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "tier_c.json"
            config.SelectionExperimentConfig(
                dataset=ds_prev_cont, model=mc_v3, run=config.SelectionRunConfig()
            ).to_json(p)
            loaded = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(loaded.dataset.motif_version, 3)
            self.assertEqual(loaded.dataset.motif_top_k, 8)
            self.assertTrue(loaded.dataset.use_motif_v3_prev_cont)
            self.assertTrue(loaded.dataset.use_foot_stance_input)
            self.assertTrue(loaded.dataset.use_sustain_to_next_input)
            self.assertTrue(loaded.model.use_motif_v3_attention)
            self.assertTrue(loaded.model.use_motif_v3_pointer_copy)
            self.assertEqual(loaded.model.motif_v3_dim, 24)
            self.assertTrue(loaded.model.use_biaudio_encoder)

        # Default models leave Motif v3 and biaudio modules disabled.
        default_itgpt = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_def,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    use_rvq=False,
                ),
                run=config.SelectionRunConfig(),
            )
        )
        assert isinstance(default_itgpt, models.ItgptSelectionModel)
        self.assertIsNone(default_itgpt.motif_v3_head)
        self.assertIsNone(default_itgpt.biaudio_encoder)

        with self.assertRaises(ValueError):
            models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_def,
                    model=mc_v3,
                    run=config.SelectionRunConfig(),
                )
            )

    def test_causal_foot_stance_klein4_equivariance_and_semantics(self) -> None:
        """Verify causal 2-foot stance semantics, causality, and Klein-4 equivariance."""
        codes = np.array(
            [
                _arrow_code("0100"),  # 0: D (unanchored -> last_foot=none, consec_DU=1)
                _arrow_code("1000"),  # 1: L (anchored L, consec_DU=0)
                _arrow_code("0100"),  # 2: D (alt R on D, consec_DU=1)
                _arrow_code("0001"),  # 3: R -> crossed? Wait: L goes to R? Let's trace:
                _arrow_code("1000"),  # 4: L
                _arrow_code("2000"),  # 5: L hold start
                _arrow_code("3000"),  # 6: L hold end
                _arrow_code("1001"),  # 7: L+R jump
                _arrow_code("0010"),  # 8: U
                _arrow_code("1100"),  # 9: L+D jump
                _arrow_code("0110"),  # 10: D+U jump
                _arrow_code("0000"),  # 11: empty
            ],
            dtype=np.int64,
        )
        # Re-craft step 3 to test true crossover (L on 3 while R on 1):
        codes[3] = _arrow_code("0001")  # after L(1), D(2)->R, next step alt L on 3!
        beats = np.arange(len(codes), dtype=np.float64) * 0.5
        times = beats * 0.4
        fs = hold_state.compute_causal_foot_stance(codes, beats, times)
        self.assertEqual(fs.shape, (len(codes), constants.FOOT_STANCE_DIM))

        # Step 0: initial empty state (last_foot=none, jump/hold_end saturated 1.0)
        np.testing.assert_allclose(fs[0, :3], [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(fs[0, 3:11], 0.0, atol=1e-6)
        self.assertAlmostEqual(float(fs[0, 11]), 0.0, places=6)
        self.assertAlmostEqual(float(fs[0, 12]), 0.0, places=6)
        self.assertAlmostEqual(float(fs[0, 13]), 1.0, places=6)
        self.assertAlmostEqual(float(fs[0, 14]), 1.0, places=6)

        # Step 1 (after D): last_foot still none (Klein-4 safe!), consec_DU = 1
        np.testing.assert_allclose(fs[1, :3], [0.0, 0.0, 1.0], atol=1e-6)
        self.assertGreater(float(fs[1, 12]), 0.0)

        # Step 2 (after L): last_foot=L, foot_L=0, consec_DU=0
        np.testing.assert_allclose(fs[2, :3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[2, 3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[2, 12]), 0.0, places=6)

        # Step 3 (after D by R): last_foot=R, foot_L=0, foot_R=1, not crossed
        np.testing.assert_allclose(fs[3, :3], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[3, 7:11], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[3, 11]), 0.0, places=6)

        # Step 4 (after R pressed by L): foot_L=3, foot_R=1 -> crossed=1.0!
        np.testing.assert_allclose(fs[4, :3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(fs[4, 3:7], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(float(fs[4, 11]), 1.0, places=6)

        # Step 7 (immediately after hold_end at 6): steps_since_hold_end == 0.0
        self.assertAlmostEqual(float(fs[7, 14]), 0.0, places=6)

        # Step 8 (immediately after jump at 7): steps_since_jump == 0.0, last_foot=none
        self.assertAlmostEqual(float(fs[8, 13]), 0.0, places=6)
        np.testing.assert_allclose(fs[8, :3], [0.0, 0.0, 1.0], atol=1e-6)

        # Strict causality: mutating codes[k:] leaves fs[:k+1] unchanged.
        for k in (1, 4, 7):
            mut = codes.copy()
            mut[k:] = _arrow_code("0010")
            fs_mut = hold_state.compute_causal_foot_stance(mut, beats, times)
            np.testing.assert_allclose(fs[: k + 1], fs_mut[: k + 1], atol=1e-6)

        # Klein-4 mirror equivariance across all 4 modes on both structured & random charts.
        rng = np.random.default_rng(123)
        rand_codes = rng.integers(0, constants.N_ARROW_CLASSES, size=48, dtype=np.int64)
        rand_beats = np.cumsum(rng.choice([0.25, 0.5, 1.0], size=48))
        rand_times = rand_beats * 0.4
        for seq, seq_b, seq_t in (
            (codes, beats, times),
            (rand_codes, rand_beats, rand_times),
        ):
            base_fs = hold_state.compute_causal_foot_stance(seq, seq_b, seq_t)
            for mode in constants.MIRROR_MODES:
                mir_codes = hold_state.mirror_arrow_codes(seq, mode)
                fs_from_mir = hold_state.compute_causal_foot_stance(
                    mir_codes, seq_b, seq_t
                )
                fs_mirrored = hold_state.mirror_foot_stance_features(base_fs, mode)
                np.testing.assert_allclose(fs_from_mir, fs_mirrored, atol=1e-6)

    def test_sustain_to_next_and_motif_v3_candidates_causality_and_klein4(self) -> None:
        """Verify sustain-to-next rhythm/audio and Motif v3 candidate causality + K4."""
        n = 10
        times = np.arange(n, dtype=np.float64) * 0.25
        dp = np.array(
            [0.0, 0.25, 0.25, 0.25, 0.5, 0.20, 1.0, 0.25, 0.25, 0.25], dtype=np.float32
        )
        dn = np.array(
            [0.25, 0.25, 0.25, 0.5, 0.20, 1.0, 0.25, 0.25, 0.25, 0.0], dtype=np.float32
        )
        rng = np.random.default_rng(7)
        song_aud = rng.normal(size=(300, _SMALL_MERT_DIM)).astype(np.float32)

        s2n = motif.compute_sustain_to_next_features(
            song_aud, times, dp, dn, radius=3, audio_corruption="none"
        )
        s2n_zero = motif.compute_sustain_to_next_features(
            song_aud, times, dp, dn, radius=3, audio_corruption="zeros"
        )
        self.assertEqual(s2n.shape, (n, constants.SUSTAIN_TO_NEXT_DIM))
        # Step 5 has dp=0.20 <= 0.26 and dn=1.0 >= 0.75 -> is_fast_into_gap = 1.0
        self.assertAlmostEqual(float(s2n[5, 5]), 1.0, places=6)
        self.assertAlmostEqual(float(s2n[0, 5]), 0.0, places=6)
        self.assertAlmostEqual(float(s2n[4, 5]), 0.0, places=6)
        # Multi-horizon dt_next[t+1] and dt_next[t+2] match shifted dt_next[t].
        np.testing.assert_allclose(s2n[:-1, 3], s2n[1:, 2], atol=1e-6)
        np.testing.assert_allclose(s2n[:-2, 4], s2n[2:, 2], atol=1e-6)
        # Zeros corruption clears audio columns 0..1 while keeping rhythm columns 2..5.
        np.testing.assert_allclose(s2n_zero[:, :2], 0.0, atol=1e-6)
        np.testing.assert_allclose(s2n_zero[:, 2:], s2n[:, 2:], atol=1e-6)

        # Motif v3 candidate extraction: test j+1 == t strict causality + sequence/step parity.
        codes = np.array(
            [
                _arrow_code("1000"),
                _arrow_code("0100"),
                _arrow_code("0010"),
                _arrow_code("0001"),
                _arrow_code("1000"),
                _arrow_code("0100"),
                _arrow_code("0010"),
                _arrow_code("0001"),
                _arrow_code("2000"),
                _arrow_code("3000"),
            ],
            dtype=np.int64,
        )
        cand_idx = np.full((n, 3), -1, dtype=np.int64)
        cand_sim = np.zeros((n, 3), dtype=np.float32)
        cand_lag = np.zeros((n, 3), dtype=np.float32)
        # At t=5: cand 0 is j=4 (j+1 == 5 -> MUST NOT read arrow[5]!), cand 1 is j=1 (j+1=2 < 5)
        cand_idx[5, 0], cand_sim[5, 0], cand_lag[5, 0] = 4, 0.95, 1.0
        cand_idx[5, 1], cand_sim[5, 1], cand_lag[5, 1] = 1, 0.90, 4.0
        # At t=4: cand 0 is j=0 (exact m_star=0), cand 1 is j=3 (L<->R m_star=1, j+1=4 -> at t=5, j_cont+1 == 5!)
        cand_idx[4, 0], cand_sim[4, 0], cand_lag[4, 0] = 0, 0.92, 4.0
        cand_idx[4, 1], cand_sim[4, 1], cand_lag[4, 1] = 3, 0.88, 1.0
        # At t=5: put a non-causal j=5 in slot 0? Actually cand_idx[5,0]=4 == (t=6)-2 is causal for t=6;
        # set cand_idx[5, 2]=5 (wait slots=2) -> test t=6 step-by-step causality with codes[:6]!
        m_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0].copy(),
            match_sim=cand_sim[:, 0].copy(),
            match_beat_lag=cand_lag[:, 0].copy(),
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )
        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes, m_idx, min_sim=0.75
        )
        # Step-by-step parity across all t.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t, codes[:t], m_idx, min_sim=0.75
            )
            np.testing.assert_allclose(cf_seq[t], cf_s, atol=1e-6)
            np.testing.assert_array_equal(ct_seq[t], ct_s)
            np.testing.assert_array_equal(cv_seq[t], cv_s)

        # At t=5, cand 0 (j=4, j+1 == t) has has_next=0 and zeros in [39:55];
        # cand 1 (j=1, j+1 == 2 < 5) has has_next=1 and arrow[2] in [39:55].
        self.assertAlmostEqual(float(cf_seq[5, 0, 38]), 0.0, places=6)
        np.testing.assert_allclose(cf_seq[5, 0, 39:55], 0.0, atol=1e-6)
        self.assertAlmostEqual(float(cf_seq[5, 1, 38]), 1.0, places=6)
        np.testing.assert_allclose(
            cf_seq[5, 1, 39:55], constants.BAG_OF_ARROWS_TABLE[codes[2], :16], atol=1e-6
        )

        # Mutating codes[5:] must leave cf_seq[:6] & ct_seq[:6] bit-exact!
        codes_mut = codes.copy()
        codes_mut[5:] = _arrow_code("1111")
        cf_mut, ct_mut, cv_mut = motif.compute_motif_v3_candidates_sequence(
            codes_mut, m_idx, min_sim=0.75
        )
        np.testing.assert_allclose(cf_seq[:6], cf_mut[:6], atol=1e-6)
        np.testing.assert_array_equal(ct_seq[:6], ct_mut[:6])
        np.testing.assert_array_equal(cv_seq[:6], cv_mut[:6])

        # Klein-4 equivariance: prev1/prev2/prev3 alignment masks [7:19] are invariant
        # and cand_targets permute by MIRROR_TABLES[mode].
        for mode in constants.MIRROR_MODES:
            mir = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, ct_m, cv_m = motif.compute_motif_v3_candidates_sequence(
                mir, m_idx, min_sim=0.75
            )
            np.testing.assert_allclose(cf_m[..., 7:19], cf_seq[..., 7:19], atol=1e-6)
            expected_ct = np.where(
                cv_seq[..., np.newaxis], constants.MIRROR_TABLES[mode, ct_seq], 0
            )
            np.testing.assert_array_equal(ct_m, expected_ct)
            np.testing.assert_array_equal(cv_m, cv_seq)

        # include_prev_cont=True appends 2 causal continuation rows (j_{t-1}+1 aligned by t-1's m_star).
        cf_pc, ct_pc, cv_pc = motif.compute_motif_v3_candidates_sequence(
            codes, m_idx, min_sim=0.75, include_prev_cont=True
        )
        self.assertEqual(cf_pc.shape, (n, 5, constants.MOTIF_V3_CAND_DIM))
        self.assertEqual(ct_pc.shape, (n, 5, 4))
        self.assertEqual(cv_pc.shape, (n, 5))
        np.testing.assert_allclose(cf_pc[:, :3], cf_seq, atol=1e-6)
        # Step-by-step bit-exact parity across all t.
        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t, codes[:t], m_idx, min_sim=0.75, include_prev_cont=True
            )
            np.testing.assert_allclose(cf_pc[t], cf_s, atol=1e-6)
            np.testing.assert_array_equal(ct_pc[t], ct_s)
            np.testing.assert_array_equal(cv_pc[t], cv_s)
        # At t=5: slot 3 (r=0, j_prev=0, m_star=0 -> j_cont=1, has_next=1) & slot 4 (r=1, j_prev=3, m_star=1 -> j_cont=4, has_next=0).
        self.assertTrue(bool(cv_pc[5, 3]))
        self.assertEqual(int(ct_pc[5, 3, 0]), int(codes[1]))
        self.assertAlmostEqual(float(cf_pc[5, 3, 38]), 1.0, places=6)
        self.assertTrue(bool(cv_pc[5, 4]))
        self.assertEqual(int(ct_pc[5, 4, 0]), int(constants.MIRROR_TABLES[1, codes[4]]))
        self.assertAlmostEqual(float(cf_pc[5, 4, 38]), 0.0, places=6)
        np.testing.assert_allclose(cf_pc[5, 4, 39:55], 0.0, atol=1e-6)
        # Future mutation causality <= 1e-6 and Klein-4 equivariance for prev_cont.
        cf_pc_mut, ct_pc_mut, cv_pc_mut = motif.compute_motif_v3_candidates_sequence(
            codes_mut, m_idx, min_sim=0.75, include_prev_cont=True
        )
        np.testing.assert_allclose(cf_pc[:6], cf_pc_mut[:6], atol=1e-6)
        np.testing.assert_array_equal(ct_pc[:6], ct_pc_mut[:6])
        np.testing.assert_array_equal(cv_pc[:6], cv_pc_mut[:6])
        for mode in constants.MIRROR_MODES:
            mir = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, ct_m, cv_m = motif.compute_motif_v3_candidates_sequence(
                mir, m_idx, min_sim=0.75, include_prev_cont=True
            )
            np.testing.assert_allclose(cf_m[..., 7:19], cf_pc[..., 7:19], atol=1e-6)
            expected_ct = np.where(
                cv_pc[..., np.newaxis], constants.MIRROR_TABLES[mode, ct_pc], 0
            )
            np.testing.assert_array_equal(ct_m, expected_ct)
            np.testing.assert_array_equal(cv_m, cv_pc)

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


if __name__ == "__main__":
    unittest.main()
