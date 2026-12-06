from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.selection import (
    config,
    constants,
    hold_state,
    models,
    motif,
)
from tests.selection._selection_test_helpers import (
    _SMALL_MERT_DIM,
    _arrow_code,
)


class TierCMotifV3ConfigTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
