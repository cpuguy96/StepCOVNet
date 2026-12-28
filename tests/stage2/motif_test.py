from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import constants, hold_state, motif


def _make_repeating_mert(
    n_frames: int = 800,
    dim: int = 16,
    *,
    period_frames: int = 200,
    n_layers: int = 0,
    seed: int = 7,
) -> np.ndarray:
    """Build a synthetic 100 Hz MERT array that repeats cleanly every ``period_frames``."""
    rng = np.random.default_rng(seed)
    if n_layers > 0:
        base = rng.standard_normal((period_frames, n_layers, dim)).astype(np.float32)
        reps = (n_frames + period_frames - 1) // period_frames
        return np.tile(base, (reps, 1, 1))[:n_frames]
    base = rng.standard_normal((period_frames, dim)).astype(np.float32)
    reps = (n_frames + period_frames - 1) // period_frames
    return np.tile(base, (reps, 1))[:n_frames]


class MotifAndAccentTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        from stepcovnet.stage2 import motif_audio, motif_index, motif_v3

        for mod in (motif, motif_audio, motif_index, motif_v3):
            self.assertTrue(all(not sym.startswith("_") for sym in mod.__all__))
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), sym)

    def test_mert_accent_shapes_bounds_and_corruption(self) -> None:
        audio_2d = _make_repeating_mert(n_frames=600, dim=16, period_frames=200)
        # Boost energy around frame 300 to create distinct norm/attack contrast.
        audio_2d[295:320] *= 3.0
        times = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)

        acc = motif.compute_mert_accent_features(audio_2d, times, radius=5)
        self.assertEqual(acc.shape, (6, constants.MERT_ACCENT_DIM))
        self.assertEqual(acc.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(acc)))
        self.assertLessEqual(float(np.max(np.abs(acc))), 1.0 + 1e-6)
        self.assertGreater(float(np.std(acc)), 0.0)

        # 3D multi-layer MERT array is also supported.
        audio_3d = _make_repeating_mert(
            n_frames=600, dim=8, period_frames=200, n_layers=4
        )
        acc_3d = motif.compute_mert_accent_features(audio_3d, times, radius=5)
        self.assertEqual(acc_3d.shape, (6, constants.MERT_ACCENT_DIM))

        # Grounding corruption modes: zeros -> exact zeros; shuffle -> permutation.
        acc_z = motif.compute_mert_accent_features(
            audio_2d, times, radius=5, audio_corruption="zeros"
        )
        np.testing.assert_array_equal(acc_z, np.zeros_like(acc))

        acc_s = motif.compute_mert_accent_features(
            audio_2d, times, radius=5, audio_corruption="shuffle", corruption_seed=11
        )
        self.assertEqual(acc_s.shape, acc.shape)
        self.assertFalse(np.allclose(acc_s, acc))
        np.testing.assert_allclose(np.sort(acc_s[:, 0]), np.sort(acc[:, 0]), atol=1e-6)

        # Edge cases: None audio, empty times, constant audio, invalid mode.
        np.testing.assert_array_equal(
            motif.compute_mert_accent_features(None, times),
            np.zeros((6, constants.MERT_ACCENT_DIM), dtype=np.float32),
        )
        self.assertEqual(
            motif.compute_mert_accent_features(audio_2d, np.zeros(0)).shape,
            (0, constants.MERT_ACCENT_DIM),
        )
        const_audio = np.ones((200, 8), dtype=np.float32)
        np.testing.assert_array_equal(
            motif.compute_mert_accent_features(const_audio, np.array([0.5, 1.0])),
            np.zeros((2, constants.MERT_ACCENT_DIM), dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            motif.compute_mert_accent_features(
                audio_2d, times, audio_corruption="bogus"
            )

    def test_causal_motif_index_finds_exact_repeating_phrase_and_respects_causality(
        self,
    ) -> None:
        # 120 BPM => 0.5s per beat; 4 beats = 2.0s = 200 frames.
        # Start at beat 2.0 (1.0s) so +-2 beat phrase windows stay in bounds.
        audio = _make_repeating_mert(n_frames=900, dim=16, period_frames=200)
        beats = np.arange(2.0, 14.0, 1.0, dtype=np.float64)
        times = beats * 0.5
        bp = np.mod(beats, 1.0).astype(np.float32)
        dp = np.ones_like(beats, dtype=np.float32)
        dn = np.ones_like(beats, dtype=np.float32)
        dp[0] = 0.0
        dn[-1] = 0.0

        idx = motif.compute_causal_motif_index(
            audio,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            min_lag_beats=4.0,
            min_sim=0.75,
        )
        # First 4 beats cannot have a causal match with lag >= 4 beats.
        self.assertTrue(np.all(idx.match_idx[:4] == -1))
        # Interior repeated steps (indices 5..10) must match 4 or 8 beats earlier
        # with near-1.0 similarity and strictly causal pointers.
        for t in range(5, 11):
            j = int(idx.match_idx[t])
            self.assertGreaterEqual(j, 0)
            self.assertLess(j, t)
            self.assertEqual((t - j) % 4, 0)
            self.assertGreater(float(idx.match_sim[t]), 0.99)
            self.assertAlmostEqual(float(idx.match_beat_lag[t]), float(t - j), places=4)

        # Multi-layer 3D MERT works identically.
        audio_3d = _make_repeating_mert(
            n_frames=800, dim=8, period_frames=200, n_layers=4
        )
        idx_3d = motif.compute_causal_motif_index(
            audio_3d, times, beats, bp, dp, dn, bpm=120.0
        )
        self.assertGreater(int(np.sum(idx_3d.match_idx >= 0)), 0)

        # Zeros corruption clears all matches.
        idx_z = motif.compute_causal_motif_index(
            audio,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            audio_corruption="zeros",
        )
        self.assertTrue(np.all(idx_z.match_idx == -1))
        self.assertTrue(np.all(idx_z.match_sim == 0.0))

        # Shuffle corruption runs cleanly and breaks exact periodic alignment.
        idx_s = motif.compute_causal_motif_index(
            audio,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            audio_corruption="shuffle",
            corruption_seed=99,
        )
        self.assertFalse(np.array_equal(idx_s.match_idx, idx.match_idx))

        with self.assertRaises(ValueError):
            motif.compute_causal_motif_index(
                audio, times, beats, bp, dp, dn, bpm=120.0, audio_corruption="bad"
            )

    def test_motif_features_parity_flags_and_mirror_equivariance(self) -> None:
        # Arrow codes: L=64 (1000), D=16 (0100), U=4 (0010), R=1 (0001),
        # L+R jump=65 (1001), hold_start L=128 (2000).
        codes = np.array([64, 16, 4, 1, 64, 16, 1, 4, 65, 128], dtype=np.int64)
        # Hand-craft causal motif index testing exact, LR, DU, rot180 prev-step matches.
        match_idx = np.array([-1, -1, -1, -1, 0, 1, 0, 1, 3, 2], dtype=np.int64)
        match_sim = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.90, 0.95, 0.85, 0.92, 0.88, 0.80],
            dtype=np.float32,
        )
        match_lag = np.array(
            [0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 6.0, 6.0, 5.0, 7.0],
            dtype=np.float32,
        )
        m_idx = motif.CausalMotifIndex(
            match_idx=match_idx, match_sim=match_sim, match_beat_lag=match_lag
        )

        seq = motif.compute_motif_features_sequence(codes, m_idx, min_sim=0.75)
        self.assertEqual(seq.shape, (len(codes), constants.MOTIF_FEATURE_DIM))

        # Bit-exact parity with incremental step-by-step free-run builder.
        for t in range(len(codes)):
            step_vec = motif.motif_features_for_step(
                t, codes[:t].tolist(), m_idx, min_sim=0.75
            )
            np.testing.assert_allclose(step_vec, seq[t], atol=0.0)

        # Step 5 matches j=1 (D=16); prev step 4 (L=64) == prev j=0 (L=64) -> exact + same_kind!
        self.assertEqual(seq[5, 0], 1.0)
        np.testing.assert_array_equal(
            seq[5, 3:19], constants.BAG_OF_ARROWS_TABLE[16, :16]
        )
        np.testing.assert_array_equal(
            seq[5, 19:35],
            constants.BAG_OF_ARROWS_TABLE[constants.MIRROR_TABLES[1, 16], :16],
        )
        self.assertEqual(seq[5, 35], 1.0)  # prev_exact
        self.assertEqual(seq[5, 39], 1.0)  # prev_same_kind

        # Step 7 matches j=1; prev step 6 (R=1) == LR(prev j=0 L=64) -> prev_lr=1!
        self.assertEqual(seq[7, 35], 0.0)
        self.assertEqual(seq[7, 36], 1.0)  # prev_lr
        self.assertEqual(seq[7, 39], 1.0)  # prev_same_kind

        # 4-way mirror equivariance: mirroring codes preserves all metadata &
        # symmetry-alignment flags and mirrors retrieved arrow bags identically!
        for mode in constants.MIRROR_MODES:
            mir_codes = hold_state.mirror_arrow_codes(codes, mode)
            seq_m = motif.compute_motif_features_sequence(
                mir_codes, m_idx, min_sim=0.75
            )
            # Metadata [0:3] and previous-step symmetry flags [35:40] are strictly invariant!
            np.testing.assert_allclose(seq_m[:, :3], seq[:, :3], atol=1e-6)
            np.testing.assert_allclose(seq_m[:, 35:40], seq[:, 35:40], atol=1e-6)
            # Retrieved arrow bag [3:19] equals bag(mirror(code_j, mode)) and
            # L<->R bag [19:35] equals bag(mirror(LR(code_j), mode)) (Abelian group!).
            for t in range(len(codes)):
                j = int(match_idx[t])
                if j >= 0:
                    exp_code = int(constants.MIRROR_TABLES[mode, codes[j]])
                    exp_lr = int(constants.MIRROR_TABLES[1, exp_code])
                    np.testing.assert_array_equal(
                        seq_m[t, 3:19], constants.BAG_OF_ARROWS_TABLE[exp_code, :16]
                    )
                    np.testing.assert_array_equal(
                        seq_m[t, 19:35], constants.BAG_OF_ARROWS_TABLE[exp_lr, :16]
                    )

        # Empty chart returns (0, 40) for v1 and (0, 84) for v2.
        empty_idx = motif.CausalMotifIndex(
            match_idx=np.zeros(0, dtype=np.int64),
            match_sim=np.zeros(0, dtype=np.float32),
            match_beat_lag=np.zeros(0, dtype=np.float32),
        )
        self.assertEqual(
            motif.compute_motif_features_sequence(
                np.zeros(0, dtype=np.int64), empty_idx, version=1
            ).shape,
            (0, constants.MOTIF_FEATURE_DIM),
        )
        self.assertEqual(
            motif.compute_motif_features_sequence(
                np.zeros(0, dtype=np.int64), empty_idx, version=2
            ).shape,
            (0, constants.MOTIF_V2_FEATURE_DIM),
        )
        self.assertEqual(motif.motif_feature_dim(3), constants.MOTIF_V2_FEATURE_DIM)
        with self.assertRaises(ValueError):
            motif.motif_feature_dim(4)

    def test_motif_v2_top_k_fallback_and_causality(self) -> None:
        # Period = 100 frames = 2 beats at 120 BPM (0.5s/beat):
        # Steps at beats 4, 5 have NO lag>=4 match, so fallback lag>=2 should rescue them!
        audio = _make_repeating_mert(n_frames=1200, dim=16, period_frames=100)
        beats = np.arange(2.0, 18.0, 1.0, dtype=np.float64)
        times = beats * 0.5
        bp = np.mod(beats, 1.0).astype(np.float32)
        dp = np.ones_like(beats, dtype=np.float32)
        dn = np.ones_like(beats, dtype=np.float32)
        dp[0] = 0.0
        dn[-1] = 0.0

        idx_v1 = motif.compute_causal_motif_index(
            audio, times, beats, bp, dp, dn, bpm=120.0, min_lag_beats=4.0, min_sim=0.75
        )
        idx_v2_nofb = motif.compute_causal_motif_index(
            audio,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            min_lag_beats=4.0,
            min_sim=0.75,
            top_k=5,
            fallback_min_lag_beats=None,
        )
        # Rank-0 of top_k without fallback must be bit-exact to v1.
        np.testing.assert_array_equal(idx_v2_nofb.match_idx, idx_v1.match_idx)
        np.testing.assert_allclose(idx_v2_nofb.match_sim, idx_v1.match_sim, atol=0.0)
        assert idx_v2_nofb.cand_idx is not None
        assert idx_v2_nofb.cand_sim is not None
        self.assertEqual(idx_v2_nofb.cand_idx.shape, (len(beats), 5))
        # Later steps have multiple strictly causal candidates sorted descending by sim.
        for t in range(10, len(beats) - 1):
            cands = idx_v2_nofb.cand_idx[t]
            valid = cands[cands >= 0]
            self.assertGreaterEqual(len(valid), 3)
            self.assertTrue(np.all(valid < t))
            sims = idx_v2_nofb.cand_sim[t, : len(valid)]
            self.assertTrue(np.all(sims[:-1] >= sims[1:] - 1e-6))

        # With lag>=2 fallback, early steps at indices 3 (beat 5) recover lag=2 match,
        # while primary-matched steps remain completely unchanged.
        idx_v2_fb = motif.compute_causal_motif_index(
            audio,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            min_lag_beats=4.0,
            min_sim=0.75,
            top_k=5,
            fallback_min_lag_beats=2.0,
            fallback_min_sim=0.80,
        )
        self.assertEqual(int(idx_v2_nofb.match_idx[3]), -1)
        self.assertEqual(int(idx_v2_fb.match_idx[3]), 1)
        self.assertAlmostEqual(float(idx_v2_fb.match_beat_lag[3]), 2.0, places=4)
        # Steps that already had a lag>=4 match keep their primary match untouched.
        primary_mask = idx_v1.match_idx >= 0
        np.testing.assert_array_equal(
            idx_v2_fb.match_idx[primary_mask], idx_v1.match_idx[primary_mask]
        )

        # Invalid top_k raises ValueError.
        with self.assertRaises(ValueError):
            motif.compute_causal_motif_index(
                audio, times, beats, bp, dp, dn, bpm=120.0, top_k=0
            )

    def test_motif_v2_reranking_prev2_klein4_parity_and_equivariance(self) -> None:
        # Codes: L=64, D=16, U=4, R=1, L+R jump=65, D+U jump=20.
        # Construct a 12-step chart exercising:
        #  - Step 6: k=0 (j=2, sim=0.95) has no prev match, while k=1 (j=4, sim=0.92)
        #    has exact prev-1 + prev-2 match -> switches to j=4 (m*=0, score=3)!
        #  - Step 7: k=0 (j=2, sim=0.95) has no prev match, k=1 (j=5, sim=0.82) is TOO
        #    FAR below s0-0.05 (0.90) -> must NOT switch!
        #  - Step 8: k=0 (j=2, sim=0.93) has prev-1 DU match (U=4 vs D=16) -> m*=2 (DU)
        #    transforms arrow[j=2]=D(16) -> U(4)!
        #  - Step 9: symmetric L+R jump at t-1 (65) matches j=4 under BOTH m=0 and m=1,
        #    but t-2 is R(1) while j-2 is L(64) -> prev-2 disambiguates m*=1 (LR) &
        #    sets p2_k4_lock=1.0!
        #  - Step 10: prev-1 rot180 match (R=1 vs L=64 and D=16 vs U=4) -> m*=3 (rot180)!
        codes = np.array(
            [64, 16, 16, 4, 65, 1, 64, 65, 4, 1, 16, 64],
            dtype=np.int64,
        )
        # Wait: let's set explicit values for steps 0..11 so every case is crystal clear:
        # 0: L(64), 1: D(16), 2: L(64), 3: U(4), 4: R(1), 5: D(16),
        # 6: L(64) [prev1=5(D), prev2=4(R)] -> compare j=1 (prev1=0(L)) vs j=2 (prev1=1(D), prev2=0(L) -> LR!)
        # Let's build explicit clean code table:
        codes = np.array(
            [
                64,  # 0: L
                16,  # 1: D
                4,  # 2: U
                65,  # 3: L+R jump
                16,  # 4: D
                1,  # 5: R
                65,  # 6: L+R jump (prev=5(R), prev2=4(D))
                4,  # 7: U
                16,  # 8: D
                1,  # 9: R
                4,  # 10: U
                64,  # 11: L
            ],
            dtype=np.int64,
        )
        n = len(codes)
        cand_idx = np.full((n, 3), -1, dtype=np.int64)
        cand_sim = np.zeros((n, 3), dtype=np.float32)
        cand_lag = np.zeros((n, 3), dtype=np.float32)

        # t=5: k=0 -> j=1 (sim=0.95, prev1: t-1=D(16) vs j-1=L(64) no match);
        #      k=1 -> j=2 (sim=0.92 >= 0.90, prev1: t-1=D(16) == j-1=D(16) -> m*=0!)
        cand_idx[5, :2] = [1, 2]
        cand_sim[5, :2] = [0.95, 0.92]
        cand_lag[5, :2] = [4.0, 3.0]

        # t=6: k=0 -> j=1 (sim=0.95, prev1: R(1) vs L(64) -> LR m*=1, score=2);
        #      k=1 -> j=2 (sim=0.82 < 0.90 margin, ignored even if better!)
        cand_idx[6, :2] = [1, 2]
        cand_sim[6, :2] = [0.95, 0.82]
        cand_lag[6, :2] = [5.0, 4.0]

        # t=7: symmetric L+R jump at t-1=6 (65) == j-1=3 (65) under BOTH id(0) and LR(1),
        #      while t-2=5 is R(1) and j-2=2 is U(4)... let's compare with j=4 where
        #      j-1=3 (65) and j-2=2 (U=4), wait let's put codes[2]=L(64) -> LR(L)=R!
        codes[2] = 64  # j-2 = L(64), t-2 = R(1) => LR matches BOTH t-1(65) & t-2!
        cand_idx[7, 0] = 4  # j=4 (D=16), j-1=3 (65), j-2=2 (L=64)
        cand_sim[7, 0] = 0.94
        cand_lag[7, 0] = 4.0

        # t=8: prev1=7(U=4) vs j-1=1(D=16) -> DU mirror (m*=2), arrow[j=2]=L(64), DU(L)=L(64);
        #      let's pick j=2 where arrow[j=2] is changed by DU: set j=5 -> wait j-1=4(D=16)
        #      and codes[5]=R(1), or set codes[2]=D(16) wait keep codes[2]=64 and use j=5?
        #      At t=8: t-1=7(U=4), j=5 has j-1=4(D=16) -> DU(D)=U (m*=2)!
        #      Let's test DU transform on a D/U arrow using t=9:
        #      At t=9: t-1=8(D=16), j=8? no j=2 has j-1=1(D=16). Pick j=1 (j-1=0 L=64) -> no.
        #      Pick t=8: j=5 has j-1=4(D=16) == DU(t-1=7 U=4) -> m*=2!
        #      And t=10: t-1=9(R=1) == rot180(j-1=0 L=64) -> wait rot180(L)=R AND LR(L)=R,
        #      to get unique rot180 (m*=3) without LR, use an asymmetric L+D jump (80) vs R+U (5)!
        codes[0] = 80  # L+D jump (1100)
        codes[9] = 5  # R+U jump (0011) == rot180(80), NOT id/LR/DU!
        cand_idx[8, 0] = 5  # j-1=4(D=16) vs t-1=7(U=4) -> m*=2 (DU)
        cand_sim[8, 0] = 0.91
        cand_lag[8, 0] = 4.0
        cand_idx[10, 0] = 1  # j-1=0(L+D=80) vs t-1=9(R+U=5) -> unique m*=3 (rot180)!
        cand_sim[10, 0] = 0.93
        cand_lag[10, 0] = 9.0

        m_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0].copy(),
            match_sim=cand_sim[:, 0].copy(),
            match_beat_lag=cand_lag[:, 0].copy(),
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        seq = motif.compute_motif_features_sequence(
            codes, m_idx, min_sim=0.75, version=2
        )
        self.assertEqual(seq.shape, (n, constants.MOTIF_V2_FEATURE_DIM))

        # 1. Bit-exact parity between vectorized sequence and incremental free-run step.
        for t in range(n):
            step_vec = motif.motif_features_for_step(
                t, codes[:t].tolist(), m_idx, min_sim=0.75, version=2
            )
            np.testing.assert_allclose(step_vec, seq[t], atol=0.0)

        # 2. Step 5 switched from k=0 (j=1) to k=1 (j=2) via prev-1 exact (m*=0).
        self.assertEqual(seq[5, 44], 1.0)  # has_aligned
        self.assertEqual(seq[5, 45], 1.0)  # aligned_switched
        np.testing.assert_array_equal(
            seq[5, 48:64], constants.BAG_OF_ARROWS_TABLE[codes[2], :16]
        )
        np.testing.assert_array_equal(seq[5, 80:84], [1.0, 0.0, 0.0, 0.0])

        # 3. Step 6 did NOT switch to k=1 (below near-best margin), kept k=0 (j=1).
        self.assertEqual(seq[6, 45], 0.0)

        # 4. Step 7: prev-2 disambiguates symmetric L+R jump (65) -> m*=1 (LR) & p2_k4_lock=1!
        self.assertEqual(seq[7, 42], 1.0)  # p2_consistent_k4_lock
        np.testing.assert_array_equal(seq[7, 80:84], [0.0, 1.0, 0.0, 0.0])

        # 5. Step 8: DU mirror m*=2 detected.
        np.testing.assert_array_equal(seq[8, 80:84], [0.0, 0.0, 1.0, 0.0])

        # 6. Step 10: rot180 mirror m*=3 detected AND transforms arrow[j=1]=D(16) -> U(4)!
        np.testing.assert_array_equal(seq[10, 80:84], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(
            seq[10, 48:64],
            constants.BAG_OF_ARROWS_TABLE[constants.MIRROR_TABLES[3, codes[1]], :16],
        )

        # 7. Full 4-way Klein-4 equivariance across EVERY step, flag, and bag!
        for mode in constants.MIRROR_MODES:
            mir_codes = hold_state.mirror_arrow_codes(codes, mode)
            seq_m = motif.compute_motif_features_sequence(
                mir_codes, m_idx, min_sim=0.75, version=2
            )
            # All metadata & alignment/transform flags are strictly invariant under V_4!
            np.testing.assert_allclose(seq_m[:, :3], seq[:, :3], atol=1e-6)
            np.testing.assert_allclose(seq_m[:, 35:48], seq[:, 35:48], atol=1e-6)
            np.testing.assert_allclose(seq_m[:, 80:84], seq[:, 80:84], atol=1e-6)
            # And every bag-of-arrows block transforms equivariantly with `mode`!
            # Check via permuting the 4 panel 4-dim chunks according to MIRROR_PANEL_PERMS[mode].
            perm = constants.MIRROR_PANEL_PERMS[mode]
            for start in (3, 19, 48, 64):
                orig_blocks = seq[:, start : start + 16].reshape(n, 4, 4)
                mir_blocks = seq_m[:, start : start + 16].reshape(n, 4, 4)
                expected = orig_blocks[:, perm, :]
                np.testing.assert_allclose(mir_blocks, expected, atol=1e-6)

        # 8. Graceful v2 execution even when given a v1 index (cand_idx=None).
        v1_only_idx = motif.CausalMotifIndex(
            match_idx=m_idx.match_idx,
            match_sim=m_idx.match_sim,
            match_beat_lag=m_idx.match_beat_lag,
        )
        seq_fallback = motif.compute_motif_features_sequence(
            codes, v1_only_idx, min_sim=0.75, version=2
        )
        self.assertEqual(seq_fallback.shape, (n, constants.MOTIF_V2_FEATURE_DIM))
        for t in range(n):
            np.testing.assert_allclose(
                motif.motif_features_for_step(
                    t, codes[:t].tolist(), v1_only_idx, min_sim=0.75, version=2
                ),
                seq_fallback[t],
                atol=0.0,
            )

    def test_motif_v2_prev1_prev2_all_mirror_orientations(self) -> None:
        # Cover prev-1 DU/rot180/no-match and v1 fallback DU/rot180/exact/LR/none.
        # L+D=80, R+U=5 (rot180 pair), D=16, U=4 (DU pair), L=64, R=1 (LR pair).
        codes = np.array([16, 80, 64, 16, 4, 5, 1, 64, 16], dtype=np.int64)
        n = len(codes)
        # v1-only index (cand_idx=None) testing exact, LR, DU, rot180 prev-1 AND prev-2 alignments.
        m_idx = np.full(n, -1, dtype=np.int64)
        m_sim = np.zeros(n, dtype=np.float32)
        m_lag = np.zeros(n, dtype=np.float32)
        # t=4 (prev1=3:D=16, prev2=2:L=64), j=1 (prev1=0:D=16) -> exact prev1 only (j<2)
        m_idx[4], m_sim[4], m_lag[4] = 1, 0.9, 3.0
        # t=5 (prev1=4:U=4, prev2=3:D=16), j=3 (prev1=2:L=64) -> no prev1 match
        m_idx[5], m_sim[5], m_lag[5] = 3, 0.9, 2.0
        # t=6 (prev1=5:R+U=5, prev2=4:U=4), j=2 (prev1=1:L+D=80, prev2=0:D=16) -> rot180 prev1+prev2!
        m_idx[6], m_sim[6], m_lag[6] = 2, 0.9, 4.0
        # t=7 (prev1=6:R=1, prev2=5:R+U=5), j=3 (prev1=2:L=64, prev2=1:L+D=80) -> LR prev1, no prev2!
        m_idx[7], m_sim[7], m_lag[7] = 3, 0.9, 4.0
        # t=8 (prev1=7:L=64, prev2=6:R=1), j=5 (prev1=4:U=4) -> no match
        m_idx[8], m_sim[8], m_lag[8] = 5, 0.9, 3.0
        idx_v1 = motif.CausalMotifIndex(
            match_idx=m_idx, match_sim=m_sim, match_beat_lag=m_lag
        )
        # t=5 with j=1 (prev1=0:D=16 vs 4:U=4 -> DU), j=2 (prev1=1:L+D=80 -> none).
        vec_du = motif.motif_features_for_step(
            5,
            codes[:5].tolist(),
            motif.CausalMotifIndex(
                match_idx=np.array([-1, -1, -1, -1, -1, 1, 2, 3, 5], dtype=np.int64),
                match_sim=m_sim,
                match_beat_lag=m_lag,
            ),
            min_sim=0.75,
            version=2,
        )
        self.assertEqual(vec_du[82], 1.0)
        # Test exact, LR, DU, rot180 via prev-2 mismatch in v1 fallback.
        for t_i, j_i, prev1_t, prev2_t, prev1_j, prev2_j, exp_col in (
            (3, 2, 64, 16, 64, 1, 80),  # p1 exact (L), p2 mismatch (D vs R)
            (3, 2, 1, 16, 64, 64, 81),  # p1 LR (R vs L), p2 mismatch (D vs L)
            (3, 2, 4, 64, 16, 16, 82),  # p1 DU (U vs D), p2 mismatch (L vs D)
            (3, 2, 5, 64, 80, 16, 83),  # p1 rot180 (R+U vs L+D), p2 mismatch (L vs D)
            (3, 2, 4, 16, 16, 4, 82),  # p1+p2 DU match
            (3, 2, 5, 4, 80, 16, 83),  # p1+p2 rot180 match
        ):
            c = np.array([prev2_j, prev1_j, prev2_t, prev1_t, 16], dtype=np.int64)
            v = motif.motif_features_for_step(
                4,
                c[:4].tolist(),
                motif.CausalMotifIndex(
                    match_idx=np.array([-1, -1, -1, -1, 2], dtype=np.int64),
                    match_sim=np.array([0, 0, 0, 0, 0.9], dtype=np.float32),
                    match_beat_lag=np.array([0, 0, 0, 0, 2.0], dtype=np.float32),
                ),
                min_sim=0.75,
                version=2,
            )
            self.assertEqual(v[exp_col], 1.0)
            _ = (t_i, j_i)
        # Also cover step 0..n on idx_v1 with no prev_valid (all match_idx == 0).
        idx_j0 = motif.CausalMotifIndex(
            match_idx=np.array([-1, 0, 0], dtype=np.int64),
            match_sim=np.array([0.0, 0.9, 0.9], dtype=np.float32),
            match_beat_lag=np.array([0.0, 1.0, 2.0], dtype=np.float32),
        )
        seq_j0 = motif.compute_motif_features_sequence(
            np.array([64, 16, 4], dtype=np.int64), idx_j0, version=1
        )
        self.assertEqual(seq_j0.shape, (3, constants.MOTIF_FEATURE_DIM))
        _ = idx_v1
        # Direct v2 candidate list where k=0 has p1_2/p1_3 (score=1) and t=0 has no t-1.
        seq_no_t1 = motif.compute_motif_features_sequence(
            np.array([64, 16], dtype=np.int64),
            motif.CausalMotifIndex(
                match_idx=np.array([-1, 0], dtype=np.int64),
                match_sim=np.array([0.0, 0.9], dtype=np.float32),
                match_beat_lag=np.array([0.0, 1.0], dtype=np.float32),
            ),
            version=2,
        )
        self.assertEqual(seq_no_t1.shape, (2, constants.MOTIF_V2_FEATURE_DIM))
        # Candidate scoring with prev1=DU (score 1, m=2) and prev1=rot180 (score 1, m=3).
        c_arr = np.array([4, 80, 16, 5, 64], dtype=np.int64)
        ci = np.full((5, 2), -1, dtype=np.int64)
        cs = np.zeros((5, 2), dtype=np.float32)
        cl = np.zeros((5, 2), dtype=np.float32)
        ci[3, 0], cs[3, 0], cl[3, 0] = 1, 0.9, 2.0  # t-1=2(16) vs j-1=0(4) -> DU
        ci[4, 0], cs[4, 0], cl[4, 0] = 2, 0.9, 2.0  # t-1=3(5) vs j-1=1(80) -> rot180
        seq_cand = motif.compute_motif_features_sequence(
            c_arr,
            motif.CausalMotifIndex(
                match_idx=ci[:, 0],
                match_sim=cs[:, 0],
                match_beat_lag=cl[:, 0],
                cand_idx=ci,
                cand_sim=cs,
                cand_beat_lag=cl,
            ),
            version=2,
        )
        self.assertEqual(seq_cand[3, 82], 1.0)
        self.assertEqual(seq_cand[4, 83], 1.0)

        # Exact prev-1 + prev-2 match in v1 fallback (hits motif.py:307).
        v_ex = motif.motif_features_for_step(
            4,
            [64, 16, 64, 16],
            motif.CausalMotifIndex(
                match_idx=np.array([-1, -1, -1, -1, 2], dtype=np.int64),
                match_sim=np.array([0, 0, 0, 0, 0.9], dtype=np.float32),
                match_beat_lag=np.array([0, 0, 0, 0, 2.0], dtype=np.float32),
            ),
            min_sim=0.75,
            version=2,
        )
        self.assertEqual(v_ex[80], 1.0)
        # Candidate scoring with prev-1 DU (m=2) & rot180 (m=3) and prev-2 mismatch
        # hits motif.py:125->128, 133, 135.
        for prev1_t, prev2_t, prev1_j, prev2_j, exp_col in (
            (4, 16, 16, 1, 82),  # DU prev1 only, p2 D vs R mismatch
            (5, 16, 80, 1, 83),  # rot180 prev1 only, p2 D vs R mismatch
            (5, 64, 80, 1, 83),  # rot180 exact 2-step match (p1=L+D->U+R, p2=R->L)
        ):
            c_idx = np.full((5, 2), -1, dtype=np.int64)
            c_idx[4, 0] = 2
            c_sim = np.zeros((5, 2), dtype=np.float32)
            c_sim[4, 0] = 0.9
            c_lag = np.zeros((5, 2), dtype=np.float32)
            c_lag[4, 0] = 2.0
            v_cand = motif.motif_features_for_step(
                4,
                [prev2_j, prev1_j, prev2_t, prev1_t],
                motif.CausalMotifIndex(
                    match_idx=c_idx[:, 0],
                    match_sim=c_sim[:, 0],
                    match_beat_lag=c_lag[:, 0],
                    cand_idx=c_idx,
                    cand_sim=c_sim,
                    cand_beat_lag=c_lag,
                ),
                min_sim=0.75,
                version=2,
            )
            self.assertEqual(v_cand[exp_col], 1.0)
        # Exercise motif._score_candidate_step DU (133), rot180 (135), and
        # no-2-step-match fallthrough (125->128) via public motif_prior API.
        from stepcovnet.stage2.evaluation import motif_prior

        for prev1_t, prev2_t, prev1_j, prev2_j, exp_lock in (
            (4, 16, 16, 1, 1),  # DU prev1 only, p2 D vs R mismatch
            (5, 16, 80, 1, 1),  # rot180 prev1 only, p2 D vs R mismatch
        ):
            c_idx = np.full((5, 2), -1, dtype=np.int64)
            c_idx[4, 0] = 2
            c_sim = np.zeros((5, 2), dtype=np.float32)
            c_sim[4, 0] = 0.9
            c_lag = np.zeros((5, 2), dtype=np.float32)
            c_lag[4, 0] = 2.0
            _, _, lock = motif_prior.compute_motif_step_bonus(
                4,
                [prev2_j, prev1_j, prev2_t, prev1_t],
                np.zeros(256, dtype=np.float32),
                np.ones(256, dtype=bool),
                motif.CausalMotifIndex(
                    match_idx=c_idx[:, 0],
                    match_sim=c_sim[:, 0],
                    match_beat_lag=c_lag[:, 0],
                    cand_idx=c_idx,
                    cand_sim=c_sim,
                    cand_beat_lag=c_lag,
                ),
                alpha=1.0,
                min_sim=0.5,
            )
            self.assertEqual(lock, exp_lock)


if __name__ == "__main__":
    unittest.main()
