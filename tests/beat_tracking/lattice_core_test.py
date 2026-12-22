from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.beat_tracking import beat_grid, lattice_core

_EXPECTED_CORE_ALL = frozenset(
    {
        "build_regularized_beat_grid",
        "fold_ibi_to_bpm_range",
        "octave_folded_ibi_dist",
        "onset_comb_profile",
        "onset_comb_score",
        "optimal_attack_shift_sec",
        "quarter_comb_stats",
        "segment_beats_by_tempo",
    }
)


class LatticeCoreTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in lattice_core.__all__))
        self.assertEqual(frozenset(lattice_core.__all__), _EXPECTED_CORE_ALL)
        for sym in lattice_core.__all__:
            self.assertTrue(hasattr(lattice_core, sym), sym)

    def test_ibi_folding_and_comb_scoring(self) -> None:
        self.assertAlmostEqual(
            lattice_core.fold_ibi_to_bpm_range(2.0, min_bpm=75.0, max_bpm=250.0),
            0.5,
            places=4,
        )
        self.assertLess(lattice_core.octave_folded_ibi_dist(0.5, 1.0), 1e-6)
        self.assertEqual(lattice_core.octave_folded_ibi_dist(0.0, 0.5), 1.0)

        env_times = np.linspace(0.0, 4.0, 400, dtype=np.float64)
        env = np.zeros_like(env_times)
        env[::50] = 1.0
        acc_s, ibi = lattice_core.onset_comb_profile(env, env_times, 0.01, 120.0)
        self.assertAlmostEqual(ibi, 0.5, places=6)
        self.assertEqual(acc_s.ndim, 1)
        self.assertGreater(acc_s.size, 8)

        score, anchor, q_ok, min_q = lattice_core.onset_comb_score(
            env, env_times, 0.01, 120.0, 4.0
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertGreaterEqual(anchor, 0.0)
        self.assertGreaterEqual(q_ok, 0)
        self.assertGreaterEqual(min_q, 0.0)

        score_fast, _, q_ok_fast, min_q_fast = lattice_core.onset_comb_score(
            env, env_times, 0.01, 120.0, 4.0, check_quarters=False
        )
        self.assertAlmostEqual(score_fast, score, places=9)
        self.assertEqual(q_ok_fast, 0)
        self.assertEqual(min_q_fast, 0.0)

    def test_optimal_attack_shift_resists_outlier_spikes_and_handles_breakdowns(
        self,
    ) -> None:
        env_times = np.arange(0.0, 20.0, 0.001, dtype=np.float64)
        bt = np.arange(1.0, 19.0, 0.5, dtype=np.float64)
        shifts = np.arange(-0.020, 0.0205, 0.001, dtype=np.float64)

        # 75% of beats align cleanly at 0ms; 25% have extreme spikes at -7ms.
        env = np.zeros_like(env_times)
        n_majority = (3 * bt.size) // 4
        for t in bt[:n_majority]:
            env += 1.0 * np.exp(-0.5 * ((env_times - t) / 0.002) ** 2)
        for t in bt[n_majority:]:
            env += 6.0 * np.exp(-0.5 * ((env_times - (t - 0.007)) / 0.002) ** 2)
        shift = lattice_core.optimal_attack_shift_sec(bt, env, env_times, shifts, 0.020)
        self.assertLessEqual(abs(shift), 0.001)

        # >60% silent breakdown beats (median=0 everywhere), remaining peaking at -10ms.
        env_bd = np.zeros_like(env_times)
        n_silent = (2 * bt.size) // 3
        for t in bt[n_silent:]:
            env_bd += 1.0 * np.exp(-0.5 * ((env_times - (t - 0.010)) / 0.002) ** 2)
        shift_bd = lattice_core.optimal_attack_shift_sec(
            bt, env_bd, env_times, shifts, 0.020
        )
        self.assertAlmostEqual(shift_bd, -0.010, delta=0.001)

    def test_segment_beats_by_tempo_splits_multitempo_and_tolerates_outlier_ibi(
        self,
    ) -> None:
        const_bt = 0.1 + np.arange(40, dtype=np.float64) * 0.5
        self.assertEqual(lattice_core.segment_beats_by_tempo(const_bt), [(0, 40)])

        sec1 = 0.1 + np.arange(40, dtype=np.float64) * (60.0 / 140.0)
        sec2 = float(sec1[-1]) + 0.75 + np.arange(32, dtype=np.float64) * 0.75
        sec2[10] += 0.020  # single interior glitch tolerated by median smoothing
        combined = np.concatenate([sec1, sec2])
        segs = lattice_core.segment_beats_by_tempo(
            combined, octave_folded=False, min_section_beats=16
        )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0][0], 0)
        self.assertEqual(segs[-1][1], combined.size)
        self.assertLessEqual(abs(segs[0][1] - sec1.size), 2)

        # Short beat list returns a single slice covering the entire array.
        short_bt = np.arange(0.0, 2.0, 0.5, dtype=np.float64)
        self.assertEqual(
            lattice_core.segment_beats_by_tempo(short_bt, min_section_beats=16),
            [(0, short_bt.size)],
        )

    def test_quarter_comb_stats_skips_silent_breakdown_quarter(self) -> None:
        dur = 40.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi = 0.4
        dist = np.abs(((env_times - 0.1 + 0.5 * ibi) % ibi) - 0.5 * ibi)
        env = 0.05 + 4.0 * np.exp(-((dist / 0.006) ** 2))
        env[(env_times >= 10.0) & (env_times < 20.0)] = 0.0

        acc_s, _ = lattice_core.onset_comb_profile(env, env_times, dt, 150.0)
        n_bins = acc_s.size
        best_bin = int(np.argmax(acc_s))
        anchor = (best_bin + 0.5) / n_bins * ibi

        n_all, q_ok_all, min_all = lattice_core.quarter_comb_stats(
            env, env_times, ibi, n_bins, best_bin, anchor, dur, skip_silent=False
        )
        n_act, q_ok_skip, min_skip = lattice_core.quarter_comb_stats(
            env, env_times, ibi, n_bins, best_bin, anchor, dur, skip_silent=True
        )
        self.assertEqual(n_all, 4)
        self.assertEqual(q_ok_all, 3)
        self.assertEqual(min_all, 0.0)
        self.assertEqual(n_act, 3)
        self.assertEqual(q_ok_skip, 3)
        self.assertGreater(min_skip, 2.0)

    def test_build_regularized_beat_grid_preserves_downbeat_phase_and_tail(
        self,
    ) -> None:
        ibi = 0.5
        anchor = 0.2
        bt = anchor + np.arange(20, dtype=np.float64) * ibi
        # Non-zero bar phase (index 2).
        raw = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[2::4],
            bpm=118.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg = lattice_core.build_regularized_beat_grid(
            raw, ibi, anchor, audio_duration_sec=15.0
        )
        self.assertAlmostEqual(float(reg.bpm), 120.0, places=6)
        np.testing.assert_allclose(np.diff(reg.beat_times), ibi, atol=1e-9)
        self.assertGreater(float(reg.beat_times[-1]), 14.5)
        self.assertTrue(np.isclose(reg.downbeat_times, bt[2], atol=1e-9).any())
        self.assertFalse(np.isclose(reg.downbeat_times, bt[0], atol=1e-9).any())

    def test_comb_profile_exact_dt_multiples_and_quarter_min_ratio_guard(
        self,
    ) -> None:
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        # Exact dt=0.005 multiple (120.0 BPM, phase=0) must not lose peak ratio to
        # IEEE-754 modulo binning aliasing relative to 119.995 BPM.
        ibi_120 = 0.5
        dist_120 = np.abs(((env_times + 0.5 * ibi_120) % ibi_120) - 0.5 * ibi_120)
        env_120 = 0.30 + 2.00 * np.exp(-((dist_120 / 0.006) ** 2))
        r_exact, _, _, _ = lattice_core.onset_comb_score(
            env_120, env_times, dt, 120.0, dur, check_quarters=False
        )
        r_off, _, _, _ = lattice_core.onset_comb_score(
            env_120, env_times, dt, 119.995, dur, check_quarters=False
        )
        # Pre-fix IEEE-754 modulo aliasing crushed r_exact to ~0.85 * r_off.
        self.assertGreaterEqual(r_exact, 0.99 * r_off)

        # Flat non-silent breakdown quarters (q_ratio=1.0) near anchor=0 must not
        # count as aligned when min_q_ratio=1.50.
        ibi_128 = 60.0 / 128.0
        dist_128 = np.abs(
            ((env_times - 0.002 + 0.5 * ibi_128) % ibi_128) - 0.5 * ibi_128
        )
        env_flat = 0.50 + 4.00 * np.exp(-((dist_128 / 0.010) ** 2))
        env_flat[(env_times >= 30.0) & (env_times < 90.0)] = 0.50
        acc, _ = lattice_core.onset_comb_profile(env_flat, env_times, dt, 128.0)
        best_bin = int(np.argmax(acc))
        anchor = (best_bin + 0.5) / acc.size * ibi_128
        n_active, q_ok, _ = lattice_core.quarter_comb_stats(
            env_flat,
            env_times,
            ibi_128,
            acc.size,
            best_bin,
            anchor,
            dur,
            skip_silent=True,
            min_q_ratio=1.50,
        )
        self.assertEqual(n_active, 4)
        self.assertEqual(q_ok, 2)

    def test_edge_cases_for_dist_shift_quarters_and_grid_builder(self) -> None:
        # ibi_b <= 1e-6 returns 1.0.
        self.assertEqual(lattice_core.octave_folded_ibi_dist(0.5, 0.0), 1.0)

        # Empty shifts or zero envelope in optimal_attack_shift_sec.
        env_times = np.linspace(0.0, 4.0, 400, dtype=np.float64)
        bt = np.array([1.0, 1.5, 2.0], dtype=np.float64)
        self.assertEqual(
            lattice_core.optimal_attack_shift_sec(
                bt, np.zeros_like(env_times), env_times, np.zeros(0), 0.02
            ),
            0.0,
        )
        shifts = np.array([-0.01, 0.0, 0.01], dtype=np.float64)
        self.assertEqual(
            lattice_core.optimal_attack_shift_sec(
                bt, np.zeros_like(env_times), env_times, shifts, 0.02
            ),
            -0.01,
        )

        # quarter_comb_stats skips an empty quarter when env_times has a gap.
        gapped_t = np.concatenate([env_times[:100], env_times[220:]])
        gapped_env = np.ones_like(gapped_t)
        n_act, _, _ = lattice_core.quarter_comb_stats(
            gapped_env, gapped_t, 0.5, 16, 0, 0.01, 4.0
        )
        self.assertEqual(n_act, 3)

        # build_regularized_beat_grid: k_end - k_start < 1 returns input unchanged.
        raw = beat_grid.BeatGrid(
            beat_times=np.array([0.1, 0.6], dtype=np.float64),
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertIs(lattice_core.build_regularized_beat_grid(raw, 5.0, 0.1), raw)

        # Downbeats all outside tolerance -> falls back to reg_beats[::4].
        bt_long = np.arange(0.1, 5.1, 0.5, dtype=np.float64)
        raw_bad_db = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.array([0.35, 2.35], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_bad_db = lattice_core.build_regularized_beat_grid(raw_bad_db, 0.5, 0.1)
        np.testing.assert_allclose(
            reg_bad_db.downbeat_times, reg_bad_db.beat_times[::4]
        )

        # Empty downbeat_times preserved as empty.
        raw_no_db = beat_grid.BeatGrid(
            beat_times=bt_long,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg_no_db = lattice_core.build_regularized_beat_grid(raw_no_db, 0.5, 0.1)
        self.assertEqual(reg_no_db.downbeat_times.size, 0)


if __name__ == "__main__":
    unittest.main()
