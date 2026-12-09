from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import (
    beat_grid,
    lattice,
    lattice_core,
    lattice_halftime,
    onset_envelope,
)


class LatticeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        for mod in (lattice, lattice_core, lattice_halftime):
            self.assertTrue(all(not s.startswith("_") for s in mod.__all__))
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), sym)

    def test_ibi_folding_comb_and_snap(self) -> None:
        self.assertAlmostEqual(
            lattice.fold_ibi_to_bpm_range(2.0, min_bpm=75.0, max_bpm=250.0),
            0.5,
            places=4,
        )
        self.assertLess(lattice.octave_folded_ibi_dist(0.5, 1.0), 1e-6)

        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        segs = lattice.segment_beats_by_tempo(bt)
        self.assertGreaterEqual(len(segs), 1)

        env_times = np.linspace(0.0, 4.0, 400, dtype=np.float64)
        env = np.zeros_like(env_times)
        env[::50] = 1.0
        shift = lattice.optimal_attack_shift_sec(
            bt, env, env_times, np.linspace(-0.02, 0.02, 5), 0.02
        )
        self.assertTrue(np.isfinite(shift))

        score, _, _, _ = lattice.onset_comb_score(env, env_times, 0.01, 120.0, 4.0)
        self.assertGreaterEqual(score, 0.0)

        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        reg = lattice.build_regularized_beat_grid(grid, 0.5, 0.0)
        self.assertEqual(reg.n_beats, grid.n_beats)

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "snap.wav"
            sf.write(str(wav), np.zeros(22050 * 4, dtype=np.float32), 22050)
            snapped = lattice.snap_beats_to_onsets(grid, str(wav))
            self.assertEqual(snapped.n_beats, grid.n_beats)

    def test_optimal_attack_shift_resists_outlier_spikes_and_handles_breakdowns(
        self,
    ) -> None:
        env_times = np.arange(0.0, 20.0, 0.001, dtype=np.float64)
        bt = np.arange(1.0, 19.0, 0.5, dtype=np.float64)
        shifts = np.arange(-0.020, 0.0205, 0.001, dtype=np.float64)

        # 1. 75% of beats align cleanly at 0ms (amp=1.0); 25% have extreme spikes
        #    at -7ms (amp=6.0) which would drag pure mean to -7ms.
        env = np.zeros_like(env_times)
        n_majority = (3 * bt.size) // 4
        for t in bt[:n_majority]:
            env += 1.0 * np.exp(-0.5 * ((env_times - t) / 0.002) ** 2)
        for t in bt[n_majority:]:
            env += 6.0 * np.exp(-0.5 * ((env_times - (t - 0.007)) / 0.002) ** 2)
        shift = lattice.optimal_attack_shift_sec(bt, env, env_times, shifts, 0.020)
        self.assertLessEqual(abs(shift), 0.001)

        # 2. >60% silent breakdown beats (median=0 everywhere), remaining beats
        #    peaking at -10ms: must still recover -10ms via mean fallback.
        env_bd = np.zeros_like(env_times)
        n_silent = (2 * bt.size) // 3
        for t in bt[n_silent:]:
            env_bd += 1.0 * np.exp(-0.5 * ((env_times - (t - 0.010)) / 0.002) ** 2)
        shift_bd = lattice.optimal_attack_shift_sec(
            bt, env_bd, env_times, shifts, 0.020
        )
        self.assertAlmostEqual(shift_bd, -0.010, delta=0.001)

    def test_multisection_halftime_doubles_only_halftime_section_fullband(self) -> None:
        sec1_bt = 0.1 + np.arange(80, dtype=np.float64) * (60.0 / 200.0)
        sec2_start = float(sec1_bt[-1]) + (60.0 / 200.0)
        sec2_bt = sec2_start + np.arange(32, dtype=np.float64) * (60.0 / 80.0)
        bt = np.concatenate([sec1_bt, sec2_bt])
        # Non-zero bar phase (index 1) in section 2 to verify phase preservation.
        db = np.concatenate([sec1_bt[::4], sec2_bt[1::4]])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=db,
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        dur = float(sec2_bt[-1]) + 1.0
        env_times = np.arange(0.0, dur, 0.002, dtype=np.float64)
        env = np.zeros_like(env_times)
        for t in sec1_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        ibi_160 = 60.0 / 160.0
        for t in sec2_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        for t in sec2_bt[:-1] + ibi_160:
            env += 0.96 * np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)

        out = lattice.maybe_double_halftime_from_onset_envelope(grid, env, env_times)

        self.assertTrue(np.all(np.diff(out.beat_times) > 0.0))
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        out_sec1 = out.beat_times[out.beat_times < boundary]
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        np.testing.assert_allclose(out_sec1, sec1_bt, atol=1e-9)
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)
        np.testing.assert_allclose(np.diff(out_sec2), ibi_160, atol=1e-6)

        out_db_sec1 = out.downbeat_times[out.downbeat_times < boundary]
        out_db_sec2 = out.downbeat_times[out.downbeat_times >= boundary]
        np.testing.assert_allclose(out_db_sec1, sec1_bt[::4], atol=1e-9)
        np.testing.assert_allclose(out_db_sec2, out_sec2[2::4], atol=1e-9)

    def test_multisection_halftime_doubles_via_highband_backbeat(self) -> None:
        sr = 22050
        ibi_200 = 60.0 / 200.0
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        sec1_bt = 0.1 + np.arange(65, dtype=np.float64) * ibi_200
        sec2_start = float(sec1_bt[-1]) + ibi_200
        sec2_bt = sec2_start + np.arange(30, dtype=np.float64) * ibi_80
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        dur = float(sec2_bt[-1]) + 1.0
        n_samp = int(round(dur * sr))
        y = np.zeros(n_samp, dtype=np.float32)
        tk = np.arange(800, dtype=np.float32) / float(sr)
        th = np.arange(400, dtype=np.float32) / float(sr)
        for t in sec1_bt:
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
        for t in sec2_bt:
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
        for t in sec2_bt[:-1] + ibi_160:
            ih = int(round(t * sr))
            if ih + 400 < n_samp:
                y[ih : ih + 400] += (
                    0.45 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )

        env, env_times = onset_envelope.compute_attack_onset_envelope(y, sr)
        out = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times, y=y, sr=sr
        )
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        out_sec1 = out.beat_times[out.beat_times < boundary]
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        np.testing.assert_allclose(out_sec1, sec1_bt, atol=1e-9)
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)
        np.testing.assert_allclose(np.diff(out_sec2), ibi_160, atol=1e-6)

    def test_multisection_negative_control_140_to_100_and_short_section(self) -> None:
        sec1_bt = 0.1 + np.arange(55, dtype=np.float64) * (60.0 / 140.0)
        sec2_start = float(sec1_bt[-1]) + 0.60
        sec2_bt = sec2_start + np.arange(35, dtype=np.float64) * (60.0 / 100.0)
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        dur = float(sec2_bt[-1]) + 1.0
        env_times = np.arange(0.0, dur, 0.002, dtype=np.float64)
        env = np.zeros_like(env_times)
        for t in sec1_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        for t in sec2_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        for t in sec2_bt[:-1] + (60.0 / 200.0):
            env += 0.50 * np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)

        out = lattice.maybe_double_halftime_from_onset_envelope(grid, env, env_times)
        self.assertIs(out, grid)

        # Short (<15 s) 80 BPM section with strong half-beats must not double.
        short_sec2 = float(sec1_bt[-1]) + 0.75 + np.arange(18, dtype=np.float64) * 0.75
        bt_short = np.concatenate([sec1_bt, short_sec2])
        grid_short = beat_grid.BeatGrid(
            beat_times=bt_short,
            downbeat_times=bt_short[::4],
            bpm=beat_grid.robust_bpm_from_beats(bt_short),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        env_short = np.zeros_like(env_times)
        for t in short_sec2:
            env_short += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        for t in short_sec2[:-1] + 0.375:
            env_short += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        self.assertIs(
            lattice.maybe_double_halftime_from_onset_envelope(
                grid_short, env_short, env_times
            ),
            grid_short,
        )

    def test_constant_tempo_halftime_parity_unchanged(self) -> None:
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        bt_80 = 0.2 + np.arange(32, dtype=np.float64) * ibi_80
        grid_80 = beat_grid.BeatGrid(
            beat_times=bt_80,
            downbeat_times=bt_80[1::4],
            bpm=80.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        dur = float(bt_80[-1]) + 1.0
        env_times = np.arange(0.0, dur, 0.002, dtype=np.float64)

        env_strong = np.zeros_like(env_times)
        for t in bt_80:
            env_strong += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        for t in bt_80[:-1] + ibi_160:
            env_strong += 0.95 * np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        doubled = lattice.maybe_double_halftime_from_onset_envelope(
            grid_80, env_strong, env_times
        )
        expected = lattice.build_regularized_beat_grid(
            grid_80,
            ibi_160,
            float(bt_80[0]),
            audio_duration_sec=float(env_times[-1]),
        )
        np.testing.assert_array_equal(doubled.beat_times, expected.beat_times)
        np.testing.assert_array_equal(doubled.downbeat_times, expected.downbeat_times)
        self.assertEqual(doubled.bpm, expected.bpm)

        env_weak = np.zeros_like(env_times)
        for t in bt_80:
            env_weak += np.exp(-0.5 * ((env_times - t) / 0.003) ** 2)
        unchanged = lattice.maybe_double_halftime_from_onset_envelope(
            grid_80, env_weak, env_times
        )
        self.assertIs(unchanged, grid_80)

    def test_halftime_98_5_bpm_highband_backbeat_and_breakdown_resilience(
        self,
    ) -> None:
        sr = 22050
        ibi_98_5 = 60.0 / 98.5
        ibi_197 = 60.0 / 197.0
        dur = 52.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_98_5), dtype=np.float64) * ibi_98_5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=98.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        # Case A: 98.5 BPM kick + crisp >2 kHz off-beat snare/hat backbeat, WITH a
        # 12s downbeat-only / quiet breakdown section (20s..32s) that dilutes global
        # half-beat energy. Must still double cleanly to 197.0 BPM.
        y = np.zeros(n_samp, dtype=np.float32)
        tk = np.arange(800, dtype=np.float32) / float(sr)
        th = np.arange(400, dtype=np.float32) / float(sr)
        for t in bt:
            if 20.0 <= t <= 32.0:
                # Breakdown: soft high-hat / tonal pulse ONLY on beat (no backbeat)
                ih = int(round(t * sr))
                if ih + 400 < n_samp:
                    y[ih : ih + 400] += (
                        0.25 * np.sin(2.0 * np.pi * 3500.0 * th) * np.exp(-th / 0.008)
                    )
                continue
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y[i0 : i0 + 800] += (
                    0.95 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            ih = int(round((t + ibi_197) * sr))
            if ih + 400 < n_samp:
                y[ih : ih + 400] += (
                    0.50 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )

        env, env_times = onset_envelope.compute_attack_onset_envelope(y, sr)
        doubled = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env, env_times, y=y, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 197.0, delta=0.5)
        self.assertLess(float(np.std(np.diff(doubled.beat_times))), 1e-6)

    def test_true_100_bpm_without_halftime_backbeat_does_not_double(self) -> None:
        sr = 22050
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        tk = np.arange(800, dtype=np.float32) / float(sr)
        th = np.arange(400, dtype=np.float32) / float(sr)

        # Case 1: Pure 100 BPM kick+hat on beats only (no half-beat attacks).
        y_beats_only = np.zeros(n_samp, dtype=np.float32)
        for t in bt:
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y_beats_only[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            if i0 + 400 < n_samp:
                y_beats_only[i0 : i0 + 400] += (
                    0.4 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        env1, t1 = onset_envelope.compute_attack_onset_envelope(y_beats_only, sr)
        out1 = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env1, t1, y=y_beats_only, sr=sr
        )
        self.assertIs(out1, grid)

        # Case 2: True 100 BPM dance groove with kick+hat on beats and softer
        # 8th-note hi-hats on off-beats (h_bh/h_max ~ 0.80-0.88, which must NOT
        # trigger false doubling above 95 BPM).
        y_hats = y_beats_only.copy()
        for t in bt[:-1]:
            ih = int(round((t + ibi_200) * sr))
            if ih + 400 < n_samp:
                y_hats[ih : ih + 400] += (
                    0.08 * np.sin(2.0 * np.pi * 5500.0 * th) * np.exp(-th / 0.005)
                )
        env2, t2 = onset_envelope.compute_attack_onset_envelope(y_hats, sr)
        out2 = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env2, t2, y=y_hats, sr=sr
        )
        self.assertIs(out2, grid)

    def test_refine_constant_bpm_handles_silent_breakdown_quarter_and_jitter(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        dur = 40.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_150 = 60.0 / 150.0
        dist = np.abs(((env_times - 0.1 + 0.5 * ibi_150) % ibi_150) - 0.5 * ibi_150)
        env = 0.05 + 4.0 * np.exp(-((dist / 0.006) ** 2))
        # Silent 10s breakdown occupying all of quarter 2 (10s..20s).
        env[(env_times >= 10.0) & (env_times < 20.0)] = 0.0

        # Raw jittery beats near 150.01 BPM (within 0.015 of true BPM) must still
        # snap onto the clean 150.00 BPM comb despite the silent breakdown quarter.
        true_bt = np.arange(0.1, dur - 0.2, ibi_150, dtype=np.float64)
        jittered_bt = np.sort(true_bt + rng.uniform(-0.035, 0.035, size=true_bt.size))
        jittered_grid = beat_grid.BeatGrid(
            beat_times=jittered_bt,
            downbeat_times=true_bt[::4],
            bpm=150.01,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        refined = lattice.refine_constant_bpm_from_onset_envelope(
            jittered_grid, env, env_times
        )
        self.assertAlmostEqual(float(refined.bpm), 150.0, delta=0.05)
        self.assertLess(float(np.std(np.diff(refined.beat_times))), 1e-9)

    def test_halftime_100_bpm_subpeak_highband_doubles_vs_4_4_non_halftime(
        self,
    ) -> None:
        sr = 22050
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        tk = np.arange(800, dtype=np.float32) / float(sr)
        th = np.arange(400, dtype=np.float32) / float(sr)

        # 1. True 100 BPM halftime (200 BPM groove): every beat has kick + bright
        #    >2 kHz transient slightly louder than the half-beat snare (so
        #    h_bh/h_max ~ 0.80 < 0.97, h_bh/h_med >= 1.8, 2-beat symmetric).
        y_half = np.zeros(n_samp, dtype=np.float32)
        for t in bt:
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y_half[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            if i0 + 400 < n_samp:
                y_half[i0 : i0 + 400] += (
                    0.50 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        for t in bt[:-1]:
            ih = int(round((t + ibi_200) * sr))
            if ih + 400 < n_samp:
                y_half[ih : ih + 400] += (
                    0.32 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        env_h, t_h = onset_envelope.compute_attack_onset_envelope(y_half, sr)
        ehi_h, thi_h = onset_envelope.compute_highband_onset_envelope(y_half, sr)
        acc_s, _ = lattice.onset_comb_profile(env_h, t_h, float(t_h[1] - t_h[0]), 100.0)
        b0 = int(np.argmax(acc_s))
        acc_hi, _ = lattice.onset_comb_profile(
            ehi_h, thi_h, float(thi_h[1] - thi_h[0]), 100.0
        )
        bh_hi = (int(round(b0 * acc_hi.size / acc_s.size)) + acc_hi.size // 2) % (
            acc_hi.size
        )
        h_bh = max(float(acc_hi[(bh_hi + d) % acc_hi.size]) for d in (-2, -1, 0, 1, 2))
        h_ratio = h_bh / float(np.max(acc_hi))
        self.assertGreaterEqual(h_ratio, 0.78)
        self.assertLess(h_ratio, 0.95)
        self.assertGreaterEqual(h_bh / max(float(np.median(acc_hi)), 1e-12), 1.8)
        doubled = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env_h, t_h, y=y_half, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 200.0, delta=0.5)

        # 2. Genuine 100 BPM 4/4 groove: kick on beats 1/3, bright snare on beats
        #    2/4, and 8th-note hi-hats on half-beats (h_bh/h_max ~ 0.80, yet
        #    broken 2-beat high-band symmetry -> must NOT falsely double).
        y_true = np.zeros(n_samp, dtype=np.float32)
        for idx, t in enumerate(bt):
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y_true[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            amp_hi = 0.25 if idx % 2 == 0 else 0.75
            if i0 + 400 < n_samp:
                y_true[i0 : i0 + 400] += (
                    amp_hi * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        for t in bt[:-1]:
            ih = int(round((t + ibi_200) * sr))
            if ih + 400 < n_samp:
                y_true[ih : ih + 400] += (
                    0.35 * np.sin(2.0 * np.pi * 5500.0 * th) * np.exp(-th / 0.005)
                )
        env_t, t_t = onset_envelope.compute_attack_onset_envelope(y_true, sr)
        unchanged = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env_t, t_t, y=y_true, sr=sr
        )
        self.assertIs(unchanged, grid)

    def test_multisection_halftime_doubles_with_single_outlier_ibi_via_mad(
        self,
    ) -> None:
        sec1_bt = 0.1 + np.arange(70, dtype=np.float64) * (60.0 / 160.0)
        sec2_start = float(sec1_bt[-1]) + (60.0 / 160.0)
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        sec2_bt = sec2_start + np.arange(30, dtype=np.float64) * ibi_80
        # Perturb 1 interior beat by +12ms so max(sec_ibis)-min(sec_ibis) = 0.024 > 0.005,
        # while MAD remains 0.0 and >= 85% of intervals remain steady.
        sec2_bt[10] += 0.012
        self.assertGreater(
            float(np.max(np.diff(sec2_bt)) - np.min(np.diff(sec2_bt))), 0.005
        )
        bt = np.concatenate([sec1_bt, sec2_bt])
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.concatenate([sec1_bt[::4], sec2_bt[::4]]),
            bpm=beat_grid.robust_bpm_from_beats(bt),
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        dur = float(sec2_bt[-1]) + 1.0
        env_times = np.arange(0.0, dur, 0.002, dtype=np.float64)
        env = np.zeros_like(env_times)
        for t in sec1_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        for t in sec2_bt:
            env += np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        for t in sec2_bt[:-1] + ibi_160:
            env += 0.96 * np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)

        out = lattice.maybe_double_halftime_from_onset_envelope(grid, env, env_times)
        boundary = 0.5 * (float(sec1_bt[-1]) + float(sec2_bt[0]))
        out_sec2 = out.beat_times[out.beat_times >= boundary]
        self.assertEqual(out_sec2.size, 2 * sec2_bt.size - 1)

    def test_refine_recovers_shattered_multioctave_grid_and_tail(self) -> None:
        rng = np.random.default_rng(11)
        dur = 120.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_250 = 60.0 / 250.0
        ibi_16th = ibi_250 / 4.0
        dist_b = np.abs(((env_times - 0.005 + 0.5 * ibi_250) % ibi_250) - 0.5 * ibi_250)
        dist_16 = np.abs(
            ((env_times - 0.005 + 0.5 * ibi_16th) % ibi_16th) - 0.5 * ibi_16th
        )
        env = (
            0.25
            + 1.6 * np.exp(-((dist_b / 0.006) ** 2))
            + 0.4 * np.exp(-((dist_16 / 0.005) ** 2))
        )

        # Construct shattered 3-octave BeatGrid (120/240/480ms + break-gaps) ending at 110s.
        bt_list = [0.05]
        cur = 0.05
        pattern = [0.120, 0.240, 0.480, 0.240, 0.120, 0.480]
        idx = 0
        while cur < 110.0:
            step = 1.2 if idx % 29 == 14 else pattern[idx % len(pattern)]
            cur += step + float(rng.uniform(-0.004, 0.004))
            if cur <= 110.0:
                bt_list.append(cur)
            idx += 1
        bt = np.asarray(bt_list, dtype=np.float64)
        shattered = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=127.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        refined = lattice.refine_constant_bpm_from_onset_envelope(
            shattered, env, env_times
        )
        self.assertAlmostEqual(float(refined.bpm), 250.0, delta=0.1)
        self.assertGreater(float(refined.beat_times[-1]), 119.0)

    def test_refine_preserves_multitempo_grid_with_unaligned_quarters(self) -> None:
        dur = 80.0
        dt = 0.005
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi1 = 60.0 / 108.0
        ibi2 = 60.0 / 170.4
        bt1 = np.arange(0.1, 40.0, ibi1, dtype=np.float64)
        bt2 = np.arange(float(bt1[-1]) + ibi2, 78.0, ibi2, dtype=np.float64)
        bt = np.concatenate([bt1, bt2])
        env = np.full_like(env_times, 0.1)
        for t in bt:
            env += 2.0 * np.exp(-0.5 * ((env_times - t) / 0.005) ** 2)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=170.4,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        out = lattice.refine_constant_bpm_from_onset_envelope(grid, env, env_times)
        self.assertIs(out, grid)

    def test_should_double_halftime_high_symmetry_companion(self) -> None:
        sr = 22050
        ibi_98_5 = 60.0 / 98.5
        ibi_197 = 60.0 / 197.0
        dur = 36.0
        n_samp = int(round(dur * sr))
        bt = 0.1 + np.arange(int((dur - 0.5) / ibi_98_5), dtype=np.float64) * ibi_98_5
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=98.5,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        tk = np.arange(800, dtype=np.float32) / float(sr)
        th = np.arange(400, dtype=np.float32) / float(sr)

        # Lead-heavy 197 BPM track: beat-0 has extra high-band lead so h_bh/h_max sits
        # near 0.70 (below 0.78), while full_ratio >= 0.65 and 2-beat symmetry >= 0.90.
        y_sym = np.zeros(n_samp, dtype=np.float32)
        for t in bt:
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y_sym[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            if i0 + 400 < n_samp:
                y_sym[i0 : i0 + 400] += (
                    0.65 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        for t in bt[:-1]:
            ih = int(round((t + ibi_197) * sr))
            if ih + 800 < n_samp:
                y_sym[ih : ih + 800] += (
                    0.45 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            if ih + 400 < n_samp:
                y_sym[ih : ih + 400] += (
                    0.26 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        env_s, t_s = onset_envelope.compute_attack_onset_envelope(y_sym, sr)
        ehi_s, thi_s = onset_envelope.compute_highband_onset_envelope(y_sym, sr)
        acc_s, _ = lattice.onset_comb_profile(env_s, t_s, float(t_s[1] - t_s[0]), 98.5)
        b0 = int(np.argmax(acc_s))
        acc_hi, _ = lattice.onset_comb_profile(
            ehi_s, thi_s, float(thi_s[1] - thi_s[0]), 98.5
        )
        bh_hi = (int(round(b0 * acc_hi.size / acc_s.size)) + acc_hi.size // 2) % (
            acc_hi.size
        )
        h_bh = max(float(acc_hi[(bh_hi + d) % acc_hi.size]) for d in (-2, -1, 0, 1, 2))
        h_ratio = h_bh / float(np.max(acc_hi))
        self.assertGreaterEqual(h_ratio, 0.64)
        self.assertLess(h_ratio, 0.78)
        doubled = lattice.maybe_double_halftime_from_onset_envelope(
            grid, env_s, t_s, y=y_sym, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 197.0, delta=0.5)

        # Genuine 100 BPM 4/4 kick/snare with h_bh/h_max ~ 0.72 and broken 2-beat
        # bar symmetry (sym < 0.90) must NOT double.
        ibi_100 = 60.0 / 100.0
        ibi_200 = 60.0 / 200.0
        bt100 = 0.1 + np.arange(int((dur - 0.5) / ibi_100), dtype=np.float64) * ibi_100
        grid100 = beat_grid.BeatGrid(
            beat_times=bt100,
            downbeat_times=bt100[::4],
            bpm=100.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        y_asym = np.zeros(n_samp, dtype=np.float32)
        for idx, t in enumerate(bt100):
            i0 = int(round(t * sr))
            if i0 + 800 < n_samp:
                y_asym[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            amp_hi = 0.25 if idx % 2 == 0 else 0.75
            if i0 + 400 < n_samp:
                y_asym[i0 : i0 + 400] += (
                    amp_hi * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        for t in bt100[:-1]:
            ih = int(round((t + ibi_200) * sr))
            if ih + 400 < n_samp:
                y_asym[ih : ih + 400] += (
                    0.30 * np.sin(2.0 * np.pi * 5500.0 * th) * np.exp(-th / 0.005)
                )
        env_a, t_a = onset_envelope.compute_attack_onset_envelope(y_asym, sr)
        unchanged = lattice.maybe_double_halftime_from_onset_envelope(
            grid100, env_a, t_a, y=y_asym, sr=sr
        )
        self.assertIs(unchanged, grid100)


if __name__ == "__main__":
    unittest.main()
