from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid, lattice, onset_envelope


class LatticeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in lattice.__all__))
        for sym in lattice.__all__:
            self.assertTrue(hasattr(lattice, sym), sym)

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


if __name__ == "__main__":
    unittest.main()
