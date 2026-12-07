from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid, lattice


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


if __name__ == "__main__":
    unittest.main()
