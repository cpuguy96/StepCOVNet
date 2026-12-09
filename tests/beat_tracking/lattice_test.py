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
)


class LatticeTest(unittest.TestCase):
    def test_public_only_all_exports_and_facade_reexports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in lattice.__all__))
        for sym in lattice.__all__:
            self.assertTrue(hasattr(lattice, sym), sym)
        for mod in (lattice_core, lattice_halftime):
            for sym in mod.__all__:
                if sym in lattice.__all__:
                    self.assertIs(getattr(lattice, sym), getattr(mod, sym), sym)

    def test_snap_beats_to_onsets(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "snap.wav"
            sf.write(str(wav), np.zeros(22050 * 4, dtype=np.float32), 22050)
            snapped = lattice.snap_beats_to_onsets(grid, str(wav))
            self.assertEqual(snapped.n_beats, grid.n_beats)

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


if __name__ == "__main__":
    unittest.main()
