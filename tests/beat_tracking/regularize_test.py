from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid, regularize


class RegularizeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in regularize.__all__))
        for sym in regularize.__all__:
            self.assertTrue(hasattr(regularize, sym), sym)

    def test_regularize_grid_and_estimate_beats(self) -> None:
        bt = np.arange(0.0, 4.0, 0.5, dtype=np.float64) + 0.002
        db = np.array([0.0, 2.0], dtype=np.float64)
        self.assertGreater(regularize.harmonic_ibi_fraction(np.diff(bt), 0.5), 0.9)

        grid = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=db,
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        reg = regularize.regularize_beat_grid(grid, audio_duration_sec=4.0)
        self.assertGreater(reg.n_beats, 4)

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "est.wav"
            sr = 22050
            y = np.zeros(sr * 4, dtype=np.float32)
            for t in np.arange(0.0, 4.0, 0.5):
                y[int(t * sr) : int(t * sr) + 64] = 0.8
            sf.write(str(wav), y, sr)
            with mock.patch.object(
                regularize, "estimate_beats_librosa", return_value=grid
            ):
                est = regularize.estimate_beats(
                    str(wav),
                    tracker=beat_grid.TRACKER_LIBROSA,
                    snap_to_onsets=False,
                    regularize_tempo=True,
                )
            self.assertAlmostEqual(est.bpm, 120.0, delta=1.0)

    def test_regularize_recovers_global_lattice_with_localized_spur_burst(
        self,
    ) -> None:
        # 148 BPM steady song with a localized 16-26s burst of spurious extra
        # detections (inflating raw beat count so raw inlier fraction < 0.85,
        # while lattice coverage >= 0.85).
        ibi = 60.0 / 148.0
        true_bt = 0.25 + np.arange(320, dtype=np.float64) * ibi
        spurs = np.array(
            [true_bt[k] + offset for k in range(40, 65) for offset in (-0.09, 0.09)],
            dtype=np.float64,
        )
        raw_bt = np.sort(np.concatenate([true_bt, spurs]))
        grid = beat_grid.BeatGrid(
            beat_times=raw_bt,
            downbeat_times=true_bt[::4],
            bpm=151.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg = regularize.regularize_beat_grid(
            grid, audio_duration_sec=float(true_bt[-1]) + 0.5
        )
        self.assertLess(float(np.std(np.diff(reg.beat_times))), 1e-9)
        self.assertAlmostEqual(reg.bpm, 148.0, delta=0.15)

    def test_regularize_folds_double_time_global_grid_below_250_bpm(self) -> None:
        ibi_225 = 60.0 / 225.0
        true_225 = 0.4 + np.arange(80, dtype=np.float64) * ibi_225
        dbl_450 = 0.4 + np.arange(160, dtype=np.float64) * (0.5 * ibi_225)
        grid = beat_grid.BeatGrid(
            beat_times=dbl_450,
            downbeat_times=true_225[::4],
            bpm=450.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        reg = regularize.regularize_beat_grid(grid)
        self.assertAlmostEqual(reg.bpm, 225.0, places=3)
        self.assertLess(float(np.std(np.diff(reg.beat_times))), 1e-9)


if __name__ == "__main__":
    unittest.main()
