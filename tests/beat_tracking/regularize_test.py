"""Public-API tests for stepcovnet.beat_tracking.regularize."""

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


if __name__ == "__main__":
    unittest.main()
