"""Public-API tests for stepcovnet.beat_tracking.beat_grid."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid


class BeatGridTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in beat_grid.__all__))
        for sym in beat_grid.__all__:
            self.assertTrue(hasattr(beat_grid, sym), sym)

    def test_beat_grid_cleaning_bpm_and_audio_cache(self) -> None:
        raw = np.array([0.0, 0.5, 0.505, 1.0, 1.5, 2.0], dtype=np.float64)
        cleaned = beat_grid.clean_beat_times(raw, min_spacing_sec=0.05)
        self.assertEqual(cleaned.tolist(), [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertAlmostEqual(
            beat_grid.robust_bpm_from_beats(cleaned), 120.0, places=3
        )

        grid = beat_grid.BeatGrid(
            beat_times=cleaned,
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertEqual(grid.n_beats, 5)
        self.assertEqual(grid.per_beat_bpm().shape, (5,))

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "tone.wav"
            sf.write(str(wav), np.zeros(2205, dtype=np.float32), 22050)
            y, sr = beat_grid.load_mono_audio_cached(wav, sr=22050)
            self.assertEqual(sr, 22050)
            self.assertGreater(y.size, 0)


if __name__ == "__main__":
    unittest.main()
