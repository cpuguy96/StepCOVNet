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

    def test_anchor_times_to_beats_extrapolation_and_sm_bpm_segments(self) -> None:
        bt = np.array([1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
        no_db = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        self.assertEqual(no_db.anchor_time_sec, 1.0)
        self.assertEqual(no_db.sm_offset_sec, -1.0)
        # Extrapolate both before bt[0] and after bt[-1].
        mapped = no_db.times_to_beats(np.array([0.5, 1.0, 3.0, 3.5], dtype=np.float64))
        np.testing.assert_allclose(mapped, [-1.0, 0.0, 4.0, 5.0], atol=1e-9)

        # Variable-tempo grid covering idx_0 inside grid, idx_0 >= n-1, and
        # consecutive plateaus whose BPM differs by < 0.05 (merged out).
        var_bt = np.array(
            [0.0, 0.5, 1.0, 1.5, 1.9, 2.3, 2.7, 3.1, 3.5001, 3.9002, 4.3003],
            dtype=np.float64,
        )
        var_grid = beat_grid.BeatGrid(
            beat_times=var_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        # idx_0 inside the first plateau (hits early break) and final plateau (else).
        segs_first, off_first = var_grid.sm_bpm_segments(anchor_time_sec=0.5)
        self.assertEqual(segs_first[0][0], 0.0)
        self.assertAlmostEqual(off_first, -0.5, places=3)

        segs_mid, off_mid = var_grid.sm_bpm_segments(anchor_time_sec=2.3)
        self.assertEqual(segs_mid[0][0], 0.0)
        self.assertAlmostEqual(off_mid, -2.3, places=3)

        # idx_0 >= n - 1 (anchor beyond final beat).
        segs_end, off_end = var_grid.sm_bpm_segments(anchor_time_sec=5.1)
        self.assertEqual(len(segs_end), 1)
        self.assertAlmostEqual(off_end, -5.1, places=3)

        # idx_0 inside the final plateau (hits the loop-exhaustion else branch).
        segs_last, off_last = var_grid.sm_bpm_segments(anchor_time_sec=4.0)
        self.assertEqual(len(segs_last), 1)
        self.assertAlmostEqual(off_last, -4.0, places=3)

        # Force two adjacent raw segments with nearly identical BPM (< 0.05 diff)
        # by using a tiny max_drift_sec on a slightly perturbed plateau.
        tiny_bt = np.array(
            [0.0, 0.5000, 1.0000, 1.5000, 1.9000, 2.3000, 2.7000, 3.10005, 3.5001],
            dtype=np.float64,
        )
        tiny_grid = beat_grid.BeatGrid(
            beat_times=tiny_bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        segs_dedup, _ = tiny_grid.sm_bpm_segments(max_drift_sec=1e-5)
        for (_, b1), (_, b2) in zip(segs_dedup, segs_dedup[1:], strict=False):
            self.assertGreaterEqual(abs(b2 - b1), 0.05)


if __name__ == "__main__":
    unittest.main()
