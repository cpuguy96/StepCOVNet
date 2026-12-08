from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid, onset_envelope


class OnsetEnvelopeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in onset_envelope.__all__))
        for sym in onset_envelope.__all__:
            self.assertTrue(hasattr(onset_envelope, sym), sym)

    def test_envelopes_silence_filter_and_preview(self) -> None:
        sr = 22050
        y = np.zeros(sr * 2, dtype=np.float32)
        y[sr // 2 : sr // 2 + 256] = 0.8
        rms = onset_envelope.centered_rms_envelope(y, frame_length=1024, hop_length=512)
        self.assertEqual(rms.ndim, 1)

        env, times = onset_envelope.compute_attack_onset_envelope(y, sr)
        self.assertEqual(env.shape, times.shape)

        hb_env, hb_times = onset_envelope.compute_highband_onset_envelope(y, sr)
        self.assertEqual(hb_env.shape, hb_times.shape)

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "clicks.wav"
            sf.write(str(wav), y, sr)
            rms_loaded = onset_envelope.load_audio_rms_envelope(str(wav))
            assert rms_loaded is not None
            mask = onset_envelope.audible_mask_for_times(
                np.array([0.5, 1.8], dtype=np.float64), rms_loaded
            )
            self.assertTrue(bool(mask[0]))
            filtered = onset_envelope.filter_silent_onsets(
                np.array([0.5, 1.8], dtype=np.float64), str(wav)
            )
            self.assertEqual(filtered.tolist(), [0.5])

            grid = beat_grid.BeatGrid(
                beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker=beat_grid.TRACKER_LIBROSA,
            )
            start, length = onset_envelope.estimate_sample_preview(
                str(wav), beat_grid=grid, sample_length_sec=1.0
            )
            self.assertGreaterEqual(start, 0.0)
            self.assertGreater(length, 0.0)

    def test_min_abs_db_none_cuts_loud_track_quiet_gap_fp_while_preserving_notes(
        self,
    ) -> None:
        sr = 22050
        t = np.arange(sr * 3, dtype=np.float32) / float(sr)
        # Main song sections (0..1s and 2..3s) at ~ -6 dBFS; quiet gap (1..2s)
        # is ~25 dB quieter (~ -31 dBFS), which is > -50 dBFS so legacy
        # min_abs_db=-50.0 bypasses it, whereas min_abs_db=None cuts it.
        amp = np.where((t >= 1.0) & (t < 2.0), 0.028, 0.5).astype(np.float32)
        y = amp * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "quiet_gap.wav"
            sf.write(str(wav), y, sr)
            rms_loaded = onset_envelope.load_audio_rms_envelope(str(wav))
            assert rms_loaded is not None

            query_times = np.array([0.5, 1.5, 2.5], dtype=np.float64)
            # Legacy default (min_abs_db=-50.0) keeps the -25 dB quiet-gap FP
            # because abs_db (~ -34 dBFS) >= -50.0 dBFS.
            legacy_mask = onset_envelope.audible_mask_for_times(
                query_times,
                rms_loaded,
                half_window_sec=0.25,
                min_rel_db=-18.0,
            )
            self.assertEqual(legacy_mask.tolist(), [True, True, True])

            # Pure relative gate (min_abs_db=None) drops the 1.5s quiet-gap FP
            # while keeping the audible notes at 0.5s and 2.5s.
            rel_mask = onset_envelope.audible_mask_for_times(
                query_times,
                rms_loaded,
                half_window_sec=0.25,
                min_rel_db=-18.0,
                min_abs_db=None,
            )
            self.assertEqual(rel_mask.tolist(), [True, False, True])

            filtered = onset_envelope.filter_silent_onsets(
                query_times,
                str(wav),
                rms_env=rms_loaded,
                half_window_sec=0.25,
                min_rel_db=-18.0,
                min_abs_db=None,
            )
            np.testing.assert_allclose(filtered, np.array([0.5, 2.5]))


if __name__ == "__main__":
    unittest.main()
