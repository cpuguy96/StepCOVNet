from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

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

        lb_env, lb_times = onset_envelope.compute_lowband_onset_envelope(y, sr)
        self.assertEqual(lb_env.shape, lb_times.shape)
        self.assertGreater(float(np.max(lb_env)), 0.0)
        empty_lb, empty_lt = onset_envelope.compute_lowband_onset_envelope(
            np.zeros(256, dtype=np.float32), sr
        )
        self.assertEqual(empty_lb.size, 0)
        self.assertEqual(empty_lt.size, 0)
        neg_lb, neg_lt = onset_envelope.compute_lowband_onset_envelope(
            y, sr, max_hz=-1.0
        )
        self.assertEqual(neg_lb.size, 0)
        self.assertEqual(neg_lt.size, 0)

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

    def test_short_silent_error_and_empty_branches(self) -> None:
        self.assertEqual(
            onset_envelope.centered_rms_envelope(
                np.zeros(0, dtype=np.float32), frame_length=257, hop_length=64
            ).size,
            0,
        )
        # Below 256 samples -> empty attack env; 256..511 -> RMS only (no STFT).
        env_short, t_short = onset_envelope.compute_attack_onset_envelope(
            np.zeros(100, dtype=np.float32), 22050
        )
        self.assertEqual(env_short.size, 0)
        self.assertEqual(t_short.size, 0)
        env_mid, t_mid = onset_envelope.compute_attack_onset_envelope(
            np.linspace(0.0, 1.0, 300, dtype=np.float32), 22050
        )
        self.assertEqual(env_mid.shape, t_mid.shape)
        self.assertGreater(env_mid.size, 0)

        # Highband short waveform and min_hz above Nyquist.
        hb_empty, _ = onset_envelope.compute_highband_onset_envelope(
            np.zeros(100, dtype=np.float32), 22050
        )
        self.assertEqual(hb_empty.size, 0)
        hb_nyq, _ = onset_envelope.compute_highband_onset_envelope(
            np.zeros(1024, dtype=np.float32), 1000, min_hz=2000.0
        )
        self.assertEqual(hb_nyq.size, 0)

        # Empty timestamps / empty rms_env / timestamp outside t_rms.
        dummy_env = (
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.0, 0.1], dtype=np.float64),
            0.5,
        )
        self.assertEqual(
            onset_envelope.audible_mask_for_times(
                np.zeros(0, dtype=np.float64), dummy_env
            ).size,
            0,
        )
        all_true = onset_envelope.audible_mask_for_times(
            np.array([0.5], dtype=np.float64),
            (np.zeros(0), np.zeros(0), 1.0),
        )
        self.assertTrue(bool(all_true[0]))
        out_of_range = onset_envelope.audible_mask_for_times(
            np.array([-5.0], dtype=np.float64), dummy_env, half_window_sec=0.1
        )
        self.assertFalse(bool(out_of_range[0]))

        # filter_silent_onsets empty and all-audible fast paths.
        self.assertEqual(
            onset_envelope.filter_silent_onsets(
                np.zeros(0, dtype=np.float64), "missing.wav"
            ).size,
            0,
        )
        kept_all = onset_envelope.filter_silent_onsets(
            np.array([0.05], dtype=np.float64), "missing.wav", rms_env=dummy_env
        )
        self.assertEqual(kept_all.tolist(), [0.05])

        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "corrupt.wav"
            bad.write_bytes(b"not audio")
            with mock.patch.object(
                beat_grid,
                "load_mono_audio_cached",
                side_effect=OSError("decode error"),
                autospec=True,
            ):
                self.assertIsNone(onset_envelope.load_audio_rms_envelope(str(bad)))

            silent = pathlib.Path(tmp) / "silent.wav"
            sf.write(str(silent), np.zeros(4096, dtype=np.float32), 22050)
            self.assertIsNone(onset_envelope.load_audio_rms_envelope(str(silent)))

    def test_estimate_sample_preview_full_and_edge_cases(self) -> None:
        sr = 22050
        # Empty audio -> (0.0, req_len).
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.zeros(0, dtype=np.float32), sr),
            autospec=True,
        ):
            s0, l0 = onset_envelope.estimate_sample_preview(
                "empty.wav", sample_length_sec=10.0
            )
        self.assertEqual((s0, l0), (0.0, 10.0))

        # n_frames < 4 with low sr.
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.ones(300, dtype=np.float32), 100),
            autospec=True,
        ):
            s_tiny, _ = onset_envelope.estimate_sample_preview(
                "lowsr.wav", sample_length_sec=1.0
            )
        self.assertEqual(s_tiny, 0.0)

        # n_starts <= 1 branch: low sr=170 gives frame_sec=3.01s, so a 12s track
        # has 4 frames (>= 4) and sample_length_sec=10.9s rounds to 4 win_frames.
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.ones(170 * 12, dtype=np.float32), 170),
            autospec=True,
        ):
            s_one, _ = onset_envelope.estimate_sample_preview(
                "one.wav", sample_length_sec=10.9
            )
        self.assertEqual(s_one, 0.0)

        # Full-length track (duration >= eff_len + 10.0) with loud chorus in middle.
        dur = 26.0
        t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
        amp = np.where((t >= 8.0) & (t < 15.0), 0.8, 0.05).astype(np.float32)
        y = amp * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        bt = np.arange(0.0, dur, 0.5, dtype=np.float64)
        grid_db = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=bt[::4],
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        grid_no_db = beat_grid.BeatGrid(
            beat_times=bt,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=120.0,
            tracker=beat_grid.TRACKER_LIBROSA,
        )
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(y, sr),
            autospec=True,
        ):
            s_full, l_full = onset_envelope.estimate_sample_preview(
                "full.wav", beat_grid=grid_db, sample_length_sec=5.0
            )
            self.assertGreater(s_full, 0.0)
            self.assertEqual(l_full, 5.0)
            # Short-duration branch (duration < eff_len + 10.0) without downbeats.
            s_short, _ = onset_envelope.estimate_sample_preview(
                "full.wav", beat_grid=grid_no_db, sample_length_sec=20.0
            )
            self.assertGreaterEqual(s_short, 0.0)
            # Feasible anchors far away (> 4s) -> no snap.
            far_grid = beat_grid.BeatGrid(
                beat_times=np.array([0.0, 25.5], dtype=np.float64),
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=2.35,
                tracker=beat_grid.TRACKER_LIBROSA,
            )
            s_far, _ = onset_envelope.estimate_sample_preview(
                "full.wav", beat_grid=far_grid, sample_length_sec=5.0
            )
            self.assertGreater(s_far, 4.0)
            # Anchors all beyond feasible duration - eff_len + 0.5.
            late_grid = beat_grid.BeatGrid(
                beat_times=np.array([24.0, 25.0], dtype=np.float64),
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=60.0,
                tracker=beat_grid.TRACKER_LIBROSA,
            )
            s_late, _ = onset_envelope.estimate_sample_preview(
                "full.wav", beat_grid=late_grid, sample_length_sec=5.0
            )
            self.assertGreater(s_late, 0.0)
            # Trigger empty valid_mask fallback (min_start == max_start between ticks).
            s_fb, _ = onset_envelope.estimate_sample_preview(
                "full.wav", sample_length_sec=22.0
            )
            self.assertGreaterEqual(s_fb, 0.0)

        # Shorter duration with beat_grid=None and dur < eff_len + 10.
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(y[: sr * 6], sr),
            autospec=True,
        ):
            s_none, _ = onset_envelope.estimate_sample_preview(
                "short6.wav", beat_grid=None, sample_length_sec=2.0
            )
            self.assertGreaterEqual(s_none, 0.0)

        # Trigger valid_mask all-False (0.80 * dur < eff_len and dur >= eff_len + 10).
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(np.ones(sr * 60, dtype=np.float32), sr),
            autospec=True,
        ):
            s_mask, _ = onset_envelope.estimate_sample_preview(
                "mask.wav", sample_length_sec=50.0
            )
            self.assertGreaterEqual(s_mask, 0.0)

    def test_estimate_sample_preview_bar_aligned_length_varied_bpms(self) -> None:
        sr = 22050
        dur = 120.0
        t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
        # Loud chorus zone inside [30%, 50%] of the track so #SAMPLESTART snaps there.
        amp = np.where((t >= 36.0) & (t < 60.0), 0.8, 0.05).astype(np.float32)
        y = amp * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

        # (bpm, expected_bars): covers primary 8/16-bar window, extreme BPM 4/32-bar
        # fallback, and the 160-192 BPM gap (174 BPM -> 8 bars = 11.034 s exact).
        cases = (
            (80.0, 4),
            (128.0, 8),
            (140.0, 8),
            (174.0, 8),
            (210.0, 16),
            (390.0, 32),
        )
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(y, sr),
            autospec=True,
        ):
            for bpm, expected_bars in cases:
                with self.subTest(bpm=bpm):
                    ibi = 60.0 / bpm
                    bt = np.arange(0.123, dur - 0.1, ibi, dtype=np.float64)
                    db = bt[::4]
                    grid = beat_grid.BeatGrid(
                        beat_times=bt,
                        downbeat_times=db,
                        bpm=bpm,
                        tracker=beat_grid.TRACKER_BEAT_THIS,
                    )
                    start, length = onset_envelope.estimate_sample_preview(
                        f"track_{bpm}.wav", beat_grid=grid, sample_length_sec=15.0
                    )
                    preview_end = start + length
                    nearest_db_err_ms = float(np.min(np.abs(db - preview_end))) * 1000.0
                    self.assertLessEqual(nearest_db_err_ms, 5.0)
                    expected_len = expected_bars * 4.0 * ibi
                    self.assertAlmostEqual(length, expected_len, delta=0.005)
                    self.assertLessEqual(preview_end, dur + 1e-6)

    def test_estimate_sample_preview_bar_aligned_variable_bpm_and_edge_cases(
        self,
    ) -> None:
        sr = 22050
        dur = 120.0
        t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
        amp = np.where((t >= 35.0) & (t < 60.0), 0.8, 0.05).astype(np.float32)
        y = amp * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

        # Variable-BPM grid: 120 BPM up to beat 80 (40 s), then 155 BPM thereafter.
        ibi1 = 60.0 / 120.0
        ibi2 = 60.0 / 155.0
        bt1 = np.arange(0.0, 40.0, ibi1, dtype=np.float64)
        bt2 = 40.0 + np.arange(0, 200, dtype=np.float64) * ibi2
        bt2 = bt2[bt2 < dur - 0.1]
        bt_var = np.concatenate([bt1, bt2])
        db_var = bt_var[::4]
        grid_var = beat_grid.BeatGrid(
            beat_times=bt_var,
            downbeat_times=db_var,
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        grid_var_nodb = beat_grid.BeatGrid(
            beat_times=bt_var,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=135.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )

        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(y, sr),
            autospec=True,
        ):
            # Downbeats present across BPM transition: end lands within +/-5 ms of downbeat.
            s_var, l_var = onset_envelope.estimate_sample_preview(
                "var.wav", beat_grid=grid_var, sample_length_sec=15.0
            )
            self.assertLessEqual(
                float(np.min(np.abs(db_var - (s_var + l_var)))) * 1000.0, 5.0
            )
            # Empty downbeats -> falls back to 4-beat spacing from start beat.
            s_nodb, l_nodb = onset_envelope.estimate_sample_preview(
                "var_nodb.wav", beat_grid=grid_var_nodb, sample_length_sec=15.0
            )
            start_i = int(np.argmin(np.abs(bt_var - s_nodb)))
            end_i = int(np.argmin(np.abs(bt_var - (s_nodb + l_nodb))))
            self.assertEqual((end_i - start_i) % 4, 0)
            self.assertLessEqual(abs(bt_var[end_i] - (s_nodb + l_nodb)) * 1000.0, 5.0)

            # Anchor far from any marker (> 0.05 s) -> falls back to unaligned req_len.
            far_grid = beat_grid.BeatGrid(
                beat_times=np.array([0.0, 110.0], dtype=np.float64),
                downbeat_times=np.zeros(0, dtype=np.float64),
                bpm=60.0,
                tracker=beat_grid.TRACKER_LIBROSA,
            )
            _s_far, l_far = onset_envelope.estimate_sample_preview(
                "far.wav", beat_grid=far_grid, sample_length_sec=15.0
            )
            self.assertEqual(l_far, 15.0)

            # No candidate bar count fits remaining duration -> falls back safely.
            tiny_grid = beat_grid.BeatGrid(
                beat_times=np.arange(35.0, 41.0, 1.0, dtype=np.float64),
                downbeat_times=np.array([35.0, 39.0], dtype=np.float64),
                bpm=60.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            _s_tiny, l_tiny = onset_envelope.estimate_sample_preview(
                "tiny.wav", beat_grid=tiny_grid, sample_length_sec=15.0
            )
            self.assertEqual(l_tiny, 15.0)

            # Downbeat candidates exist past remaining audio duration -> skipped safely.
            over_bt = np.arange(0.0, 160.0, 0.5, dtype=np.float64)
            over_grid = beat_grid.BeatGrid(
                beat_times=over_bt,
                downbeat_times=over_bt[::4],
                bpm=120.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            s_over, l_over = onset_envelope.estimate_sample_preview(
                "over.wav", beat_grid=over_grid, sample_length_sec=15.0
            )
            self.assertLessEqual(s_over + l_over, dur + 1e-6)
            # Direct check where a 4-bar marker sits past remaining audio end.
            past_end_grid = beat_grid.BeatGrid(
                beat_times=np.arange(10.0, 150.0, 1.0, dtype=np.float64),
                downbeat_times=np.array(
                    [
                        _s_tiny,
                        _s_tiny + 1.0,
                        _s_tiny + 2.0,
                        _s_tiny + 3.0,
                        _s_tiny + 99.0,
                    ],
                    dtype=np.float64,
                ),
                bpm=60.0,
                tracker=beat_grid.TRACKER_BEAT_THIS,
            )
            _s_pe, l_pe = onset_envelope.estimate_sample_preview(
                "past_end.wav", beat_grid=past_end_grid, sample_length_sec=15.0
            )
            self.assertEqual(l_pe, 15.0)

        # Track too short for 4 bars -> falls back safely clamped to remaining.
        short_y = y[: sr * 18]
        short_bt = np.arange(0.0, 17.5, 0.5, dtype=np.float64)
        short_grid = beat_grid.BeatGrid(
            beat_times=short_bt,
            downbeat_times=short_bt[::4],
            bpm=120.0,
            tracker=beat_grid.TRACKER_BEAT_THIS,
        )
        with mock.patch.object(
            beat_grid,
            "load_mono_audio_cached",
            return_value=(short_y, sr),
            autospec=True,
        ):
            s_sh, l_sh = onset_envelope.estimate_sample_preview(
                "short.wav", beat_grid=short_grid, sample_length_sec=15.0
            )
            self.assertLessEqual(s_sh + l_sh, 18.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
