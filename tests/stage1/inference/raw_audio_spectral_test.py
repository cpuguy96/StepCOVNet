from __future__ import annotations

import pathlib
import tempfile
import types
import unittest
import wave
from unittest import mock

import librosa
import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.core import constants
from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import ensemble
from stepcovnet.stage1.inference import raw_audio_eval_cli as eval_raw_audio_onset
from stepcovnet.stage1.models import families as itgpt_arch_families


class ItgptRawAudioSpectralTest(unittest.TestCase):
    def test_silence_gating_drops_phantom_trailing_and_leading_onsets(self) -> None:
        sr = 22050
        dur = 8.0
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        samples = np.zeros_like(t)
        # Musical 440 Hz tone strictly on [0.5s, 4.0s]; 0.0-0.5s and 4.0-8.0s silent.
        audible_band = (t >= 0.5) & (t <= 4.0)
        samples[audible_band] = 0.4 * np.sin(2.0 * np.pi * 440.0 * t[audible_band])
        pcm = (samples * 32767.0).astype(np.int16)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "lead_trail_silence.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            raw_onsets = np.array([0.05, 0.6, 2.0, 3.9, 5.0, 7.5], dtype=np.float64)
            filtered = beat_tracking.filter_silent_onsets(raw_onsets, str(wav_path))
            np.testing.assert_allclose(filtered, [0.6, 2.0, 3.9])

            # Non-existent audio path is a safe no-op.
            np.testing.assert_allclose(
                beat_tracking.filter_silent_onsets(
                    raw_onsets, str(wav_path) + ".missing"
                ),
                raw_onsets,
            )

            # End-to-end predict_itgpt_pack_from_audio suppresses silent tail beats.
            grid = beat_tracking.BeatGrid(
                beat_times=np.arange(0.5, 8.0, 0.5, dtype=np.float64),  # 15 beats
                downbeat_times=np.arange(0.5, 8.0, 2.0, dtype=np.float64),
                bpm=120.0,
                tracker=beat_tracking.TRACKER_BEAT_THIS,
            )
            dummy_model = types.SimpleNamespace(n_frames_per_beat=24, max_beats=64)

            def _fake_slots(_model, synth_chart, **_kwargs):
                n_b = synth_chart.n_beats
                probs = np.zeros((n_b, 48), dtype=np.float32)
                # Fire on beats inside tone (t=1.0, 2.0) AND deep inside silence (t=7.0, 7.5).
                probs[1, 0] = 0.95
                probs[3, 0] = 0.95
                probs[-2, 0] = 0.95
                probs[-1, 0] = 0.95
                return probs

            with (
                mock.patch.object(
                    beat_tracking, "estimate_beats", return_value=grid, autospec=True
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_or_extract_mert_for_audio",
                    return_value=np.ones((900, 16), dtype=np.float32),
                    autospec=True,
                ),
                mock.patch.object(
                    ensemble.itgpt_eval,
                    "predict_chart_slots",
                    side_effect=_fake_slots,
                    autospec=True,
                ),
            ):
                gated, _ = stage1_inference.predict_itgpt_pack_from_audio(
                    str(wav_path), dummy_model, device="cpu", filter_silence=True
                )
                ungated, _ = stage1_inference.predict_itgpt_pack_from_audio(
                    str(wav_path), dummy_model, device="cpu", filter_silence=False
                )

            for diff_name, ons in gated.items():
                self.assertTrue(
                    np.all(ons <= 4.15),
                    msg=f"{diff_name} leaked trailing silence: {ons}",
                )
            self.assertGreater(float(ungated["Challenge"][-1]), 6.5)

    def test_needs_spectral48_transient_single_and_ensemble(self) -> None:
        base_m = itgpt_arch_families.build_arch_model(
            itgpt_arch_families.ARCH_CONFORMER,
            feature_dim=16,
            d_model=32,
            n_heads=2,
            n_layers=2,
            d_skip=16,
            cnn_hidden=8,
            cond_dim=16,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            use_transient_stream=False,
        )
        tr_m = itgpt_arch_families.build_arch_model(
            itgpt_arch_families.ARCH_CONFORMER,
            feature_dim=16,
            d_model=32,
            n_heads=2,
            n_layers=2,
            d_skip=16,
            cnn_hidden=8,
            cond_dim=16,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            use_transient_stream=True,
        )
        self.assertFalse(stage1_inference.needs_spectral48_transient(base_m))
        self.assertTrue(stage1_inference.needs_spectral48_transient(tr_m))
        self.assertFalse(
            stage1_inference.needs_spectral48_transient(
                types.SimpleNamespace(n_frames_per_beat=24, max_beats=64)
            )
        )
        self.assertTrue(
            stage1_inference.needs_spectral48_transient(
                types.SimpleNamespace(use_transient_stream=True, transient_stem=None)
            )
        )
        self.assertFalse(
            stage1_inference.needs_spectral48_transient(
                types.SimpleNamespace(
                    use_transient_stream=True,
                    transient_stem=types.SimpleNamespace(transient_dim=16),
                )
            )
        )
        self.assertTrue(
            stage1_inference.needs_spectral48_transient(
                types.SimpleNamespace(models=(base_m, tr_m))
            )
        )
        self.assertFalse(
            stage1_inference.needs_spectral48_transient(
                types.SimpleNamespace(models=(base_m,))
            )
        )

    def test_predict_itgpt_delivers_aligned_spectral48_and_skips_when_disabled(
        self,
    ) -> None:
        sr = 22050
        n_beats = 16
        beat_sec = 0.5
        t = np.arange(int((n_beats * beat_sec + 0.5) * sr), dtype=np.float64) / sr
        samples = 0.08 * np.sin(2.0 * np.pi * 220.0 * t)
        for beat in range(n_beats):
            start = int(beat * beat_sec * sr)
            if start + 150 < samples.size:
                samples[start : start + 150] += 0.8 * np.exp(
                    -np.arange(150, dtype=np.float64) / 18.0
                )
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)

        bt16 = 0.2 + np.arange(n_beats, dtype=np.float64) * beat_sec
        grid_trim = beat_tracking.BeatGrid(
            beat_times=bt16,
            downbeat_times=bt16[2::4],
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        grid_pad = beat_tracking.BeatGrid(
            beat_times=bt16,
            downbeat_times=bt16[5::4],
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = np.ones((1000, 16), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "clicks.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            raw_tr_trim = spectral48.compute_beat_synced_spectral48_features(
                str(wav_path), grid_trim.beat_times_with_end
            ).astype(np.float32)
            self.assertEqual(raw_tr_trim.shape, (16, 48, 32))

            tr_model = types.SimpleNamespace(
                n_frames_per_beat=24,
                max_beats=64,
                use_transient_stream=True,
                transient_stem=types.SimpleNamespace(transient_dim=32),
            )
            base_model = types.SimpleNamespace(
                n_frames_per_beat=24,
                max_beats=64,
                use_transient_stream=False,
                transient_stem=None,
            )

            seen_charts = []

            def _capture_slots(_model, synth_chart, **_kwargs) -> np.ndarray:
                seen_charts.append(synth_chart)
                probs = np.zeros((synth_chart.n_beats, 48), dtype=np.float32)
                probs[:, 0] = 0.8
                return probs

            with (
                mock.patch.object(
                    stage1_inference,
                    "load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ),
                mock.patch.object(
                    ensemble.itgpt_eval,
                    "predict_chart_slots",
                    side_effect=_capture_slots,
                    autospec=True,
                ),
            ):
                # 1. Single-chart trim case (db0_idx=2 -> 14 beats).
                stage1_inference.predict_itgpt_onsets_from_audio(
                    str(wav_path),
                    tr_model,
                    beat_grid=grid_trim,
                    device="cpu",
                    filter_silence=False,
                )
                trim_chart = seen_charts[-1]
                self.assertIsNotNone(trim_chart.transient_features)
                assert trim_chart.transient_features is not None
                self.assertEqual(trim_chart.transient_features.shape, (14, 48, 32))
                self.assertEqual(trim_chart.transient_features.dtype, np.float32)
                np.testing.assert_allclose(
                    trim_chart.transient_features, raw_tr_trim[2:], atol=1e-6
                )

                # 2. Single-chart left-pad case (db0_idx=5 -> 3 zero beats + 16 beats).
                stage1_inference.predict_itgpt_onsets_from_audio(
                    str(wav_path),
                    tr_model,
                    beat_grid=grid_pad,
                    device="cpu",
                    filter_silence=False,
                )
                pad_chart = seen_charts[-1]
                self.assertIsNotNone(pad_chart.transient_features)
                assert pad_chart.transient_features is not None
                self.assertEqual(pad_chart.transient_features.shape, (19, 48, 32))
                self.assertEqual(
                    float(np.abs(pad_chart.transient_features[:3]).sum()), 0.0
                )
                np.testing.assert_allclose(
                    pad_chart.transient_features[3:], raw_tr_trim, atol=1e-6
                )

                # 3. Pack mode extracts spectral48 once per song across all difficulties.
                seen_charts.clear()
                with mock.patch.object(
                    spectral48,
                    "compute_beat_synced_spectral48_features",
                    wraps=spectral48.compute_beat_synced_spectral48_features,
                    autospec=True,
                ) as spy_s48:
                    stage1_inference.predict_itgpt_pack_from_audio(
                        str(wav_path),
                        tr_model,
                        beat_grid=grid_trim,
                        device="cpu",
                        filter_silence=False,
                    )
                spy_s48.assert_called_once()
                self.assertEqual(len(seen_charts), 5)
                for chart_i in seen_charts:
                    self.assertIsNotNone(chart_i.transient_features)
                    assert chart_i.transient_features is not None
                    self.assertEqual(chart_i.transient_features.shape, (14, 48, 32))

                # 4. use_transient_stream=False skips spectral48 with zero overhead.
                seen_charts.clear()
                with mock.patch.object(
                    spectral48,
                    "compute_beat_synced_spectral48_features",
                    autospec=True,
                ) as mock_s48_off:
                    stage1_inference.predict_itgpt_onsets_from_audio(
                        str(wav_path),
                        base_model,
                        beat_grid=grid_trim,
                        device="cpu",
                        filter_silence=False,
                    )
                    stage1_inference.predict_itgpt_pack_from_audio(
                        str(wav_path),
                        base_model,
                        beat_grid=grid_trim,
                        device="cpu",
                        filter_silence=False,
                    )
                mock_s48_off.assert_not_called()
                for chart_i in seen_charts:
                    self.assertIsNone(chart_i.transient_features)

                # 5. eval_raw_audio_onset extracts frame features once & passes transient.
                seen_charts.clear()
                song = eval_raw_audio_onset.SongEvalGroup(
                    song_key="pack/clicks",
                    audio_path=str(wav_path),
                    oracle_grid=grid_trim,
                    gt_bpm=120.0,
                    charts=(
                        eval_raw_audio_onset.SongEvalChart(
                            song_key="pack/clicks",
                            difficulty="challenge",
                            meter=10,
                            gt_times_sec=bt16[2:8],
                            n_gt_beats=16,
                            target_density=6.0 / 16.0,
                        ),
                    ),
                )
                with (
                    mock.patch.object(
                        beat_tracking,
                        "estimate_beats",
                        return_value=grid_trim,
                        autospec=True,
                    ),
                    mock.patch.object(
                        spectral48,
                        "extract_spectral48_frame_features",
                        wraps=spectral48.extract_spectral48_frame_features,
                        autospec=True,
                    ) as spy_frames,
                ):
                    eval_raw_audio_onset.evaluate_raw_audio_modes(
                        [song],
                        tr_model,
                        modes=("oracle", "beat_this_raw"),
                        device="cpu",
                    )
                spy_frames.assert_called_once()
                self.assertEqual(len(seen_charts), 2)
                for chart_i in seen_charts:
                    self.assertIsNotNone(chart_i.transient_features)
                    assert chart_i.transient_features is not None
                    self.assertEqual(chart_i.transient_features.shape, (14, 48, 32))

    def test_regularize_beat_grid_rescues_halftime_with_doubletime_tail(self) -> None:
        rng = np.random.default_rng(123)
        ibi_216 = 60.0 / 216.0
        base_216 = 0.25 + np.arange(200, dtype=np.float64) * ibi_216
        # First 160 beats (80 beats at 108 BPM) + last 40 beats at full 216 BPM (~14% tail).
        raw_bt = np.concatenate([base_216[:160:2], base_216[160:]])
        raw_bt = np.sort(raw_bt + rng.normal(0.0, 0.002, size=raw_bt.size))
        grid = beat_tracking.BeatGrid(
            beat_times=raw_bt,
            downbeat_times=base_216[::4],
            bpm=108.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        reg = beat_tracking.regularize_beat_grid(grid)
        self.assertAlmostEqual(reg.bpm, 216.0, places=2)

    def test_snap_beats_to_onsets_refines_drift_and_skips_medley(self) -> None:
        sr = constants.TARGET_SR
        dt = 0.005
        dur = 40.0
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        ibi_200 = 60.0 / 200.0
        beats_200 = np.arange(0.02, dur - 0.1, ibi_200, dtype=np.float64)
        # Sharp percussive peaks at exact 200.00 BPM across the full track.
        dist_200 = np.abs(
            ((env_times[:, None] - 0.02 + 0.5 * ibi_200) % ibi_200) - 0.5 * ibi_200
        )
        onset_env = 0.10 + 4.0 * np.exp(-((dist_200[:, 0] / 0.006) ** 2))
        y_dummy = np.zeros(int(dur * 100), dtype=np.float32)

        # Drifted initial grid at 200.65 BPM.
        ibi_bad = 60.0 / 200.65
        bad_beats = np.arange(0.04, dur - 0.1, ibi_bad, dtype=np.float64)
        drifted_grid = beat_tracking.BeatGrid(
            beat_times=bad_beats,
            downbeat_times=bad_beats[::4],
            bpm=200.65,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with (
            mock.patch.object(
                librosa, "load", return_value=(y_dummy, sr), autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(onset_env, env_times),
                autospec=True,
            ),
        ):
            refined = beat_tracking.snap_beats_to_onsets(drifted_grid, "song.ogg")
        self.assertAlmostEqual(refined.bpm, 200.0, delta=0.02)
        resid_ms = float(
            np.median(
                np.min(np.abs(refined.beat_times[:, None] - beats_200[None, :]), axis=1)
            )
            * 1000.0
        )
        self.assertLess(resid_ms, 5.0)

        # Two-tempo medley (140 BPM first half, 180 BPM second half) must NOT be rewritten.
        env_medley = np.full_like(env_times, 0.10)
        half_m = env_times < 20.0
        ibi_140 = 60.0 / 140.0
        ibi_180 = 60.0 / 180.0
        d1 = np.abs(
            ((env_times[half_m] - 0.1 + 0.5 * ibi_140) % ibi_140) - 0.5 * ibi_140
        )
        d2 = np.abs(
            ((env_times[~half_m] - 0.1 + 0.5 * ibi_180) % ibi_180) - 0.5 * ibi_180
        )
        env_medley[half_m] += 4.0 * np.exp(-((d1 / 0.006) ** 2))
        env_medley[~half_m] += 4.0 * np.exp(-((d2 / 0.006) ** 2))
        grid_142 = beat_tracking.BeatGrid(
            beat_times=np.arange(0.1, dur - 0.1, 60.0 / 142.0, dtype=np.float64),
            downbeat_times=np.arange(
                0.1, dur - 0.1, 4.0 * 60.0 / 142.0, dtype=np.float64
            ),
            bpm=142.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with (
            mock.patch.object(
                librosa, "load", return_value=(y_dummy, sr), autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(env_medley, env_times),
                autospec=True,
            ),
        ):
            medley_out = beat_tracking.snap_beats_to_onsets(grid_142, "medley.ogg")
        self.assertAlmostEqual(medley_out.bpm, 142.0, places=2)

    def test_snap_beats_to_onsets_halftime_double_pulse_guard(self) -> None:
        sr = constants.TARGET_SR
        dt = 0.005
        dur = 30.0
        env_times = np.arange(0.0, dur, dt, dtype=np.float64)
        y_dummy = np.zeros(int(dur * 100), dtype=np.float32)

        def _make_pulse_env(bpm: float, half_scale: float) -> np.ndarray:
            ibi = 60.0 / bpm
            d_full = np.abs(((env_times - 0.1 + 0.5 * ibi) % ibi) - 0.5 * ibi)
            d_half = np.abs(
                ((env_times - (0.1 + 0.5 * ibi) + 0.5 * ibi) % ibi) - 0.5 * ibi
            )
            return (
                0.05
                + 4.0 * np.exp(-((d_full / 0.006) ** 2))
                + 4.0 * half_scale * np.exp(-((d_half / 0.006) ** 2))
            )

        # Case A: 100 BPM grid with equal half-beat attacks doubles to 200 BPM.
        bt_100 = np.arange(0.1, dur - 0.1, 0.6, dtype=np.float64)
        g_100 = beat_tracking.BeatGrid(
            beat_times=bt_100,
            downbeat_times=bt_100[::4],
            bpm=100.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with (
            mock.patch.object(
                librosa, "load", return_value=(y_dummy, sr), autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(_make_pulse_env(100.0, 1.0), env_times),
                autospec=True,
            ),
        ):
            out_a = beat_tracking.snap_beats_to_onsets(g_100, "a.ogg")
        self.assertAlmostEqual(out_a.bpm, 200.0, places=1)
        self.assertAlmostEqual(
            float(np.median(np.diff(out_a.downbeat_times))), 1.2, places=2
        )

        # Case B: 100 BPM grid with weak half-beat attacks stays 100 BPM.
        with (
            mock.patch.object(
                librosa, "load", return_value=(y_dummy, sr), autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(_make_pulse_env(100.0, 0.35), env_times),
                autospec=True,
            ),
        ):
            out_b = beat_tracking.snap_beats_to_onsets(g_100, "b.ogg")
        self.assertAlmostEqual(out_b.bpm, 100.0, places=1)

        # Case C: 128 BPM (> 110 BPM cap) with strong 8th-note hi-hats stays 128 BPM.
        bt_128 = np.arange(0.1, dur - 0.1, 60.0 / 128.0, dtype=np.float64)
        g_128 = beat_tracking.BeatGrid(
            beat_times=bt_128,
            downbeat_times=bt_128[::4],
            bpm=128.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with (
            mock.patch.object(
                librosa, "load", return_value=(y_dummy, sr), autospec=True
            ),
            mock.patch.object(
                beat_tracking,
                "compute_attack_onset_envelope",
                return_value=(_make_pulse_env(128.0, 1.0), env_times),
                autospec=True,
            ),
        ):
            out_c = beat_tracking.snap_beats_to_onsets(g_128, "c.ogg")
        self.assertAlmostEqual(out_c.bpm, 128.0, places=1)


if __name__ == "__main__":
    unittest.main()
