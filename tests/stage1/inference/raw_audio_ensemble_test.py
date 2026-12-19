from __future__ import annotations

import types
import unittest
from unittest import mock

import librosa
import numpy as np
import torch

from stepcovnet import (
    beat_tracking,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import audio_cache, ensemble, loaders
from stepcovnet.stage1.models.baselines import itgpt as itgpt_models


class ItgptRawAudioEnsembleTest(unittest.TestCase):
    def test_onset_ensemble_blends_slots_once_and_gates_spectral48(self) -> None:
        self.assertEqual(
            stage1_inference.normalize_onset_weights(3, None), (1.0 / 3.0,) * 3
        )
        self.assertEqual(
            stage1_inference.normalize_onset_weights(2, [3.0, 1.0]), (0.75, 0.25)
        )
        for bad_n, bad_w in [
            (0, None),
            (2, [1.0]),
            (2, [-0.1, 1.0]),
            (2, [0.0, 0.0]),
            (2, [float("nan"), 1.0]),
        ]:
            with self.assertRaises(ValueError):
                stage1_inference.normalize_onset_weights(bad_n, bad_w)

        with self.assertRaises(ValueError):
            stage1_inference.load_onset_models_auto([], device="cpu")
        with self.assertRaises(ValueError):
            stage1_inference.load_onset_models_auto(["missing_ckpt.pt"], device="cpu")

        m_tr = types.SimpleNamespace(
            n_frames_per_beat=24,
            max_beats=64,
            use_transient_stream=True,
            transient_stem=types.SimpleNamespace(transient_dim=32),
        )
        m_base = types.SimpleNamespace(
            n_frames_per_beat=16,
            max_beats=48,
            use_transient_stream=False,
            transient_stem=None,
        )
        with (
            mock.patch.object(
                stage1_inference,
                "is_itgpt_checkpoint",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                loaders.itgpt_trainers,
                "load_placement_model",
                side_effect=[m_tr, m_tr, m_base],
                autospec=True,
            ),
        ):
            single = stage1_inference.load_onset_models_auto(["a.pt"], device="cpu")
            self.assertIs(single, m_tr)
            ens = stage1_inference.load_onset_models_auto(
                ["a.pt", "b.pt"], weights=[3.0, 1.0], device="cpu"
            )
        self.assertIsInstance(ens, stage1_inference.OnsetEnsembleModelWrapper)
        self.assertEqual(ens.weights, (0.75, 0.25))
        self.assertTrue(stage1_inference.needs_spectral48_transient(ens))

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
            downbeat_times=np.array([0.0, 2.0]),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = np.ones((400, 16), dtype=np.float32)
        fake_tr = np.full((8, 48, 32), 2.0, dtype=np.float32)
        calls: list[tuple[object, tuple[int, ...], bool]] = []

        def _fake_predict(model, synth_chart, **_kwargs) -> np.ndarray:
            calls.append(
                (
                    model,
                    tuple(synth_chart.beat_audio.shape),
                    synth_chart.transient_features is not None,
                )
            )
            probs = np.zeros((synth_chart.n_beats, 48), dtype=np.float32)
            if model is m_tr:
                probs[1, 0] = 0.80  # 0.75*0.80 + 0.25*0.40 = 0.70 >= 0.5
                probs[2, 0] = 0.20  # 0.75*0.20 + 0.25*0.80 = 0.35 < 0.5
            else:
                probs[1, 0] = 0.40
                probs[2, 0] = 0.80
            return probs

        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=grid,
                autospec=True,
            ) as mock_eb,
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=fake_mert,
                autospec=True,
            ) as mock_mert,
            mock.patch.object(
                audio_cache.spectral48,
                "compute_beat_synced_spectral48_features",
                return_value=fake_tr,
                autospec=True,
            ) as mock_spec,
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                side_effect=_fake_predict,
                autospec=True,
            ),
        ):
            onsets, out_grid = stage1_inference.predict_itgpt_onsets_from_audio(
                "ens_test.ogg",
                ens,
                threshold=0.5,
                device="cpu",
                filter_silence=False,
            )
            self.assertEqual(mock_eb.call_count, 1)
            self.assertEqual(mock_mert.call_count, 1)
            self.assertEqual(mock_spec.call_count, 1)
            self.assertIs(out_grid, grid)
            np.testing.assert_allclose(onsets, [0.5])
            self.assertEqual(
                calls,
                [
                    (m_tr, (8, 24, 16), True),
                    (m_base, (8, 16, 16), False),
                ],
            )

            mock_eb.reset_mock()
            mock_mert.reset_mock()
            mock_spec.reset_mock()
            pack_onsets, _ = stage1_inference.predict_itgpt_pack_from_audio(
                "ens_test.ogg",
                ens,
                difficulties=stage1_inference.DEFAULT_DIFFICULTY_PACK[:2],
                threshold=0.5,
                device="cpu",
                filter_silence=False,
            )
            self.assertEqual(mock_eb.call_count, 1)
            self.assertEqual(mock_mert.call_count, 1)
            self.assertEqual(mock_spec.call_count, 1)
            for diff_name in ("Beginner", "Easy"):
                np.testing.assert_allclose(pack_onsets[diff_name], [0.5])

    def test_cross_backbone_onset_ensemble_loads_each_suffix_once(self):
        m_mert = types.SimpleNamespace(
            n_frames_per_beat=24,
            max_beats=1024,
            use_transient_stream=False,
            mert_cache_suffix=".mert_l2_6_10_16.npy",
        )
        m_omar = types.SimpleNamespace(
            n_frames_per_beat=24,
            max_beats=1024,
            use_transient_stream=False,
            mert_cache_suffix=".omar_rq.npy",
        )
        ens = stage1_inference.OnsetEnsembleModelWrapper(
            models=(m_mert, m_omar), weights=(0.6, 0.4)
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
            downbeat_times=np.array([0.0, 2.0]),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        seen_audio_vals: list[tuple[object, float]] = []

        def _fake_load_ssl(_audio_path, *, mert_cache_suffix, **_kwargs):
            val = 7.0 if "omar" in mert_cache_suffix else 3.0
            return np.full((400, 16), val, dtype=np.float32)

        def _fake_predict(model, synth_chart, **_kwargs) -> np.ndarray:
            seen_audio_vals.append((model, float(synth_chart.beat_audio[0, 0, 0])))
            probs = np.zeros((synth_chart.n_beats, 48), dtype=np.float32)
            probs[1, 0] = 0.8
            return probs

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                side_effect=_fake_load_ssl,
                autospec=True,
            ) as mock_ssl,
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                side_effect=_fake_predict,
                autospec=True,
            ),
        ):
            onsets, _ = stage1_inference.predict_itgpt_onsets_from_audio(
                "hybrid_test.ogg",
                ens,
                threshold=0.5,
                device="cpu",
                filter_silence=False,
            )
        self.assertEqual(mock_ssl.call_count, 2)
        self.assertEqual(seen_audio_vals, [(m_mert, 3.0), (m_omar, 7.0)])
        np.testing.assert_allclose(onsets, [0.5])

    def test_centered_rms_and_attack_onset_envelope_match_librosa(self) -> None:
        """Prefix-sum RMS and torch STFT attack envelope match librosa reference."""
        sr = 22050
        t = np.arange(sr * 4, dtype=np.float32) / float(sr)
        y = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        for beat_t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            idx = int(beat_t * sr)
            y[idx : idx + 200] += 0.8 * np.exp(-np.arange(200, dtype=np.float32) / 20.0)
        rms_fast = beat_tracking.centered_rms_envelope(
            y, frame_length=2048, hop_length=512
        )
        rms_lib = librosa.feature.rms(
            y=y, frame_length=2048, hop_length=512, center=True
        )[0]
        np.testing.assert_allclose(rms_fast, rms_lib, atol=1e-5)

        env_fast, env_t = beat_tracking.compute_attack_onset_envelope(y, sr)
        rms_atk = librosa.feature.rms(
            y=y, frame_length=256, hop_length=64, center=True
        )[0]
        log_rms = np.log(rms_atk.astype(np.float64) + 1e-4)
        n_rms = int(rms_atk.size)
        pad = np.pad(log_rms, (4, 4), mode="edge")
        cs = np.concatenate([[0.0], np.cumsum(pad)])
        e_rms = np.maximum(
            0.0,
            (cs[8 : 8 + n_rms] - cs[4 : 4 + n_rms]) / 4.0
            - (cs[4 : 4 + n_rms] - cs[:n_rms]) / 4.0,
        )
        env_ref = 0.5 * (e_rms / float(np.std(e_rms)))
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=512, hop_length=128, n_mels=64, power=1.0
        )
        log_mel = np.log1p(10.0 * mel.astype(np.float64))
        e_mel = np.maximum(0.0, log_mel[:, 2:] - log_mel[:, :-2]).mean(axis=0)
        t_mel = librosa.frames_to_time(
            np.arange(1, 1 + e_mel.size), sr=sr, hop_length=128
        )
        e_mel_i = np.interp(env_t, t_mel, e_mel)
        env_ref += 0.5 * (e_mel_i / float(np.std(e_mel_i)))
        self.assertLess(float(np.mean(np.abs(env_fast - env_ref))), 1e-4)
        self.assertLess(float(np.max(np.abs(env_fast - env_ref))), 5e-3)

    def test_predict_itgpt_pack_from_audio_matches_single_preset_nn_module(
        self,
    ) -> None:
        """Batched Stage-1 nn.Module pack inference matches single-preset inference."""
        torch.manual_seed(17)
        s1_mdl = itgpt_models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=32,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
            difficulty_source="density",
            beat_aux_head=True,
        ).eval()
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
            downbeat_times=np.array([0.0, 2.0]),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = (
            np.random.default_rng(5).standard_normal((500, 16)).astype(np.float32)
        )
        presets = stage1_inference.DEFAULT_DIFFICULTY_PACK[:3]
        with mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ):
            pack_out, _ = stage1_inference.predict_itgpt_pack_from_audio(
                "pack_parity.ogg",
                s1_mdl,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                device="cpu",
                filter_silence=False,
            )
            for p in presets:
                single_out, _ = stage1_inference.predict_itgpt_onsets_from_audio(
                    "pack_parity.ogg",
                    s1_mdl,
                    beat_grid=grid,
                    target_density=p.resolve_target_density(grid.bpm),
                    meter=int(p.meter),
                    threshold=0.5,
                    device="cpu",
                    allowed_slots=p.allowed_slots,
                    filter_silence=False,
                )
                np.testing.assert_allclose(pack_out[p.name], single_out, atol=1e-6)

    def test_maybe_double_halftime_highband_backbeat_80_to_160_and_no_false_positive(
        self,
    ) -> None:
        """Slow 80 BPM grids double to 160 only when high-band (>2kHz) backbeats exist."""
        sr = 22050
        dur = 24.0
        n_samp = int(sr * dur)
        t = np.arange(n_samp, dtype=np.float32) / float(sr)
        # Case A: Kick at 80 BPM (every 0.75s), crisp 4kHz snare/hat backbeats on half-beats.
        y_backbeat = np.zeros(n_samp, dtype=np.float32)
        ibi_80 = 60.0 / 80.0
        ibi_160 = 60.0 / 160.0
        for k in range(int(dur / ibi_80)):
            i0 = int(round((k * ibi_80 + 0.1) * sr))
            if i0 + 800 < n_samp:
                tk = np.arange(800, dtype=np.float32) / float(sr)
                y_backbeat[i0 : i0 + 800] += (
                    0.9 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk / 0.02)
                )
            ih = int(round((k * ibi_80 + ibi_160 + 0.1) * sr))
            if ih + 400 < n_samp:
                th = np.arange(400, dtype=np.float32) / float(sr)
                y_backbeat[ih : ih + 400] += (
                    0.45 * np.sin(2.0 * np.pi * 4500.0 * th) * np.exp(-th / 0.006)
                )
        bt_80 = np.arange(0.1, dur - 0.5, ibi_80, dtype=np.float64)
        grid_80 = beat_tracking.BeatGrid(
            beat_times=bt_80,
            downbeat_times=bt_80[::4],
            bpm=80.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        env_bb, t_bb = beat_tracking.compute_attack_onset_envelope(y_backbeat, sr)
        doubled = beat_tracking.maybe_double_halftime_from_onset_envelope(
            grid_80, env_bb, t_bb, y=y_backbeat, sr=sr
        )
        self.assertAlmostEqual(float(doubled.bpm), 160.0, delta=0.5)

        # Case B: True 80 BPM pulses with no half-beat attacks must NOT double.
        y_slow = np.zeros(n_samp, dtype=np.float32)
        for k in range(int(dur / ibi_80)):
            i0 = int(round((k * ibi_80 + 0.1) * sr))
            if i0 + 400 < n_samp:
                th = np.arange(400, dtype=np.float32) / float(sr)
                y_slow[i0 : i0 + 400] += (
                    0.7 * np.sin(2.0 * np.pi * 3500.0 * th) * np.exp(-th / 0.008)
                )
        env_sl, t_sl = beat_tracking.compute_attack_onset_envelope(y_slow, sr)
        unchanged = beat_tracking.maybe_double_halftime_from_onset_envelope(
            grid_80, env_sl, t_sl, y=y_slow, sr=sr
        )
        self.assertAlmostEqual(float(unchanged.bpm), 80.0, delta=0.5)
        del t


if __name__ == "__main__":
    unittest.main()
