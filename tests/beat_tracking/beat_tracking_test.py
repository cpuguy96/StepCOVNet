from __future__ import annotations

import pathlib
import tempfile
import types
import unittest
import warnings
from unittest import mock

import librosa
import numpy as np
import torch

from stepcovnet import beat_tracking, generator
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import constants
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.generator import cli as generate_script
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1 import trainers as itgpt_trainers
from stepcovnet.stage1.models.baselines import itgpt as itgpt_models
from tests.beat_tracking._beat_tracking_test_helpers import (
    _tiny_selection_arrow_wrapper,
)


class BeatThisModelUnitTest(unittest.TestCase):
    def test_tiny_beat_this_forward_and_state_dict_roundtrip(self) -> None:
        for sum_head in (True, False):
            with self.subTest(sum_head=sum_head):
                model = beat_this_model.BeatThis(
                    spect_dim=32,
                    transformer_dim=32,
                    ff_mult=2,
                    n_layers=1,
                    head_dim=16,
                    stem_dim=16,
                    sum_head=sum_head,
                    partial_transformers=True,
                ).eval()
                x = torch.randn(2, 24, 32)
                with torch.inference_mode():
                    out = model(x)
                self.assertEqual(tuple(out["beat"].shape), (2, 24))
                self.assertEqual(tuple(out["downbeat"].shape), (2, 24))
                self.assertTrue(torch.isfinite(out["beat"]).all())
                self.assertTrue(torch.isfinite(out["downbeat"]).all())

        # Verify Lightning + torch.compile prefix cleaning matches strict=True load.
        model = beat_this_model.BeatThis(
            spect_dim=32,
            transformer_dim=32,
            ff_mult=2,
            n_layers=1,
            head_dim=16,
            stem_dim=16,
        )
        prefixed = {
            f"model._orig_mod.{k}": v.clone() for k, v in model.state_dict().items()
        }
        cleaned = beat_this_model._clean_state_dict(prefixed)
        model.load_state_dict(cleaned, strict=True)

    def test_log_mel_spectrogram_and_chunked_inference(self) -> None:
        spect_fn = beat_this_model.LogMelSpectrogram()
        wav = torch.randn(beat_this_model.BEAT_THIS_SR * 2, dtype=torch.float32) * 0.1
        spect = spect_fn(wav)
        self.assertEqual(spect.ndim, 2)
        self.assertEqual(spect.shape[1], 128)
        self.assertGreater(spect.shape[0], 90)
        self.assertTrue(torch.isfinite(spect).all())
        self.assertGreaterEqual(float(spect.min()), 0.0)

        # Multi-chunk split_predict_aggregate on a tiny model
        tiny_model = beat_this_model.BeatThis(
            spect_dim=32,
            transformer_dim=32,
            ff_mult=2,
            n_layers=1,
            head_dim=16,
            stem_dim=16,
        ).eval()
        fake_spect = torch.randn(100, 32)
        with torch.inference_mode():
            beat_logits, db_logits = beat_this_model.split_predict_aggregate(
                fake_spect,
                tiny_model,
                chunk_size=40,
                border_size=4,
                overlap_mode="keep_first",
            )
        self.assertEqual(tuple(beat_logits.shape), (100,))
        self.assertEqual(tuple(db_logits.shape), (100,))
        self.assertTrue(torch.isfinite(beat_logits).all())
        self.assertTrue(torch.isfinite(db_logits).all())

    def test_postprocess_minimal_peak_picking_and_downbeat_snapping(self) -> None:
        beat_logits = torch.full((200,), -5.0)
        db_logits = torch.full((200,), -5.0)
        # Beats at frames 25, 50, 75, 100 (0.5, 1.0, 1.5, 2.0 s at 50 FPS)
        # Include an adjacent tied peak at 50 & 51 to exercise deduplication.
        for f in (25, 50, 51, 75, 100):
            beat_logits[f] = 4.0
        # Downbeats slightly offset by 1 frame (should snap to nearest beat)
        db_logits[26] = 3.0
        db_logits[101] = 3.0

        beats, downbeats = beat_this_model.postprocess_minimal(
            beat_logits, db_logits, fps=50
        )
        np.testing.assert_allclose(beats, [0.5, 1.01, 1.5, 2.0], atol=1e-6)
        np.testing.assert_allclose(downbeats, [0.5, 2.0], atol=1e-6)

    def test_local_checkpoint_loading_and_waveform_prediction_offline(self) -> None:
        tiny_hparams = {
            "spect_dim": 128,
            "transformer_dim": 32,
            "ff_mult": 2,
            "n_layers": 1,
            "head_dim": 16,
            "stem_dim": 16,
            "dropout": {"frontend": 0.0, "transformer": 0.0},
            "sum_head": True,
            "partial_transformers": True,
        }
        tiny = beat_this_model.BeatThis(**tiny_hparams).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = pathlib.Path(tmpdir) / "tiny_beat_this.ckpt"
            torch.save(
                {
                    "hyper_parameters": tiny_hparams,
                    "state_dict": {
                        f"model.{k}": v for k, v in tiny.state_dict().items()
                    },
                },
                ckpt_path,
            )
            beat_this_model._load_cached_bundle.cache_clear()
            loaded = beat_this_model.load_beat_this_model(str(ckpt_path), device="cpu")
            self.assertIsInstance(loaded, beat_this_model.BeatThis)
            stereo_wav = np.zeros((22050, 2), dtype=np.float32)
            beats, downbeats = beat_this_model.predict_beats_from_waveform(
                stereo_wav,
                sr=22050,
                checkpoint_path=str(ckpt_path),
                device="cpu",
            )
            self.assertEqual(beats.ndim, 1)
            self.assertEqual(downbeats.ndim, 1)
            beat_this_model._load_cached_bundle.cache_clear()


class BeatGridTest(unittest.TestCase):
    def test_beat_grid_properties_and_validation(self) -> None:
        beats = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=np.array([0.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        self.assertEqual(grid.n_beats, 4)
        with_end = grid.beat_times_with_end
        self.assertEqual(with_end.size, 5)
        self.assertAlmostEqual(float(with_end[-1]), 2.5, places=6)
        np.testing.assert_allclose(grid.per_beat_bpm(), np.full(4, 120.0), atol=1e-3)

        with self.assertRaises(ValueError):
            beat_tracking.BeatGrid(
                beat_times=np.array([0.5]),
                downbeat_times=np.zeros(0),
                bpm=120.0,
                tracker="librosa",
            )
        with self.assertRaises(ValueError):
            beat_tracking.BeatGrid(
                beat_times=np.array([1.0, 1.0]),
                downbeat_times=np.zeros(0),
                bpm=120.0,
                tracker="librosa",
            )
        with self.assertRaises(ValueError):
            beat_tracking.BeatGrid(
                beat_times=np.array([0.5, 1.0]),
                downbeat_times=np.zeros(0),
                bpm=0.0,
                tracker="librosa",
            )


class BeatTrackerBackendsTest(unittest.TestCase):
    def test_beat_this_is_built_in(self) -> None:
        self.assertTrue(beat_tracking.beat_this_available())

    def test_estimate_beats_beat_this_mocked(self) -> None:
        with mock.patch.object(
            beat_tracking.beat_this_model,
            "predict_beats_from_audio",
            return_value=(
                np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
                np.array([0.5, 2.5], dtype=np.float64),
            ),
            autospec=True,
        ) as mock_pred:
            grid = beat_tracking.estimate_beats_beat_this("song.ogg", device="cpu")
        mock_pred.assert_called_once()
        self.assertEqual(grid.tracker, beat_tracking.TRACKER_BEAT_THIS)
        self.assertAlmostEqual(grid.bpm, 120.0, places=4)
        self.assertEqual(grid.n_beats, 4)
        self.assertEqual(grid.downbeat_times.size, 2)

    def test_estimate_beats_beat_this_too_few_beats_raises(self) -> None:
        with (
            mock.patch.object(
                beat_tracking.beat_this_model,
                "predict_beats_from_audio",
                return_value=(np.array([0.5]), np.zeros(0)),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            beat_tracking.estimate_beats_beat_this("song.ogg", device="cpu")

    def test_estimate_beats_librosa_and_auto_fallback(self) -> None:
        fake_beats = np.array([0.4, 0.8, 1.2, 1.6], dtype=np.float64)
        with (
            mock.patch.object(
                librosa,
                "load",
                return_value=(np.zeros(44100, dtype=np.float32), constants.TARGET_SR),
                autospec=True,
            ),
            mock.patch.dict(
                librosa.__dict__,
                {
                    "beat": types.SimpleNamespace(
                        beat_track=mock.create_autospec(
                            librosa.beat.beat_track,
                            return_value=(np.array([150.0]), fake_beats),
                        )
                    )
                },
            ),
            mock.patch.object(
                beat_tracking, "beat_this_available", return_value=False, autospec=True
            ),
        ):
            grid = beat_tracking.estimate_beats(
                "song.ogg", tracker=beat_tracking.TRACKER_AUTO
            )
        self.assertEqual(grid.tracker, beat_tracking.TRACKER_LIBROSA)
        self.assertAlmostEqual(grid.bpm, 150.0, places=4)
        self.assertEqual(grid.n_beats, 4)

        with self.assertRaises(ValueError):
            beat_tracking.estimate_beats("song.ogg", tracker="unknown_tracker")

    def test_snap_beats_to_onsets_aligns_constant_phase_offset(self) -> None:
        sr = constants.TARGET_SR
        # Synthetic 120 BPM kick + synth-pad waveform with exact attacks at 0.5s intervals
        true_beats = np.array(
            [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64
        )
        n = int(round(4.6 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        y = 0.10 * np.sin(2.0 * np.pi * 220.0 * t)
        for tb in true_beats:
            i0 = int(round(tb * sr))
            length = int(round(0.12 * sr))
            lt = np.arange(length, dtype=np.float64) / sr
            env = (1.0 - np.exp(-lt / 0.004)) * np.exp(-lt / 0.045)
            phase = 2.0 * np.pi * np.cumsum(50.0 + 110.0 * np.exp(-lt / 0.02)) / sr
            y[i0 : i0 + length] += 0.75 * env * np.sin(phase)
        y_f32 = y.astype(np.float32)

        # Start with a +24 ms late beat grid AND a beat near t=0 (0.015s) to verify
        # negative shifts are not blocked by Beat 0 proximity.
        late_beats = np.concatenate([[0.015], true_beats + 0.024])
        late_grid = beat_tracking.BeatGrid(
            beat_times=late_beats,
            downbeat_times=np.array([0.015, 2.024], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with mock.patch.object(
            librosa,
            "load",
            return_value=(y_f32, sr),
            autospec=True,
        ):
            snapped = beat_tracking.snap_beats_to_onsets(
                late_grid, "song.ogg", max_shift_ms=35.0, step_ms=0.5
            )
        # Beat 0 shifted slightly negative and was dropped cleanly; remaining 8 beats align within 3 ms.
        self.assertEqual(snapped.beat_times.size, true_beats.size)
        self.assertTrue(np.all(snapped.beat_times >= 0.0))
        residual_ms = float(np.mean(np.abs(snapped.beat_times - true_beats)) * 1000.0)
        self.assertLess(residual_ms, 3.0)


class ItgptRawAudioGenerationTest(unittest.TestCase):
    def test_decode_itgpt_slots_to_times(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.zeros(0),
            bpm=120.0,
            tracker="beat_this",
        )
        probs = np.zeros((3, 48), dtype=np.float32)
        probs[0, 0] = 0.9  # 0.0 + (0.5/48)*0.5
        probs[1, 24] = 0.8  # 0.5 + (24.5/48)*0.5
        times = stage1_inference.decode_itgpt_slots_to_times(probs, grid, threshold=0.5)
        self.assertEqual(times.size, 2)
        self.assertAlmostEqual(float(times[0]), (0.5 / 48.0) * 0.5, places=6)
        self.assertAlmostEqual(float(times[1]), 0.5 + (24.5 / 48.0) * 0.5, places=6)

    def test_generate_output_data_with_itgpt_mert_and_beat_this(self) -> None:
        itgpt_model = itgpt_models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            feature_dim=16,
            difficulty_source="density",
            beat_aux_head=True,
        )
        arrow_model = _tiny_selection_arrow_wrapper()
        fake_grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = np.zeros((300, 16), dtype=np.float32)
        fake_probs = np.zeros((4, 48), dtype=np.float32)
        fake_probs[:, 0] = 0.9  # 4 quarter-note onsets

        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ) as mock_est,
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=fake_mert,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.evaluation.predict_chart_slots",
                return_value=fake_probs,
                autospec=True,
            ),
        ):
            out = generator.generate_output_data(
                audio_path="song.ogg",
                song_title="ITGPT BeatThis Song",
                bpm=None,
                onset_model=itgpt_model,
                arrow_model=arrow_model,
                beat_tracker=beat_tracking.TRACKER_BEAT_THIS,
                target_density=1.5,
            )
        mock_est.assert_called_once()
        self.assertEqual(out.title, "ITGPT BeatThis Song")
        self.assertEqual(out.bpm, 120)
        self.assertIn("Challenge", out.notes)

        # Manual BPM forwards fallback_bpm into estimate_beats in single & pack paths.
        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=fake_grid,
                autospec=True,
            ) as mock_est_bpm,
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=fake_mert,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.evaluation.predict_chart_slots",
                return_value=fake_probs,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Manual BPM Song",
                bpm=135,
                onset_model=itgpt_model,
                arrow_model=arrow_model,
                beat_tracker=beat_tracking.TRACKER_AUTO,
                target_density=1.5,
            )
            self.assertEqual(mock_est_bpm.call_args.kwargs.get("fallback_bpm"), 135.0)
            mock_est_bpm.reset_mock()
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Manual BPM Pack",
                bpm=140,
                onset_model=itgpt_model,
                arrow_model=arrow_model,
                beat_tracker=beat_tracking.TRACKER_AUTO,
                all_difficulties=True,
            )
            self.assertEqual(mock_est_bpm.call_args.kwargs.get("fallback_bpm"), 140.0)

        # Narrow single-difficulty stub without fallback_bpm skips forwarding cleanly.
        def _narrow_onsets(
            _audio_path: str,
            _model: object,
            *,
            beat_tracker: str,
            snap_beats: bool,
            target_density: float,
            meter: int,
            threshold: float,
            use_mert_cache: bool,
            device: object,
        ) -> tuple[np.ndarray, beat_tracking.BeatGrid]:
            del (
                beat_tracker,
                snap_beats,
                target_density,
                meter,
                threshold,
                use_mert_cache,
                device,
            )
            return np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64), fake_grid

        with mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_from_audio",
            new=_narrow_onsets,
        ):
            out_narrow = generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Narrow Stub",
                bpm=135,
                onset_model=itgpt_model,
                arrow_model=arrow_model,
            )
        self.assertEqual(out_narrow.bpm, 135)

    def test_generate_script_cli_and_itgpt_checkpoint_detection(self) -> None:
        args = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "song.ogg",
                "--song_title",
                "Demo",
                "--output_file",
                "out.txt",
                "--beat_tracker",
                "beat_this",
                "--snap_beats",
                "--target_density",
                "2.5",
                "--threshold",
                "0.55",
            ]
        )
        self.assertEqual(args.beat_tracker, "beat_this")
        self.assertTrue(args.snap_beats)
        self.assertAlmostEqual(args.target_density, 2.5)
        self.assertAlmostEqual(args.threshold, 0.55)

        with tempfile.TemporaryDirectory() as tmpdir:
            itgpt_model = itgpt_models.build_itgpt_placement_model(
                d_model=32,
                n_heads=4,
                n_enc_layers=1,
                dropout_rate=0.0,
                max_beats=64,
                audio_feature_type="mert",
                n_frames_per_beat=24,
                feature_dim=16,
            )
            ckpt_path = pathlib.Path(tmpdir) / "itgpt.pt"
            itgpt_trainers.save_checkpoint(itgpt_model, ckpt_path)
            self.assertTrue(generate_script._is_itgpt_checkpoint(str(ckpt_path)))
            loaded = generate_script._load_onset_model_auto(
                str(ckpt_path), device=torch.device("cpu")
            )
            self.assertTrue(generator._is_itgpt_placement_model(loaded))

    def test_parabolic_sub_frame_peak_refinement(self) -> None:
        # True quadratic peak at frame 50.25 (1.005 s at 50 FPS):
        # y(k) = 5 - 4 * (k - 50.25)^2
        idx = np.arange(120, dtype=np.float64)
        beat_logits = torch.tensor(5.0 - 4.0 * (idx - 50.25) ** 2, dtype=torch.float32)
        db_logits = torch.full((120,), -5.0, dtype=torch.float32)

        raw_beats, _ = beat_this_model.postprocess_minimal(
            beat_logits, db_logits, fps=50, sub_frame=False
        )
        refined_beats, _ = beat_this_model.postprocess_minimal(
            beat_logits, db_logits, fps=50, sub_frame=True
        )
        self.assertAlmostEqual(float(raw_beats[0]), 1.000, places=5)
        self.assertAlmostEqual(float(refined_beats[0]), 1.005, places=5)

    def test_offline_auto_fallback_to_librosa_on_checkpoint_error(self) -> None:
        fake_beats = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        with (
            mock.patch.object(
                beat_tracking.beat_this_model,
                "predict_beats_from_audio",
                side_effect=beat_this_model.BeatThisCheckpointError("offline"),
                autospec=True,
            ),
            mock.patch.object(
                librosa,
                "load",
                return_value=(np.zeros(44100, dtype=np.float32), constants.TARGET_SR),
                autospec=True,
            ),
            mock.patch.dict(
                librosa.__dict__,
                {
                    "beat": types.SimpleNamespace(
                        beat_track=mock.create_autospec(
                            librosa.beat.beat_track,
                            return_value=(np.array([120.0]), fake_beats),
                        )
                    )
                },
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            grid = beat_tracking.estimate_beats(
                "song.ogg", tracker=beat_tracking.TRACKER_AUTO
            )
            self.assertEqual(grid.tracker, beat_tracking.TRACKER_LIBROSA)
            self.assertTrue(any(w.category is RuntimeWarning for w in caught))

            # Explicit tracker='beat_this' must still raise BeatThisCheckpointError.
            with self.assertRaises(beat_this_model.BeatThisCheckpointError):
                beat_tracking.estimate_beats(
                    "song.ogg", tracker=beat_tracking.TRACKER_BEAT_THIS
                )

    def test_beat_grid_phase_and_sm_export_roundtrip(self) -> None:
        # 120 BPM (0.5 s/beat), first beat at 0.25 s, first downbeat at 1.25 s
        # (includes a pickup beat before the first downbeat).
        beats = 0.25 + np.arange(16, dtype=np.float64) * 0.5
        downbeats = np.array([1.25, 3.25, 5.25, 7.25], dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=downbeats,
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        self.assertAlmostEqual(grid.anchor_time_sec, 1.25, places=6)
        self.assertAlmostEqual(grid.sm_offset_sec, -1.25, places=6)

        # Beat phases for quarter + eighth notes on the grid
        test_times = np.array([0.75, 1.25, 1.50, 1.75], dtype=np.float64)
        phases = grid.beat_phase_for_times(test_times)
        np.testing.assert_allclose(phases, [0.0, 0.0, 0.5, 0.0], atol=1e-5)

        out = generator.OutputData(
            title="Aligned Song",
            bpm=120,
            notes={
                "Challenge": [
                    ("0.75", "1000"),  # pickup beat before first downbeat
                    ("1.25", "0100"),  # downbeat
                    ("1.5", "0010"),  # 8th note
                    ("1.875", "0001"),  # 16th note
                ]
            },
            offset=grid.sm_offset_sec,
            beat_grid=grid,
        )
        sm_text = out.generate_sm_output(music_filename="song.ogg", meter=9)
        self.assertIn("#TITLE:Aligned Song;", sm_text)
        self.assertIn("#MUSIC:song.ogg;", sm_text)
        self.assertIn("#BPMS:0.000=120.000;", sm_text)

        # Round-trip through StepCOVNet's own StepMania simfile parser + TimingEngine
        parsed = simfile_parser.parse_simfile_text(sm_text)
        self.assertEqual(len(parsed.charts), 1)
        timing = simfile_parser.TimingEngine(
            simfile_parser.TimingData.from_simfile(parsed, parsed.charts[0])
        )
        notes = list(simfile_parser.iter_chart_notes(parsed.charts[0]))
        recovered_times = np.asarray(
            [timing.time_at(n.beat) for n in notes], dtype=np.float64
        )
        expected_times = np.asarray([0.75, 1.25, 1.5, 1.875], dtype=np.float64)
        np.testing.assert_allclose(recovered_times, expected_times, atol=0.005)


if __name__ == "__main__":
    unittest.main()
