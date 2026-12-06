"""Tests for Beat This! / librosa beat tracking and ITGPT-MERT audio generation."""

from __future__ import annotations

import pathlib
import queue
import sys
import tempfile
import types
import unittest
import warnings
import wave
from unittest import mock

import numpy as np
import torch

from stepcovnet import (
    beat_this_model,
    beat_tracking,
    constants,
    generator,
)
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.ddcl import spectral48
from stepcovnet.itgpt import arch_families as itgpt_arch_families
from stepcovnet.itgpt import models as itgpt_models
from stepcovnet.itgpt import trainers as itgpt_trainers
from stepcovnet.selection import config as sel_config
from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import models as sel_models


def _tiny_selection_arrow_wrapper() -> generator.SelectionArrowModelWrapper:
    exp = sel_config.SelectionExperimentConfig(
        dataset=sel_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
            context_len=8,
        ),
        model=sel_config.SelectionModelConfig(
            model_type=sel_constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_abs_pos=False,
        ),
        run=sel_config.SelectionRunConfig(),
    )
    return generator.SelectionArrowModelWrapper(
        model=sel_models.build_selection_model(exp).eval(),
        experiment=exp,
    )


_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import eval_raw_audio_onset  # noqa: E402
import generate as generate_script  # noqa: E402
import generate_ui as generate_ui_script  # noqa: E402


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
            ),
            self.assertRaises(ValueError),
        ):
            beat_tracking.estimate_beats_beat_this("song.ogg", device="cpu")

    def test_estimate_beats_librosa_and_auto_fallback(self) -> None:
        fake_beats = np.array([0.4, 0.8, 1.2, 1.6], dtype=np.float64)
        with (
            mock.patch.object(
                beat_tracking.librosa,
                "load",
                return_value=(np.zeros(44100, dtype=np.float32), constants.TARGET_SR),
            ),
            mock.patch.dict(
                beat_tracking.librosa.__dict__,
                {
                    "beat": types.SimpleNamespace(
                        beat_track=mock.Mock(
                            return_value=(np.array([150.0]), fake_beats)
                        )
                    )
                },
            ),
            mock.patch.object(beat_tracking, "beat_this_available", return_value=False),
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
            beat_tracking.librosa,
            "load",
            return_value=(y_f32, sr),
        ):
            snapped = beat_tracking.snap_beats_to_onsets(
                late_grid, "song.ogg", max_shift_ms=35.0, step_ms=0.5
            )
        # Beat 0 shifted slightly negative and was dropped cleanly; remaining 8 beats align within 3 ms.
        self.assertEqual(snapped.beat_times.size, true_beats.size)
        self.assertTrue(np.all(snapped.beat_times >= 0.0))
        residual_ms = float(np.mean(np.abs(snapped.beat_times - true_beats)) * 1000.0)
        self.assertLess(residual_ms, 3.0)
        self.assertAlmostEqual(float(snapped.downbeat_times[0]), 2.0, delta=0.003)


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
        times = beat_tracking.decode_itgpt_slots_to_times(probs, grid, threshold=0.5)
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
                beat_tracking, "estimate_beats", return_value=fake_grid
            ) as mock_est,
            mock.patch.object(
                beat_tracking,
                "_load_or_extract_mert_for_audio",
                return_value=fake_mert,
            ),
            mock.patch(
                "stepcovnet.itgpt.evaluation.predict_chart_slots",
                return_value=fake_probs,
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
            ),
            mock.patch.object(
                beat_tracking.librosa,
                "load",
                return_value=(np.zeros(44100, dtype=np.float32), constants.TARGET_SR),
            ),
            mock.patch.dict(
                beat_tracking.librosa.__dict__,
                {
                    "beat": types.SimpleNamespace(
                        beat_track=mock.Mock(
                            return_value=(np.array([120.0]), fake_beats)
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

    def test_generate_ui_advanced_options_and_sm_output(self) -> None:
        ok, vals = generate_ui_script._validate_advanced_options(
            "beat_this", "2.5", "0.55"
        )
        self.assertTrue(ok)
        self.assertEqual(vals, ("beat_this", 2.5, 0.55))

        ok_bad_tracker, _ = generate_ui_script._validate_advanced_options(
            "invalid", "2.0", "0.5"
        )
        self.assertFalse(ok_bad_tracker)
        ok_bad_density, _ = generate_ui_script._validate_advanced_options(
            "auto", "0", "0.5"
        )
        self.assertFalse(ok_bad_density)
        ok_bad_thr, _ = generate_ui_script._validate_advanced_options(
            "auto", "2.0", "1.5"
        )
        self.assertFalse(ok_bad_thr)

        # _run_generation writes .sm when output_path ends with .sm and forwards args.
        fake_out = generator.OutputData(
            title="UI SM Test",
            bpm=120,
            notes={"Challenge": [("0.5", "1000"), ("1.0", "0001")]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_sm = pathlib.Path(tmpdir) / "chart.sm"
            q: queue.Queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_onset_model_path",
                    return_value="/fake/onset.pt",
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                ),
                mock.patch.object(
                    generate_ui_script.beat_tracking,
                    "load_onset_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "load_arrow_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                ) as mock_gen,
            ):
                generate_ui_script._run_generation(
                    audio_path="/songs/demo.ogg",
                    song_title="UI SM Test",
                    bpm=None,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=str(out_sm),
                    use_post_processing=False,
                    result_queue=q,
                    beat_tracker="beat_this",
                    snap_beats=True,
                    target_density=2.5,
                    threshold=0.55,
                )
            src, success, val = q.get_nowait()
            self.assertEqual(src, "generation")
            self.assertTrue(success, msg=str(val))
            kw = mock_gen.call_args.kwargs
            self.assertEqual(kw["beat_tracker"], "beat_this")
            self.assertTrue(kw["snap_beats"])
            self.assertAlmostEqual(kw["target_density"], 2.5)
            self.assertAlmostEqual(kw["threshold"], 0.55)
            sm_written = out_sm.read_text()
            self.assertIn("#TITLE:UI SM Test;", sm_written)
            self.assertIn("#MUSIC:demo.ogg;", sm_written)

    def test_regularize_beat_grid_steady_and_variable_tempo(self) -> None:
        # 128 BPM steady song with 2 dropped beats (breakdown) and 1 spurious extra beat.
        true_ibi = 60.0 / 128.0
        true_beats = 0.5 + np.arange(32, dtype=np.float64) * true_ibi
        rng = np.random.default_rng(7)
        noisy = true_beats + rng.normal(0.0, 0.004, size=true_beats.size)
        # Drop beats 10 & 11 and inject one spurious off-beat at beat 20.5
        keep_mask = np.ones(noisy.size, dtype=bool)
        keep_mask[[10, 11]] = False
        gapped = np.sort(
            np.concatenate([noisy[keep_mask], [true_beats[20] + 0.5 * true_ibi]])
        )
        downbeats = noisy[::4]

        raw_grid = beat_tracking.BeatGrid(
            beat_times=gapped,
            downbeat_times=downbeats,
            bpm=128.4,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        reg = beat_tracking.regularize_beat_grid(raw_grid)
        self.assertAlmostEqual(reg.bpm, 128.0, places=1)
        # Exact constant spacing with zero dropped-beat drift
        self.assertLess(float(np.std(np.diff(reg.beat_times))), 1e-9)
        self.assertGreater(reg.downbeat_times.size, 0)
        # Verify exact-grid slot decoding puts quarter notes right on beat edges
        probs = np.zeros((2, 48), dtype=np.float32)
        probs[0, 0] = 0.9
        probs[0, 24] = 0.9
        exact_times = beat_tracking.decode_itgpt_slots_to_times(
            probs, reg, threshold=0.5, use_slot_centers=False
        )
        self.assertAlmostEqual(
            float(exact_times[0]), float(reg.beat_times[0]), places=6
        )
        self.assertAlmostEqual(
            float(exact_times[1]),
            float(0.5 * (reg.beat_times[0] + reg.beat_times[1])),
            places=6,
        )

        # Variable-tempo song (100 BPM -> 140 BPM halfway through) must stay untouched.
        first_half = 0.5 + np.arange(16, dtype=np.float64) * 0.6
        second_half = first_half[-1] + np.arange(1, 17, dtype=np.float64) * (
            60.0 / 140.0
        )
        var_grid = beat_tracking.BeatGrid(
            beat_times=np.concatenate([first_half, second_half]),
            downbeat_times=np.zeros(0),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        unchanged = beat_tracking.regularize_beat_grid(var_grid)
        np.testing.assert_allclose(unchanged.beat_times, var_grid.beat_times, atol=1e-9)

    def test_difficulty_preset_validation_and_defaults(self) -> None:
        self.assertEqual(
            [p.name for p in beat_tracking.DEFAULT_DIFFICULTY_PACK],
            ["Beginner", "Easy", "Medium", "Hard", "Challenge"],
        )
        self.assertEqual(
            [p.meter for p in beat_tracking.DEFAULT_DIFFICULTY_PACK],
            [2, 4, 6, 9, 11],
        )
        densities = [p.target_density for p in beat_tracking.DEFAULT_DIFFICULTY_PACK]
        self.assertEqual(densities, sorted(densities))

        # BPM-adaptive NPS lowers steps/beat at higher tempos to keep physical NPS steady.
        challenge = beat_tracking.DEFAULT_DIFFICULTY_PACK[-1]
        spb_95 = challenge.resolve_target_density(95.0)
        spb_140 = challenge.resolve_target_density(140.0)
        spb_180 = challenge.resolve_target_density(180.0)
        self.assertGreater(spb_95, spb_140)
        self.assertGreater(spb_140, spb_180)
        self.assertAlmostEqual(spb_140 * (140.0 / 60.0), 4.30, places=2)

        with self.assertRaises(ValueError):
            beat_tracking.DifficultyPreset(name="  ", meter=5, target_density=1.0)
        with self.assertRaises(ValueError):
            beat_tracking.DifficultyPreset(name="Easy", meter=0, target_density=1.0)
        with self.assertRaises(ValueError):
            beat_tracking.DifficultyPreset(name="Easy", meter=5, target_density=0.0)
        with self.assertRaises(ValueError):
            beat_tracking.DifficultyPreset(
                name="Easy", meter=5, target_density=1.0, target_nps=-1.0
            )

    def test_predict_itgpt_pack_runs_beat_and_mert_once_with_topk_fallback(
        self,
    ) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64),
            downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = np.zeros((400, 1024), dtype=np.float32)
        seen_charts: list[tuple[str, int, float]] = []

        def fake_predict_chart_slots(_model, chart, **_kwargs) -> np.ndarray:
            mean_density = float(np.sum(chart.slots)) / float(chart.slots.shape[0])
            seen_charts.append((chart.difficulty, int(chart.meter), mean_density))
            probs = np.zeros((chart.slots.shape[0], 48), dtype=np.float32)
            # Inject a noisy non-musical slot (index 5) across all charts to verify filtering!
            probs[:, 5] = 0.99
            if chart.difficulty == "Beginner":
                # All valid slots below threshold=0.5 -> exercises fallback_top_k
                probs[:, 0] = 0.2
                probs[0, 0] = 0.35
                probs[2, 0] = 0.30
            elif chart.difficulty == "Easy":
                probs[:, 0] = 0.8
            elif chart.difficulty == "Medium":
                probs[:, 0] = 0.8
                probs[:, 24] = 0.8
            elif chart.difficulty == "Hard":
                probs[:, [0, 12, 24]] = 0.85
            else:
                probs[:, [0, 12, 24, 36]] = 0.9
            return probs

        dummy_model = mock.Mock(n_frames_per_beat=24, max_beats=64)
        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid
            ) as mock_beats,
            mock.patch.object(
                beat_tracking,
                "_load_or_extract_mert_for_audio",
                return_value=fake_mert,
            ) as mock_mert,
            mock.patch.object(
                beat_tracking.itgpt_eval,
                "predict_chart_slots",
                side_effect=fake_predict_chart_slots,
            ) as mock_slots,
        ):
            onsets_by_diff, out_grid = beat_tracking.predict_itgpt_pack_from_audio(
                "/songs/demo.ogg",
                dummy_model,
                threshold=0.5,
                device="cpu",
            )

        mock_beats.assert_called_once()
        mock_mert.assert_called_once()
        self.assertEqual(mock_slots.call_count, 5)
        self.assertIs(out_grid, grid)
        self.assertEqual(
            list(onsets_by_diff.keys()),
            ["Beginner", "Easy", "Medium", "Hard", "Challenge"],
        )
        counts = [int(onsets_by_diff[d].size) for d in onsets_by_diff]
        # Beginner must be non-empty thanks to top-k fallback, noisy slot 5 excluded everywhere.
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[1], 6)  # Easy: only slot 0 on 6 beats (slot 5 ignored)
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[0], counts[-1])
        self.assertEqual([m for _, m, _ in seen_charts], [2, 4, 6, 9, 11])

        with self.assertRaises(ValueError):
            beat_tracking.predict_itgpt_pack_from_audio(
                "/songs/demo.ogg", dummy_model, difficulties=()
            )

    def test_generate_output_data_all_difficulties_itgpt_and_dense_sm_roundtrip(
        self,
    ) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64),
            downbeat_times=np.array([0.5, 2.5], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        torch.manual_seed(0)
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
        ).eval()
        arrow_model = _tiny_selection_arrow_wrapper()

        fake_pack = {
            "Beginner": np.array([0.5, 1.5], dtype=np.float64),
            "Easy": np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            "Medium": np.array([0.5, 1.0, 1.25, 1.5, 2.0, 2.5], dtype=np.float64),
            "Hard": np.array(
                [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5], dtype=np.float64
            ),
            "Challenge": np.array(
                [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75],
                dtype=np.float64,
            ),
        }

        with mock.patch.object(
            beat_tracking,
            "predict_itgpt_pack_from_audio",
            return_value=(fake_pack, grid),
        ) as mock_pack:
            out = generator.generate_output_data(
                audio_path="/songs/demo.ogg",
                song_title="Five Pack",
                onset_model=itgpt_model,
                arrow_model=arrow_model,
                all_difficulties=True,
            )

        mock_pack.assert_called_once()
        self.assertEqual(out.bpm, 120)
        self.assertEqual(
            out.meters,
            {"Beginner": 2, "Easy": 4, "Medium": 6, "Hard": 9, "Challenge": 11},
        )
        sm_text = out.generate_sm_output(music_filename="demo.ogg")
        parsed = simfile_parser.parse_simfile_text(sm_text)
        self.assertEqual(len(parsed.charts), 5)
        self.assertEqual(
            [(c.difficulty, int(c.meter)) for c in parsed.charts],
            [
                ("Beginner", 2),
                ("Easy", 4),
                ("Medium", 6),
                ("Hard", 9),
                ("Challenge", 11),
            ],
        )
        for chart in parsed.charts:
            self.assertGreater(len(list(simfile_parser.iter_chart_notes(chart))), 0)

    def test_cli_and_ui_forward_all_difficulties_flag(self) -> None:
        fake_out = generator.OutputData(
            title="Pack CLI",
            bpm=128,
            notes={
                "Beginner": [("0.5", "1000")],
                "Challenge": [("0.5", "1000"), ("1.0", "0001")],
            },
            meters={"Beginner": 2, "Challenge": 11},
        )
        # CLI defaults snap_beats=True and supports --no-snap_beats opt-out.
        default_args = generate_script.PARSER.parse_args(
            ["--audio_path", "a.ogg", "--song_title", "T", "--output_file", "o.sm"]
        )
        self.assertTrue(default_args.snap_beats)
        nosnap_args = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "a.ogg",
                "--song_title",
                "T",
                "--output_file",
                "o.sm",
                "--no-snap_beats",
            ]
        )
        self.assertFalse(nosnap_args.snap_beats)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_sm = pathlib.Path(tmpdir) / "pack.sm"
            with (
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_onset_model_path",
                    return_value="/fake/onset.pt",
                ),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                ),
                mock.patch.object(
                    generate_script, "_load_onset_model_auto", return_value=mock.Mock()
                ),
                mock.patch.object(
                    generate_script.generator,
                    "load_arrow_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                ) as mock_gen,
            ):
                generate_script.main(
                    [
                        "--audio_path",
                        "/songs/demo.ogg",
                        "--song_title",
                        "Pack CLI",
                        "--output_file",
                        str(out_sm),
                        "--all_difficulties",
                        "--device",
                        "cpu",
                    ]
                )
            self.assertTrue(mock_gen.call_args.kwargs["all_difficulties"])
            self.assertTrue(mock_gen.call_args.kwargs["snap_beats"])
            parsed = simfile_parser.parse_simfile_text(out_sm.read_text())
            self.assertEqual(
                [(c.difficulty, int(c.meter)) for c in parsed.charts],
                [("Beginner", 2), ("Challenge", 11)],
            )

            # UI _run_generation forwarding (defaults snap_beats=True)
            q: queue.Queue = queue.Queue()
            out_ui_sm = pathlib.Path(tmpdir) / "ui_pack.sm"
            with (
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_onset_model_path",
                    return_value="/fake/onset.pt",
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                ),
                mock.patch.object(
                    generate_ui_script.beat_tracking,
                    "load_onset_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "load_arrow_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                ) as mock_ui_gen,
            ):
                generate_ui_script._run_generation(
                    audio_path="/songs/demo.ogg",
                    song_title="Pack UI",
                    bpm=None,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=str(out_ui_sm),
                    use_post_processing=False,
                    result_queue=q,
                    all_difficulties=True,
                )
            src, ok, val = q.get_nowait()
            self.assertEqual(src, "generation")
            self.assertTrue(ok, msg=str(val))
            self.assertTrue(mock_ui_gen.call_args.kwargs["all_difficulties"])
            self.assertTrue(mock_ui_gen.call_args.kwargs["snap_beats"])

    def test_integer_bpm_lock_and_variable_tempo_sm_roundtrip(self) -> None:
        # 1. Near-integer steady tempo (139.985 BPM) locks cleanly to exact 140.000 BPM.
        ibi_near = 60.0 / 139.985
        near_beats = 0.5 + np.arange(80, dtype=np.float64) * ibi_near
        near_grid = beat_tracking.BeatGrid(
            beat_times=near_beats,
            downbeat_times=near_beats[::4],
            bpm=139.985,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        locked = beat_tracking.regularize_beat_grid(near_grid)
        self.assertAlmostEqual(locked.bpm, 140.0, places=6)

        # Genuinely fractional tempo (128.35 BPM) must NOT snap to 128.0.
        frac_beats = 0.5 + np.arange(80, dtype=np.float64) * (60.0 / 128.35)
        frac_grid = beat_tracking.BeatGrid(
            beat_times=frac_beats,
            downbeat_times=frac_beats[::4],
            bpm=128.35,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        kept_frac = beat_tracking.regularize_beat_grid(frac_grid)
        self.assertAlmostEqual(kept_frac.bpm, 128.35, places=2)

        # 2. Variable-tempo song (100 BPM for 16 beats -> 140 BPM for 16 beats)
        # with pickup beats before first downbeat round-trips through StepMania parser.
        first_half = 0.5 + np.arange(16, dtype=np.float64) * (60.0 / 100.0)
        second_half = first_half[-1] + np.arange(1, 17, dtype=np.float64) * (
            60.0 / 140.0
        )
        var_beats = np.concatenate([first_half, second_half])
        var_grid = beat_tracking.BeatGrid(
            beat_times=var_beats,
            downbeat_times=np.array([var_beats[2], var_beats[18]], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        note_times = np.array(
            [
                var_beats[0],
                var_beats[2],
                var_beats[10],
                var_beats[16],
                var_beats[24],
                var_beats[30],
            ],
            dtype=np.float64,
        )
        out = generator.OutputData(
            title="Tempo Change Song",
            bpm=120,
            notes={"Challenge": [(str(t), "1000") for t in note_times]},
            offset=var_grid.sm_offset_sec,
            beat_grid=var_grid,
        )
        sm_text = out.generate_sm_output(music_filename="var.ogg", meter=10)
        parsed = simfile_parser.parse_simfile_text(sm_text)
        timing_data = simfile_parser.TimingData.from_simfile(parsed, parsed.charts[0])
        # Exactly 2 clean constant-BPM plateaus (100 BPM and 140 BPM), no jitter!
        self.assertEqual(len(timing_data.bpms), 2)
        self.assertAlmostEqual(timing_data.bpms[0].value, 100.0, places=1)
        self.assertAlmostEqual(timing_data.bpms[1].value, 140.0, places=1)
        engine = simfile_parser.TimingEngine(timing_data)
        recovered = np.asarray(
            [
                engine.time_at(n.beat)
                for n in simfile_parser.iter_chart_notes(parsed.charts[0])
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(recovered, note_times, atol=0.005)

    def test_eval_raw_audio_onset_modes(self) -> None:
        beats = 0.5 + np.arange(8, dtype=np.float64) * 0.5
        oracle_grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=beats[::4],
            bpm=120.0,
            tracker="oracle",
        )
        song = eval_raw_audio_onset.SongEvalGroup(
            song_key="pack/demo",
            audio_path="/songs/demo.ogg",
            oracle_grid=oracle_grid,
            gt_bpm=120.0,
            charts=(
                eval_raw_audio_onset.SongEvalChart(
                    song_key="pack/demo",
                    difficulty="challenge",
                    meter=10,
                    gt_times_sec=beats[:6],
                    n_gt_beats=8,
                    target_density=6.0 / 8.0,
                ),
            ),
        )
        # Raw Beat This! sits +25 ms late; snap pulls it right onto GT beats!
        raw_late_grid = beat_tracking.BeatGrid(
            beat_times=beats + 0.025,
            downbeat_times=beats[::4] + 0.025,
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        fake_mert = np.zeros((600, 16), dtype=np.float32)

        def fake_predict(_model, chart, **_kwargs) -> np.ndarray:
            probs = np.zeros((chart.slots.shape[0], 48), dtype=np.float32)
            probs[:6, 0] = 0.9
            return probs

        dummy_model = mock.Mock(n_frames_per_beat=24, max_beats=64)
        with (
            mock.patch.object(
                beat_tracking,
                "_load_or_extract_mert_for_audio",
                return_value=fake_mert,
            ) as mock_mert,
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=raw_late_grid,
            ) as mock_est,
            mock.patch.object(
                beat_tracking,
                "snap_beats_to_onsets",
                return_value=oracle_grid,
            ),
            mock.patch.object(
                beat_tracking.itgpt_eval,
                "predict_chart_slots",
                side_effect=fake_predict,
            ),
        ):
            report = eval_raw_audio_onset.evaluate_raw_audio_modes(
                [song],
                dummy_model,
                modes=("oracle", "beat_this_raw", "beat_this_full"),
                device="cpu",
            )

        # MERT loaded once and Beat This! neural inference cached across raw/full!
        mock_mert.assert_called_once()
        mock_est.assert_called_once()
        self.assertAlmostEqual(report["modes"]["oracle"]["ev_f1_20ms"], 1.0, places=4)
        self.assertAlmostEqual(
            report["modes"]["beat_this_raw"]["ev_f1_20ms"], 0.0, places=4
        )
        self.assertAlmostEqual(
            report["modes"]["beat_this_raw"]["ev_f1_50ms"], 1.0, places=4
        )
        self.assertAlmostEqual(
            report["modes"]["beat_this_full"]["ev_f1_20ms"], 1.0, places=4
        )

    def test_estimate_sample_preview_finds_chorus_and_snaps_to_downbeat(self) -> None:
        sr = constants.TARGET_SR
        duration = 60.0
        n_samples = int(duration * sr)
        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        # Quiet intro/outro with a loud percussive chorus from 22.0s to 40.0s.
        y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        chorus_mask = (t >= 22.0) & (t <= 40.0)
        # Rhythmic bursts every 0.5s (120 BPM) inside the chorus.
        pulse = 0.5 + 0.5 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.0 * t))
        y[chorus_mask] = (
            0.8 * pulse[chorus_mask] * np.sin(2.0 * np.pi * 440.0 * t[chorus_mask])
        ).astype(np.float32)

        beats = np.arange(0.0, 60.0, 0.5, dtype=np.float64)
        downbeats = beats[::4]  # 0.0, 2.0, 4.0, ..., 22.0, 24.0, ...
        grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=downbeats,
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )

        with mock.patch.object(
            beat_tracking.librosa,
            "load",
            return_value=(y, sr),
            autospec=True,
        ):
            start_sec, length_sec = beat_tracking.estimate_sample_preview(
                "synthetic.ogg", beat_grid=grid, sample_length_sec=15.0
            )

        self.assertEqual(length_sec, 15.0)
        self.assertGreaterEqual(start_sec, 20.0)
        self.assertLessEqual(start_sec, 26.0)
        # Snapped cleanly onto an exact 2.0-second downbeat.
        self.assertAlmostEqual(start_sec % 2.0, 0.0, places=3)

        # Short clip (< 15s) starts at 0.0 and clamps sample length to duration.
        short_y = y[: int(8.0 * sr)]
        with mock.patch.object(
            beat_tracking.librosa,
            "load",
            return_value=(short_y, sr),
            autospec=True,
        ):
            short_start, short_len = beat_tracking.estimate_sample_preview(
                "short.ogg", sample_length_sec=15.0
            )
        self.assertEqual(short_start, 0.0)
        self.assertAlmostEqual(short_len, 8.0, places=2)

    def test_export_stepmania_song_folder_and_sanitize(self) -> None:
        self.assertEqual(
            generator.sanitize_song_folder_name('My: Song/Title*?"<>|... '),
            "My_ Song_Title_",
        )
        self.assertEqual(
            generator.sanitize_song_folder_name("   ...  ", fallback="fallback_name"),
            "fallback_name",
        )

        beats = np.arange(0.5, 16.5, 0.5, dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=beats[::4],
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        out = generator.OutputData(
            title="Test: Song!",
            bpm=120,
            notes={
                "Easy": [("0.5", "1000"), ("1.5", "0001")],
                "Challenge": [("0.5", "1000"), ("1.0", "0100"), ("1.5", "0001")],
            },
            offset=grid.sm_offset_sec,
            beat_grid=grid,
            meters={"Easy": 4, "Challenge": 11},
            sample_start=24.0,
            sample_length=15.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            src_audio = tmp / "track.ogg"
            src_audio.write_bytes(b"fake-ogg-payload")
            pack_dir = tmp / "Songs" / "StepCOVNet"

            exported = generator.export_stepmania_song_folder(
                out,
                audio_path=src_audio,
                output_dir=pack_dir,
            )

            self.assertEqual(exported.song_dir, pack_dir / "Test_ Song!")
            self.assertTrue(exported.sm_path.is_file())
            self.assertTrue(exported.audio_path.is_file())
            self.assertEqual(exported.audio_path.read_bytes(), b"fake-ogg-payload")

            sm_text = exported.sm_path.read_text(encoding="utf-8")
            self.assertIn("#MUSIC:track.ogg;", sm_text)
            self.assertIn("#SAMPLESTART:24.000;", sm_text)
            self.assertIn("#SAMPLELENGTH:15.000;", sm_text)

            parsed = simfile_parser.parse_simfile_text(sm_text)
            self.assertEqual(len(parsed.charts), 2)
            self.assertEqual(
                [c.difficulty for c in parsed.charts], ["Easy", "Challenge"]
            )

            # Re-exporting when source audio already lives inside song_dir works cleanly.
            exported_same = generator.export_stepmania_song_folder(
                out,
                audio_path=exported.audio_path,
                output_dir=pack_dir,
            )
            self.assertEqual(exported_same.audio_path, exported.audio_path)

    def test_cli_output_dir_mert_cache_and_ui_song_folder_export(self) -> None:
        # CLI defaults mert_cache=True and allows --no-mert_cache + --output_dir alone.
        args_default = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "song.ogg",
                "--song_title",
                "My Song",
                "--output_dir",
                "out_pack",
            ]
        )
        self.assertTrue(args_default.mert_cache)
        self.assertIsNone(args_default.output_file)
        self.assertEqual(args_default.output_dir, "out_pack")

        args_nocache = generate_script.PARSER.parse_args(
            [
                "--audio_path",
                "song.ogg",
                "--song_title",
                "My Song",
                "--output_dir",
                "out_pack",
                "--no-mert_cache",
            ]
        )
        self.assertFalse(args_nocache.mert_cache)

        dummy_out = generator.OutputData(
            title="CLI Song",
            bpm=120,
            notes={"Challenge": [("0.5", "1000"), ("1.0", "0001")]},
            sample_start=12.0,
            sample_length=15.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            audio = tmp / "song.ogg"
            audio.write_bytes(b"audio-bytes")
            pack_dir = tmp / "pack"

            # CLI --output_dir exports playable folder and forwards use_mert_cache.
            with (
                mock.patch.object(generate_script.wsl_gpu, "guard_pytorch_gpu_job"),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_onset_model_path",
                    return_value=str(tmp / "onset.pt"),
                ),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value=str(tmp / "arrow.pt"),
                ),
                mock.patch.object(
                    generate_script,
                    "_load_onset_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_script.generator,
                    "load_arrow_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_script.generator,
                    "generate_output_data",
                    return_value=dummy_out,
                ) as mock_gen,
            ):
                generate_script.main(
                    [
                        "--audio_path",
                        str(audio),
                        "--song_title",
                        "CLI Song",
                        "--output_dir",
                        str(pack_dir),
                        "--no-mert_cache",
                    ]
                )
            self.assertFalse(mock_gen.call_args.kwargs["use_mert_cache"])
            self.assertTrue((pack_dir / "CLI Song" / "CLI Song.sm").is_file())
            self.assertTrue((pack_dir / "CLI Song" / "song.ogg").is_file())

            # GUI _run_generation with export_song_folder=True creates playable folder.
            ui_pack = tmp / "ui_pack"
            ui_pack.mkdir()
            result_q: queue.Queue = queue.Queue()
            with (
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_onset_model_path",
                    return_value=str(tmp / "onset.pt"),
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value=str(tmp / "arrow.pt"),
                ),
                mock.patch.object(
                    generate_ui_script.beat_tracking,
                    "is_itgpt_checkpoint",
                    return_value=True,
                ),
                mock.patch.object(
                    generate_ui_script.beat_tracking,
                    "load_onset_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "load_arrow_model_auto",
                    return_value=mock.Mock(),
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "generate_output_data",
                    return_value=dummy_out,
                ),
            ):
                generate_ui_script._run_generation(
                    audio_path=str(audio),
                    song_title="CLI Song",
                    bpm=None,
                    onset_model_path=None,
                    arrow_model_path=None,
                    output_path=str(ui_pack / "ignored_name.sm"),
                    use_post_processing=False,
                    result_queue=result_q,
                    all_difficulties=True,
                    export_song_folder=True,
                )
            src, ok, val = result_q.get_nowait()
            self.assertEqual((src, ok), ("generation", True))
            self.assertEqual(pathlib.Path(val), ui_pack / "CLI Song")
            self.assertTrue((ui_pack / "CLI Song" / "CLI Song.sm").is_file())
            self.assertTrue((ui_pack / "CLI Song" / "song.ogg").is_file())

    def test_piecewise_regularize_and_per_section_snap_for_medley(self) -> None:
        # 1. Noisy 2-section medley: 120 BPM (24 beats, 1 dropped) -> 160 BPM (24 beats).
        rng = np.random.default_rng(42)
        sec1_true = 0.5 + np.arange(24, dtype=np.float64) * 0.5
        sec2_true = sec1_true[-1] + 0.375 + np.arange(24, dtype=np.float64) * 0.375
        sec1_noisy = np.delete(sec1_true + rng.normal(0.0, 0.008, 24), 10)
        sec2_noisy = sec2_true + rng.normal(0.0, 0.008, 24)
        raw_medley = beat_tracking.BeatGrid(
            beat_times=np.concatenate([sec1_noisy, sec2_noisy]),
            downbeat_times=np.concatenate([sec1_true[::4], sec2_true[::4]]),
            bpm=138.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        reg = beat_tracking.regularize_beat_grid(raw_medley)
        segs, _ = reg.sm_bpm_segments()
        self.assertLessEqual(len(segs), 3)
        seg_bpms = [bpm for _, bpm in segs]
        self.assertTrue(any(abs(b - 120.0) < 0.6 for b in seg_bpms))
        self.assertTrue(any(abs(b - 160.0) < 0.6 for b in seg_bpms))

        # 2. Opposite phase errors across medley sections: sec1 +20ms late, sec2 -18ms early.
        sr = constants.TARGET_SR
        duration = float(sec2_true[-1]) + 1.5
        y = np.zeros(int(duration * sr), dtype=np.float32)
        true_all = np.concatenate([sec1_true, sec2_true])
        burst = np.exp(-np.arange(256, dtype=np.float32) / 40.0) * np.sin(
            2.0 * np.pi * 1000.0 * np.arange(256, dtype=np.float32) / float(sr)
        )
        for t in true_all:
            idx = int(round(float(t) * sr))
            end = min(y.size, idx + burst.size)
            y[idx:end] += burst[: end - idx]

        biased_grid = beat_tracking.BeatGrid(
            beat_times=np.concatenate([sec1_true + 0.020, sec2_true - 0.018]),
            downbeat_times=np.concatenate(
                [sec1_true[::4] + 0.020, sec2_true[::4] - 0.018]
            ),
            bpm=140.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        with mock.patch.object(
            beat_tracking.librosa,
            "load",
            return_value=(y, sr),
            autospec=True,
        ):
            snapped = beat_tracking.snap_beats_to_onsets(
                biased_grid, "medley.ogg", per_section=True
            )

        self.assertEqual(snapped.beat_times.size, true_all.size)
        err_sec1 = np.abs(snapped.beat_times[:24] - sec1_true)
        err_sec2 = np.abs(snapped.beat_times[24:] - sec2_true)
        self.assertLess(float(np.median(err_sec1)), 0.004)
        self.assertLess(float(np.median(err_sec2)), 0.004)

    def test_octave_aware_regularize_unifies_flickers_and_folds_double_time(
        self,
    ) -> None:
        rng = np.random.default_rng(123)
        # 1. Constant 210 BPM track where tracker flickers 105 -> 420 -> 210 BPM.
        ibi_210 = 60.0 / 210.0
        base_210 = 0.4 + np.arange(160, dtype=np.float64) * ibi_210
        part_half = base_210[:80:2]  # 105 BPM (0.5x)
        part_double = 0.4 + np.arange(160, 200, dtype=np.float64) * (0.5 * ibi_210)
        part_full = base_210[100:160]  # 210 BPM (1x)
        raw_flicker = np.sort(
            np.concatenate([part_half, part_double, part_full])
            + rng.normal(
                0.0, 0.003, size=part_half.size + part_double.size + part_full.size
            )
        )
        flicker_grid = beat_tracking.BeatGrid(
            beat_times=raw_flicker,
            downbeat_times=base_210[::4],
            bpm=140.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        unified = beat_tracking.regularize_beat_grid(flicker_grid)
        segs, _ = unified.sm_bpm_segments()
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(unified.bpm, 210.0, places=2)
        # Every beat sits within 5ms of the true 210 BPM lattice (exact parity!).
        dists = [float(np.min(np.abs(base_210 - t))) for t in unified.beat_times[:120]]
        self.assertLess(float(np.median(dists)), 0.005)

        # 2. Genuine medley (186 BPM -> 422 BPM double-time of 211 BPM) must NOT
        # collapse to 1 BPM, and must fold the 422 BPM section down to ~211 BPM.
        sec1 = 0.5 + np.arange(40, dtype=np.float64) * (60.0 / 186.0)
        sec2_211 = sec1[-1] + 0.3 + np.arange(32, dtype=np.float64) * (60.0 / 211.0)
        sec2_422 = sec1[-1] + 0.3 + np.arange(64, dtype=np.float64) * (60.0 / 422.0)
        medley_grid = beat_tracking.BeatGrid(
            beat_times=np.concatenate([sec1, sec2_422]),
            downbeat_times=np.concatenate([sec1[::4], sec2_211[::4]]),
            bpm=280.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        reg_medley = beat_tracking.regularize_beat_grid(medley_grid)
        m_segs, _ = reg_medley.sm_bpm_segments()
        self.assertGreaterEqual(len(m_segs), 2)
        seg_bpms = [bpm for _, bpm in m_segs]
        self.assertTrue(any(abs(b - 186.0) < 0.6 for b in seg_bpms))
        self.assertTrue(any(abs(b - 211.0) < 0.6 for b in seg_bpms))
        self.assertTrue(all(b <= 255.0 for b in seg_bpms))

    def test_downbeat_bar_phase_alignment_and_octave_folded_medley(self) -> None:
        # 1. Octave-folded medley: 186 BPM with mid-section 93 BPM (0.5x) dip ->
        #    211/422 BPM mixed-octave section must stay 2 clean sections (~186 & ~211).
        rng = np.random.default_rng(77)
        ibi1 = 60.0 / 186.0
        s1_full = 0.5 + np.arange(80, dtype=np.float64) * ibi1
        s1_raw = np.concatenate([s1_full[:40], s1_full[40:60:2], s1_full[60:]])
        ibi2 = 60.0 / 211.0
        s2_start = float(s1_full[-1]) + ibi2
        s2_base = s2_start + np.arange(60, dtype=np.float64) * ibi2
        s2_dbl = s2_start + np.arange(40, 100, dtype=np.float64) * (0.5 * ibi2)
        s2_raw = np.sort(np.concatenate([s2_base[:20], s2_dbl, s2_base[50:]]))
        medley_bt = np.sort(
            np.concatenate([s1_raw, s2_raw])
            + rng.normal(0.0, 0.003, size=s1_raw.size + s2_raw.size)
        )
        medley_db = np.concatenate([s1_full[::4], s2_base[::4]])
        grid = beat_tracking.BeatGrid(
            beat_times=medley_bt,
            downbeat_times=medley_db,
            bpm=186.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        reg = beat_tracking.regularize_beat_grid(grid)
        segs, _ = reg.sm_bpm_segments()
        seg_bpms = [b for _, b in segs]
        self.assertTrue(any(abs(b - 186.0) < 0.5 for b in seg_bpms))
        self.assertTrue(any(abs(b - 211.0) < 0.6 for b in seg_bpms))
        self.assertTrue(all(b <= 255.0 for b in seg_bpms))

        # 2. Anti-phantom-sublattice guard: noisy single-octave 124 BPM grid with
        #    zero 248 BPM intervals must NOT double into 248 BPM.
        ibi124 = 60.0 / 124.0
        noisy124 = 0.3 + np.arange(64, dtype=np.float64) * ibi124
        noisy124 = noisy124 + rng.normal(0.0, 0.022, size=noisy124.size)
        noisy124 = np.sort(noisy124)
        g124 = beat_tracking.BeatGrid(
            beat_times=noisy124,
            downbeat_times=np.zeros(0, dtype=np.float64),
            bpm=124.0,
            tracker=beat_tracking.TRACKER_LIBROSA,
        )
        reg124 = beat_tracking.regularize_beat_grid(g124)
        self.assertLess(reg124.bpm, 150.0)

        # 3. Downbeat bar-phase alignment:
        #    (a) db0_idx in 1..3 trims leading beats so beat 0 is a downbeat.
        bt16 = 0.2 + np.arange(16, dtype=np.float64) * 0.5
        bm16 = np.arange(16 * 24 * 4, dtype=np.float32).reshape(16, 24, 4)
        g_lead2 = beat_tracking.BeatGrid(
            beat_times=bt16,
            downbeat_times=bt16[2::4],
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        a_bm, a_grid, min_t = beat_tracking._align_inputs_to_downbeat_phase(
            bm16, g_lead2
        )
        self.assertEqual(a_bm.shape[0], 14)
        self.assertAlmostEqual(float(a_grid.beat_times[0]), float(bt16[2]), places=6)
        self.assertIsNone(min_t)

        #    (b) db0_idx >= 4 (e.g. idx=5) left-pads 3 zero beats without dropping audio.
        g_deep = beat_tracking.BeatGrid(
            beat_times=bt16,
            downbeat_times=bt16[5::4],
            bpm=120.0,
            tracker=beat_tracking.TRACKER_BEAT_THIS,
        )
        p_bm, p_grid, p_min_t = beat_tracking._align_inputs_to_downbeat_phase(
            bm16, g_deep
        )
        self.assertEqual(p_bm.shape[0], 19)
        self.assertEqual(float(np.abs(p_bm[:3]).sum()), 0.0)
        self.assertIsNotNone(p_min_t)
        db0_new_idx = int(np.argmin(np.abs(p_grid.beat_times - bt16[5])))
        self.assertEqual(db0_new_idx % 4, 0)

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
            dummy_model = mock.Mock(n_frames_per_beat=24, max_beats=64)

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
                mock.patch.object(beat_tracking, "estimate_beats", return_value=grid),
                mock.patch.object(
                    beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=np.ones((900, 16), dtype=np.float32),
                ),
                mock.patch.object(
                    beat_tracking.itgpt_eval,
                    "predict_chart_slots",
                    side_effect=_fake_slots,
                ),
            ):
                gated, _ = beat_tracking.predict_itgpt_pack_from_audio(
                    str(wav_path), dummy_model, device="cpu", filter_silence=True
                )
                ungated, _ = beat_tracking.predict_itgpt_pack_from_audio(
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
        self.assertFalse(beat_tracking._needs_spectral48_transient(base_m))
        self.assertTrue(beat_tracking._needs_spectral48_transient(tr_m))
        self.assertFalse(
            beat_tracking._needs_spectral48_transient(
                mock.Mock(n_frames_per_beat=24, max_beats=64)
            )
        )
        self.assertTrue(
            beat_tracking._needs_spectral48_transient(
                types.SimpleNamespace(use_transient_stream=True, transient_stem=None)
            )
        )
        self.assertFalse(
            beat_tracking._needs_spectral48_transient(
                types.SimpleNamespace(
                    use_transient_stream=True,
                    transient_stem=types.SimpleNamespace(transient_dim=16),
                )
            )
        )
        self.assertTrue(
            beat_tracking._needs_spectral48_transient(
                types.SimpleNamespace(models=(base_m, tr_m))
            )
        )
        self.assertFalse(
            beat_tracking._needs_spectral48_transient(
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
                    beat_tracking,
                    "_load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                ),
                mock.patch.object(
                    beat_tracking.itgpt_eval,
                    "predict_chart_slots",
                    side_effect=_capture_slots,
                ),
            ):
                # 1. Single-chart trim case (db0_idx=2 -> 14 beats).
                beat_tracking.predict_itgpt_onsets_from_audio(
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
                beat_tracking.predict_itgpt_onsets_from_audio(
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
                ) as spy_s48:
                    beat_tracking.predict_itgpt_pack_from_audio(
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
                ) as mock_s48_off:
                    beat_tracking.predict_itgpt_onsets_from_audio(
                        str(wav_path),
                        base_model,
                        beat_grid=grid_trim,
                        device="cpu",
                        filter_silence=False,
                    )
                    beat_tracking.predict_itgpt_pack_from_audio(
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
                    ),
                    mock.patch.object(
                        spectral48,
                        "extract_spectral48_frame_features",
                        wraps=spectral48.extract_spectral48_frame_features,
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
                beat_tracking.librosa, "load", return_value=(y_dummy, sr)
            ),
            mock.patch.object(
                beat_tracking,
                "_compute_attack_onset_envelope",
                return_value=(onset_env, env_times),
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
                beat_tracking.librosa, "load", return_value=(y_dummy, sr)
            ),
            mock.patch.object(
                beat_tracking,
                "_compute_attack_onset_envelope",
                return_value=(env_medley, env_times),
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
                beat_tracking.librosa, "load", return_value=(y_dummy, sr)
            ),
            mock.patch.object(
                beat_tracking,
                "_compute_attack_onset_envelope",
                return_value=(_make_pulse_env(100.0, 1.0), env_times),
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
                beat_tracking.librosa, "load", return_value=(y_dummy, sr)
            ),
            mock.patch.object(
                beat_tracking,
                "_compute_attack_onset_envelope",
                return_value=(_make_pulse_env(100.0, 0.35), env_times),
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
                beat_tracking.librosa, "load", return_value=(y_dummy, sr)
            ),
            mock.patch.object(
                beat_tracking,
                "_compute_attack_onset_envelope",
                return_value=(_make_pulse_env(128.0, 1.0), env_times),
            ),
        ):
            out_c = beat_tracking.snap_beats_to_onsets(g_128, "c.ogg")
        self.assertAlmostEqual(out_c.bpm, 128.0, places=1)

    def test_onset_ensemble_blends_slots_once_and_gates_spectral48(self) -> None:
        self.assertEqual(
            beat_tracking.normalize_onset_weights(3, None), (1.0 / 3.0,) * 3
        )
        self.assertEqual(
            beat_tracking.normalize_onset_weights(2, [3.0, 1.0]), (0.75, 0.25)
        )
        for bad_n, bad_w in [
            (0, None),
            (2, [1.0]),
            (2, [-0.1, 1.0]),
            (2, [0.0, 0.0]),
            (2, [float("nan"), 1.0]),
        ]:
            with self.assertRaises(ValueError):
                beat_tracking.normalize_onset_weights(bad_n, bad_w)

        with self.assertRaises(ValueError):
            beat_tracking.load_onset_models_auto([], device="cpu")
        with self.assertRaises(ValueError):
            beat_tracking.load_onset_models_auto(["missing_ckpt.pt"], device="cpu")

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
            mock.patch.object(beat_tracking, "is_itgpt_checkpoint", return_value=True),
            mock.patch.object(
                beat_tracking.itgpt_trainers,
                "load_placement_model",
                side_effect=[m_tr, m_tr, m_base],
            ),
        ):
            single = beat_tracking.load_onset_models_auto(["a.pt"], device="cpu")
            self.assertIs(single, m_tr)
            ens = beat_tracking.load_onset_models_auto(
                ["a.pt", "b.pt"], weights=[3.0, 1.0], device="cpu"
            )
        self.assertIsInstance(ens, beat_tracking.OnsetEnsembleModelWrapper)
        self.assertEqual(ens.weights, (0.75, 0.25))
        self.assertTrue(beat_tracking._needs_spectral48_transient(ens))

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
                beat_tracking, "estimate_beats", return_value=grid
            ) as mock_eb,
            mock.patch.object(
                beat_tracking,
                "_load_or_extract_mert_for_audio",
                return_value=fake_mert,
            ) as mock_mert,
            mock.patch.object(
                beat_tracking.spectral48,
                "compute_beat_synced_spectral48_features",
                return_value=fake_tr,
            ) as mock_spec,
            mock.patch.object(
                beat_tracking.itgpt_eval,
                "predict_chart_slots",
                side_effect=_fake_predict,
            ),
        ):
            onsets, out_grid = beat_tracking.predict_itgpt_onsets_from_audio(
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
            pack_onsets, _ = beat_tracking.predict_itgpt_pack_from_audio(
                "ens_test.ogg",
                ens,
                difficulties=beat_tracking.DEFAULT_DIFFICULTY_PACK[:2],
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
        m_mert = mock.Mock(
            n_frames_per_beat=24,
            max_beats=1024,
            use_transient_stream=False,
            mert_cache_suffix=".mert_l2_6_10_16.npy",
        )
        m_omar = mock.Mock(
            n_frames_per_beat=24,
            max_beats=1024,
            use_transient_stream=False,
            mert_cache_suffix=".omar_rq.npy",
        )
        ens = beat_tracking.OnsetEnsembleModelWrapper(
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
            mock.patch.object(beat_tracking, "estimate_beats", return_value=grid),
            mock.patch.object(
                beat_tracking,
                "_load_or_extract_mert_for_audio",
                side_effect=_fake_load_ssl,
            ) as mock_ssl,
            mock.patch.object(
                beat_tracking.itgpt_eval,
                "predict_chart_slots",
                side_effect=_fake_predict,
            ),
        ):
            onsets, _ = beat_tracking.predict_itgpt_onsets_from_audio(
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
        rms_fast = beat_tracking._centered_rms_envelope(
            y, frame_length=2048, hop_length=512
        )
        rms_lib = beat_tracking.librosa.feature.rms(
            y=y, frame_length=2048, hop_length=512, center=True
        )[0]
        np.testing.assert_allclose(rms_fast, rms_lib, atol=1e-5)

        env_fast, env_t = beat_tracking._compute_attack_onset_envelope(y, sr)
        rms_atk = beat_tracking.librosa.feature.rms(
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
        mel = beat_tracking.librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=512, hop_length=128, n_mels=64, power=1.0
        )
        log_mel = np.log1p(10.0 * mel.astype(np.float64))
        e_mel = np.maximum(0.0, log_mel[:, 2:] - log_mel[:, :-2]).mean(axis=0)
        t_mel = beat_tracking.librosa.frames_to_time(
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
        presets = beat_tracking.DEFAULT_DIFFICULTY_PACK[:3]
        with mock.patch.object(
            beat_tracking, "_load_or_extract_mert_for_audio", return_value=fake_mert
        ):
            pack_out, _ = beat_tracking.predict_itgpt_pack_from_audio(
                "pack_parity.ogg",
                s1_mdl,
                difficulties=presets,
                beat_grid=grid,
                threshold=0.5,
                device="cpu",
                filter_silence=False,
            )
            for p in presets:
                single_out, _ = beat_tracking.predict_itgpt_onsets_from_audio(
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
        env_bb, t_bb = beat_tracking._compute_attack_onset_envelope(y_backbeat, sr)
        doubled = beat_tracking._maybe_double_halftime_from_onset_envelope(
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
        env_sl, t_sl = beat_tracking._compute_attack_onset_envelope(y_slow, sr)
        unchanged = beat_tracking._maybe_double_halftime_from_onset_envelope(
            grid_80, env_sl, t_sl, y=y_slow, sr=sr
        )
        self.assertAlmostEqual(float(unchanged.bpm), 80.0, delta=0.5)
        del t


if __name__ == "__main__":
    unittest.main()
