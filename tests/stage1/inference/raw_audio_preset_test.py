from __future__ import annotations

import pathlib
import queue
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import (
    beat_tracking,
    generator,
)
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.desktop import ui_app as generate_ui_script
from stepcovnet.generator import cli as generate_script
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import ensemble
from stepcovnet.stage1.models.baselines import itgpt as itgpt_models
from tests.beat_tracking._beat_tracking_test_helpers import (
    _tiny_selection_arrow_wrapper,
)


class ItgptRawAudioPresetTest(unittest.TestCase):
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
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "load_arrow_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                    autospec=True,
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
        exact_times = stage1_inference.decode_itgpt_slots_to_times(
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
            [p.name for p in stage1_inference.DEFAULT_DIFFICULTY_PACK],
            ["Beginner", "Easy", "Medium", "Hard", "Challenge"],
        )
        self.assertEqual(
            [p.meter for p in stage1_inference.DEFAULT_DIFFICULTY_PACK],
            [2, 4, 6, 9, 11],
        )
        densities = [p.target_density for p in stage1_inference.DEFAULT_DIFFICULTY_PACK]
        self.assertEqual(densities, sorted(densities))

        # BPM-adaptive NPS lowers steps/beat at higher tempos to keep physical NPS steady.
        challenge = stage1_inference.DEFAULT_DIFFICULTY_PACK[-1]
        spb_95 = challenge.resolve_target_density(95.0)
        spb_140 = challenge.resolve_target_density(140.0)
        spb_180 = challenge.resolve_target_density(180.0)
        self.assertGreater(spb_95, spb_140)
        self.assertGreater(spb_140, spb_180)
        self.assertAlmostEqual(
            spb_140 * (140.0 / 60.0), float(challenge.target_nps or 0.0), places=2
        )
        self.assertGreater(spb_180 * (180.0 / 60.0), spb_140 * (140.0 / 60.0))
        self.assertLess(spb_95 * (95.0 / 60.0), spb_140 * (140.0 / 60.0))

        with self.assertRaises(ValueError):
            stage1_inference.DifficultyPreset(name="  ", meter=5, target_density=1.0)
        with self.assertRaises(ValueError):
            stage1_inference.DifficultyPreset(name="Easy", meter=0, target_density=1.0)
        with self.assertRaises(ValueError):
            stage1_inference.DifficultyPreset(name="Easy", meter=5, target_density=0.0)
        with self.assertRaises(ValueError):
            stage1_inference.DifficultyPreset(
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

        dummy_model = types.SimpleNamespace(n_frames_per_beat=24, max_beats=64)
        with (
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=grid,
                autospec=True,
            ) as mock_beats,
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=fake_mert,
                autospec=True,
            ) as mock_mert,
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                side_effect=fake_predict_chart_slots,
                autospec=True,
            ) as mock_slots,
        ):
            onsets_by_diff, out_grid = stage1_inference.predict_itgpt_pack_from_audio(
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
            stage1_inference.predict_itgpt_pack_from_audio(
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
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            return_value=(fake_pack, grid),
            autospec=True,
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
        ordered_diffs = ["Beginner", "Easy", "Medium", "Hard", "Challenge"]
        self.assertEqual(list(out.meters.keys()), ordered_diffs)
        meter_vals = [out.meters[d] for d in ordered_diffs]
        self.assertEqual(meter_vals, sorted(meter_vals))
        self.assertTrue(all(1 <= m <= 20 for m in meter_vals))
        sm_text = out.generate_sm_output(music_filename="demo.ogg")
        parsed = simfile_parser.parse_simfile_text(sm_text)
        self.assertEqual(len(parsed.charts), 5)
        self.assertEqual(
            [(c.difficulty, int(c.meter)) for c in parsed.charts],
            [(d, out.meters[d]) for d in ordered_diffs],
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
                    autospec=True,
                ),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    generate_script,
                    "_load_onset_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_script.generator,
                    "load_arrow_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                    autospec=True,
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
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value="/fake/arrow.pt",
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "load_arrow_model_auto",
                    return_value=types.SimpleNamespace(),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.generator,
                    "generate_output_data",
                    return_value=fake_out,
                    autospec=True,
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


if __name__ == "__main__":
    unittest.main()
