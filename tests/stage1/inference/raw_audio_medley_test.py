from __future__ import annotations

import pathlib
import queue
import tempfile
import types
import unittest
from unittest import mock

import librosa
import numpy as np
import torch

from stepcovnet import beat_tracking, generator
from stepcovnet.core import constants
from stepcovnet.dataset_prep import simfile_parser
from stepcovnet.generator import cli as generate_script
from stepcovnet.generator import ui_app as generate_ui_script
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import ensemble
from stepcovnet.stage1.inference import raw_audio_eval_cli as eval_raw_audio_onset


class ItgptRawAudioMedleyTest(unittest.TestCase):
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

        dummy_model = types.SimpleNamespace(n_frames_per_beat=24, max_beats=64)
        with (
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=fake_mert,
                autospec=True,
            ) as mock_mert,
            mock.patch.object(
                beat_tracking,
                "estimate_beats",
                return_value=raw_late_grid,
                autospec=True,
            ) as mock_est,
            mock.patch.object(
                beat_tracking,
                "snap_beats_to_onsets",
                return_value=oracle_grid,
                autospec=True,
            ),
            mock.patch.object(
                ensemble.itgpt_eval,
                "predict_chart_slots",
                side_effect=fake_predict,
                autospec=True,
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
            librosa,
            "load",
            return_value=(y, sr),
            autospec=True,
        ):
            start_sec, length_sec = beat_tracking.estimate_sample_preview(
                "synthetic.ogg", beat_grid=grid, sample_length_sec=15.0
            )

        # Bar-aligned #SAMPLELENGTH snaps 15.0s to 8 bars at 120 BPM (16.0s).
        self.assertEqual(length_sec, 16.0)
        self.assertGreaterEqual(start_sec, 20.0)
        self.assertLessEqual(start_sec, 26.0)
        # Snapped cleanly onto an exact 2.0-second downbeat.
        self.assertAlmostEqual(start_sec % 2.0, 0.0, places=3)

        # Short clip (< 15s) starts at 0.0 and clamps sample length to duration.
        short_y = y[: int(8.0 * sr)]
        with mock.patch.object(
            librosa,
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
                mock.patch.object(
                    generate_script.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
                ),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_onset_model_path",
                    return_value=str(tmp / "onset.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    generate_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value=str(tmp / "arrow.pt"),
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
                    return_value=dummy_out,
                    autospec=True,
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
                    autospec=True,
                ),
                mock.patch.object(
                    generate_ui_script.pretrained,
                    "resolve_arrow_model_path",
                    return_value=str(tmp / "arrow.pt"),
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "is_itgpt_checkpoint",
                    return_value=True,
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
                    return_value=dummy_out,
                    autospec=True,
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
            librosa,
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
        a_bm, a_grid, min_t = stage1_inference.align_inputs_to_downbeat_phase(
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
        p_bm, p_grid, p_min_t = stage1_inference.align_inputs_to_downbeat_phase(
            bm16, g_deep
        )
        self.assertEqual(p_bm.shape[0], 19)
        self.assertEqual(float(np.abs(p_bm[:3]).sum()), 0.0)
        self.assertIsNotNone(p_min_t)
        db0_new_idx = int(np.argmin(np.abs(p_grid.beat_times - bt16[5])))
        self.assertEqual(db0_new_idx % 4, 0)

    def test_eval_raw_audio_onset_subslot_offset_cpu_integration(self) -> None:
        # At 30 BPM (beat_dur = 2.0s), 0.5 slot = 20.83ms > 20ms match tolerance:
        # scale=0.0 misses @20ms (ev_f1_20ms == 0.0), scale=1.0 shifts +0.5 slot -> 1.0!
        beats = np.arange(8, dtype=np.float64) * 2.0
        oracle_grid = beat_tracking.BeatGrid(
            beat_times=beats,
            downbeat_times=beats[::4],
            bpm=30.0,
            tracker="oracle",
        )
        beat_dur = 2.0
        gt_times = beats[:4] + 0.5 * beat_dur / 48.0
        song = eval_raw_audio_onset.SongEvalGroup(
            song_key="pack/subslot_cpu",
            audio_path="/songs/subslot.ogg",
            oracle_grid=oracle_grid,
            gt_bpm=30.0,
            charts=(
                eval_raw_audio_onset.SongEvalChart(
                    song_key="pack/subslot_cpu",
                    difficulty="hard",
                    meter=9,
                    gt_times_sec=gt_times,
                    n_gt_beats=8,
                    target_density=0.5,
                ),
            ),
        )
        fake_mert = np.zeros((1800, 8), dtype=np.float32)

        class _OffsetEvalModel(torch.nn.Module):
            def __init__(self, *, subslot_offset_head: bool) -> None:
                super().__init__()
                self.n_frames_per_beat = 24
                self.max_beats = 64
                self.subslot_offset_head = subslot_offset_head

            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                b, t = int(inputs["audio"].shape[0]), int(inputs["audio"].shape[1])
                probs = torch.zeros((b, t, 48), dtype=torch.float32)
                probs[:, :4, 0] = 0.9
                return probs

            def forward_with_aux(
                self, inputs: dict[str, torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                b, t = int(inputs["audio"].shape[0]), int(inputs["audio"].shape[1])
                logits = torch.full((b, t, 48), -10.0, dtype=torch.float32)
                logits[:, :4, 0] = 5.0
                if not self.subslot_offset_head:
                    return logits, None
                off = torch.full((b, t, 48), 0.5, dtype=torch.float32)
                return logits, {"subslot_offset": off}

        mdl_on = _OffsetEvalModel(subslot_offset_head=True)
        mdl_off = _OffsetEvalModel(subslot_offset_head=False)
        with mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=fake_mert,
            autospec=True,
        ):
            rep_no_head = eval_raw_audio_onset.evaluate_raw_audio_modes(
                [song],
                mdl_off,
                modes=("oracle",),
                device="cpu",
                subslot_offset_scale=1.0,
            )
            rep_scale0 = eval_raw_audio_onset.evaluate_raw_audio_modes(
                [song],
                mdl_on,
                modes=("oracle",),
                device="cpu",
                subslot_offset_scale=0.0,
            )
            rep_scale1 = eval_raw_audio_onset.evaluate_raw_audio_modes(
                [song],
                mdl_on,
                modes=("oracle",),
                device="cpu",
                subslot_offset_scale=1.0,
            )
        self.assertAlmostEqual(
            rep_no_head["modes"]["oracle"]["ev_f1_20ms"], 0.0, places=4
        )
        self.assertAlmostEqual(
            rep_scale0["modes"]["oracle"]["ev_f1_20ms"], 0.0, places=4
        )
        self.assertAlmostEqual(
            rep_scale1["modes"]["oracle"]["ev_f1_20ms"], 1.0, places=4
        )
        self.assertAlmostEqual(rep_scale1["subslot_offset_scale"], 1.0, places=4)

        # CLI main() parses --subslot_offset_scale and writes report JSON on CPU.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "raw_onset.json"
            with (
                mock.patch.object(
                    eval_raw_audio_onset.itgpt_trainers,
                    "load_placement_model",
                    return_value=mdl_on,
                    autospec=True,
                ),
                mock.patch.object(
                    eval_raw_audio_onset,
                    "_load_song_groups",
                    return_value=[song],
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_or_extract_mert_for_audio",
                    return_value=fake_mert,
                    autospec=True,
                ),
            ):
                rc = eval_raw_audio_onset.main(
                    [
                        "--training_index_path",
                        "dummy.json",
                        "--model_path",
                        "dummy.pt",
                        "--modes",
                        "oracle",
                        "--device",
                        "cpu",
                        "--subslot_offset_scale",
                        "1.0",
                        "--output",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            import json

            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertAlmostEqual(
                saved["modes"]["oracle"]["ev_f1_20ms"], 1.0, places=4
            )
            self.assertAlmostEqual(saved["subslot_offset_scale"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
